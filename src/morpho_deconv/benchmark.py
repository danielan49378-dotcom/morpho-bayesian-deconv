"""LOSO-CV benchmark driver orchestrating classical, external, and learned models + spatial diagnostics."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy import stats
import torch

from morpho_deconv.classical import MorphoBayesianDeconvolver
from morpho_deconv.graphs import build_spatial_graphs, fit_project_pca
from morpho_deconv.learned import LearnedDeconvolver, build_slide_tensors
from morpho_deconv.metrics import block_bootstrap, evaluate_slide, fdr_bh, learned_diagnostics, slide_level_tests
from morpho_deconv.plotting import save_learned_figure, save_spatial_slide_maps, save_summary_figure
from morpho_deconv.simulator import simulate_cohort
from morpho_deconv.types import LEARNED_MODEL_NAMES, STRATUM_MASK, SpatialSlide


def run_learned_models(
    classical: MorphoBayesianDeconvolver,
    train_slides: list[SpatialSlide],
    test_slide: SpatialSlide,
    test_init_w: np.ndarray,
    modes: list[str],
    seed: int,
    train_iters: int,
    test_iters: int,
    device: str = "auto",
) -> dict[str, dict]:
    ref_scaled = classical.ref_g * classical.umi_scale
    train_t = [build_slide_tensors(s, w0) for s, w0 in zip(train_slides, classical.train_anchor_w)]
    test_t = build_slide_tensors(test_slide, test_init_w)
    base_dec = LearnedDeconvolver(
        ref_scaled,
        classical.stratum_mask,
        mode="none",
        train_iters=train_iters,
        test_iters=test_iters,
        seed=seed,
        device=device,
    ).fit_stage1(train_t)

    results = {}
    for mode in modes:
        dec = base_dec.clone_for_mode(mode).fit_stage2_kernel(train_t)
        results[LEARNED_MODEL_NAMES[mode]] = dec.infer(test_t)
    return results


def _run_single_seed(
    seed: int,
    capture_map: bool,
    n_spots: int,
    realism: str,
    learned_modes: list[str],
    train_iters: int,
    test_iters: int,
    device: str,
    threads_per_worker: int,
    verbose: bool,
) -> tuple[list[pd.DataFrame], list[dict], list[dict], list[dict], list[pd.DataFrame], tuple | None]:
    if learned_modes and threads_per_worker > 0:
        torch.set_num_threads(threads_per_worker)

    metric_dfs, stat_rows, calib_rows, beta_rows, spot_dfs = [], [], [], [], []
    map_payload = None

    ref_obs, cohort = simulate_cohort(n_spots=n_spots, seed=seed, realism=realism)
    for i, test_slide in enumerate(cohort):
        t_fold = time.time()
        train_slides = [s for j, s in enumerate(cohort) if j != i]
        fit_project_pca(train_slides, test_slide, k=16)
        for s in cohort:
            build_spatial_graphs(s)

        model = MorphoBayesianDeconvolver(ref_obs, stratum_mask=STRATUM_MASK)
        model.fit_training_priors(train_slides)
        outputs = model.evaluate_ablation_suite(test_slide, seed=seed + i)

        learned = {}
        if learned_modes:
            learned = run_learned_models(
                model,
                train_slides,
                test_slide,
                outputs["M1_Cellpose_Prior"][0],
                learned_modes,
                seed=seed * 100 + i,
                train_iters=train_iters,
                test_iters=test_iters,
                device=device,
            )
            for name, res in learned.items():
                outputs[name] = (res["w_mean"], res["p_mean"])
                c_row, b_row, s_df = learned_diagnostics(test_slide, name, res, seed)
                calib_rows.append(c_row)
                beta_rows.append(b_row)
                spot_dfs.append(s_df)

        if capture_map and map_payload is None and test_slide.slide_id == "Slide_2_5xFAD_Coronal":
            map_payload = (
                test_slide,
                {k: (v[0].copy(), v[1].copy()) for k, v in outputs.items()},
                learned.get(LEARNED_MODEL_NAMES["learned"]),
            )

        df_fold, spot_mae = evaluate_slide(test_slide, outputs)
        df_fold.insert(0, "Seed", seed)
        metric_dfs.append(df_fold)

        m0, m5 = spot_mae["M0_Baseline"], spot_mae["M5_Permuted_Control"]
        for name, mae_vec in spot_mae.items():
            if name == "M0_Baseline":
                continue
            diff = mae_vec - m0
            _, p_wilc = stats.wilcoxon(diff)
            mean_d, ci_l, ci_h, p_boot = block_bootstrap(test_slide.coords, diff, seed=seed + i)
            _, p_perm = stats.wilcoxon(mae_vec - m5) if not np.allclose(mae_vec, m5) else (0.0, 1.0)
            stat_rows.append({
                "Seed": seed,
                "Slide": test_slide.slide_id,
                "Model": name,
                "Delta_MAE": mean_d,
                "Pct_Change": 100.0 * mean_d / float(m0.mean()),
                "CI_95_Low": ci_l,
                "CI_95_High": ci_h,
                "Wilcoxon_p": float(p_wilc),
                "Boot_p": float(p_boot),
                "vs_Permuted_p": float(p_perm),
            })
        if verbose:
            print(f"  seed {seed} | test {test_slide.slide_id:<24s} | {time.time() - t_fold:6.1f}s", flush=True)

    return metric_dfs, stat_rows, calib_rows, beta_rows, spot_dfs, map_payload


def run_loso_benchmark(
    n_spots: int = 360,
    seeds: list[int] | None = None,
    out_dir: Path | None = None,
    realism: str = "realistic",
    learned_modes: list[str] | None = None,
    train_iters: int = 800,
    test_iters: int = 550,
    device: str = "auto",
    workers: int = 1,
    threads: int = 8,
    verbose: bool = True,
) -> dict[str, pd.DataFrame]:
    seeds = seeds or [42]
    learned_modes = learned_modes if learned_modes is not None else ["none", "global", "learned"]
    metric_dfs, stat_rows, calib_rows, beta_rows, spot_dfs = [], [], [], [], []
    map_payload = None

    n_workers = max(1, min(int(workers), len(seeds)))
    threads_per_worker = max(1, threads // n_workers)

    if n_workers == 1:
        seed_outputs = [
            _run_single_seed(
                seed, seed == seeds[0], n_spots, realism, learned_modes,
                train_iters, test_iters, device, threads_per_worker, verbose,
            )
            for seed in seeds
        ]
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            futs = [
                pool.submit(
                    _run_single_seed,
                    seed, seed == seeds[0], n_spots, realism, learned_modes,
                    train_iters, test_iters, device, threads_per_worker, verbose,
                )
                for seed in seeds
            ]
            seed_outputs = [f.result() for f in futs]

    for m_dfs, s_rows, c_rows, b_rows, sp_dfs, m_pay in seed_outputs:
        metric_dfs.extend(m_dfs)
        stat_rows.extend(s_rows)
        calib_rows.extend(c_rows)
        beta_rows.extend(b_rows)
        spot_dfs.extend(sp_dfs)
        if map_payload is None and m_pay is not None:
            map_payload = m_pay

    df_metrics = pd.concat(metric_dfs, ignore_index=True)
    df_stats = pd.DataFrame(stat_rows)
    df_stats["Boot_q_FDR"] = fdr_bh(df_stats["Boot_p"].values)

    models = list(dict.fromkeys(df_metrics["Model"]))
    contrasts = [(m, "M0_Baseline") for m in models if m != "M0_Baseline"]
    l_full, l_glob, l_none = (LEARNED_MODEL_NAMES[k] for k in ("learned", "global", "none"))
    contrasts += [
        (l_full, "Ext_NNLS"),
        (l_full, "Ext_SpotClean_2Step"),
        (l_full, "M4_Morpho_Bayesian"),
        (l_full, l_glob),
        (l_full, l_none),
        (l_glob, l_none),
        ("M4_Morpho_Bayesian", "M1_Cellpose_Prior"),
    ]
    df_slide = slide_level_tests(df_metrics, contrasts)

    df_calib = pd.DataFrame(calib_rows)
    df_beta = pd.DataFrame(beta_rows)
    df_spots = pd.concat(spot_dfs, ignore_index=True) if spot_dfs else pd.DataFrame()

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        df_metrics.to_csv(out_dir / "loso_cv_slide_metrics.csv", index=False)
        df_stats.to_csv(out_dir / "loso_cv_statistical_tests.csv", index=False)
        df_slide.to_csv(out_dir / "slide_level_tests.csv", index=False)
        save_summary_figure(df_metrics, out_dir / "morpho_bayesian_benchmark_summary.png")
        if learned_modes:
            df_calib.to_csv(out_dir / "learned_calibration.csv", index=False)
            df_beta.to_csv(out_dir / "learned_beta_recovery.csv", index=False)
            df_spots.to_csv(out_dir / "learned_beta_spots.csv", index=False)
            save_learned_figure(df_metrics, df_calib, df_spots, out_dir / "learned_model_diagnostics.png")
        if map_payload is not None:
            save_spatial_slide_maps(*map_payload, out_dir / "spatial_slide_maps.png")

    return {
        "metrics": df_metrics,
        "spot_stats": df_stats,
        "slide_stats": df_slide,
        "calibration": df_calib,
        "beta": df_beta,
    }
