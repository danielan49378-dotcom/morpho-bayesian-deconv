#!/usr/bin/env python3
"""Head-to-head comparison of morpho-deconv v5.0 against 5 published external baselines:
Ext_NNLS, Ext_SpotClean_2Step, Ext_Tangram_KL, Ext_RCTD_PoissonLN, and Ext_Cell2loc_NB
across 12 held-out LOSO-CV folds (3 seeds x 4 slides).
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time

import pandas as pd
import torch

from morpho_deconv.baselines import evaluate_external_baselines
from morpho_deconv.benchmark import run_learned_models
from morpho_deconv.classical import MorphoBayesianDeconvolver
from morpho_deconv.graphs import build_spatial_graphs, fit_project_pca
from morpho_deconv.metrics import evaluate_slide, slide_level_tests
from morpho_deconv.simulator import simulate_cohort
from morpho_deconv.types import LEARNED_MODEL_NAMES, STRATUM_MASK


def _eval_seed(seed: int, tpw: int) -> pd.DataFrame:
    torch.set_num_threads(tpw)
    ref_obs, cohort = simulate_cohort(n_spots=360, seed=seed)
    fold_dfs = []
    for i, test_slide in enumerate(cohort):
        train_slides = [s for j, s in enumerate(cohort) if j != i]
        fit_project_pca(train_slides, test_slide, k=16)
        for s in cohort:
            build_spatial_graphs(s)

        classical = MorphoBayesianDeconvolver(ref_obs, stratum_mask=STRATUM_MASK)
        classical.fit_training_priors(train_slides)

        outputs = {
            "Ext_NNLS": classical.solve_nnls(test_slide),
            "Ext_SpotClean_2Step": classical.solve_spotclean_twostep(test_slide),
            "M0_Baseline": classical.solve_slide(test_slide, test_slide.n_tilde * 0.0 + classical.n_hat, tau_w=0.15),
        }
        m1_w, _ = classical.solve_slide(test_slide, test_slide.n_tilde, tau_w=classical.tau, f_strata=test_slide.strata)
        outputs.update(evaluate_external_baselines(test_slide, classical.ref_g, umi_scale=classical.umi_scale, seed=seed + i))

        learned = run_learned_models(
            classical, train_slides, test_slide, m1_w, ["none", "global", "learned"], seed * 100 + i, 800, 550, "cpu"
        )
        for name, res in learned.items():
            outputs[name] = (res["w_mean"], res["p_mean"])

        df_f, _ = evaluate_slide(test_slide, outputs)
        df_f.insert(0, "Seed", seed)
        fold_dfs.append(df_f)
        print(f"  seed {seed} | fold {test_slide.slide_id} done", flush=True)
    return pd.concat(fold_dfs, ignore_index=True)


def main() -> None:
    t0 = time.time()
    out_dir = Path("./results_v5")
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = [42, 43, 44]
    with ProcessPoolExecutor(max_workers=3) as pool:
        dfs = [f.result() for f in [pool.submit(_eval_seed, s, 2) for s in seeds]]
    df_all = pd.concat(dfs, ignore_index=True)
    df_all.to_csv(out_dir / "expanded_baselines_loso_metrics.csv", index=False)

    l_full = LEARNED_MODEL_NAMES["learned"]
    l_glob = LEARNED_MODEL_NAMES["global"]
    l_none = LEARNED_MODEL_NAMES["none"]
    contrasts = [
        (l_full, "Ext_NNLS"),
        (l_full, "Ext_SpotClean_2Step"),
        (l_full, "Ext_Tangram_KL"),
        (l_full, "Ext_RCTD_PoissonLN"),
        (l_full, "Ext_Cell2loc_NB"),
        (l_full, "M0_Baseline"),
        (l_full, l_none),
        (l_full, l_glob),
    ]
    df_tests = slide_level_tests(df_all, contrasts, metrics=("MAE_27", "MAE_Boundary", "MAE_DAM", "JSD_27"))
    df_tests.to_csv(out_dir / "expanded_baselines_slide_tests.csv", index=False)

    cols = ["MAE_27", "JSD_27", "MAE_9", "MAE_Cells", "MAE_Boundary", "MAE_Interior", "MAE_DAM", "r_PIG"]
    print(f"\nCompleted 8-Model Head-to-Head LOSO-CV in {time.time() - t0:.1f}s:")
    print(df_all.groupby("Model", sort=False)[cols].mean().to_string(float_format=lambda v: f"{v:.4f}"))
    print("\nPaired Slide-Level Tests (MAE_27):")
    print(df_tests[df_tests["Metric"] == "MAE_27"].to_string(index=False, float_format=lambda v: f"{v:.4g}"))


if __name__ == "__main__":
    main()
