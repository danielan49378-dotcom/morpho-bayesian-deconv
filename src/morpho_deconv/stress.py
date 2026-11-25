"""Out-of-distribution (OOD) perturbation stress tests (4-fold LOSO-CV per regime)."""

from __future__ import annotations

from pathlib import Path
import time
import pandas as pd

from morpho_deconv.benchmark import run_learned_models
from morpho_deconv.classical import MorphoBayesianDeconvolver
from morpho_deconv.graphs import build_spatial_graphs, fit_project_pca
from morpho_deconv.metrics import evaluate_slide, learned_diagnostics
from morpho_deconv.plotting import save_stress_summary_figure
from morpho_deconv.simulator import simulate_cohort
from morpho_deconv.types import CELL_TYPES, STRATUM_MASK

STRESS_REGIMES: dict[str, dict] = {
    "Standard_Realistic": dict(batch_scale=1.0, platform_scale=1.0, diff_scale=1.0, ref_noise_scale=1.0, drop_type=None),
    "Severe_Batch_Shift": dict(batch_scale=2.2, platform_scale=1.5, diff_scale=1.0, ref_noise_scale=1.3, drop_type=None),
    "High_Diffusion_1.4x": dict(batch_scale=1.0, platform_scale=1.0, diff_scale=1.4, ref_noise_scale=1.0, drop_type=None),
    "Missing_Ref_CellType": dict(batch_scale=1.0, platform_scale=1.0, diff_scale=1.0, ref_noise_scale=1.0, drop_type="Astro_Reactive_Gfap"),
}


def run_ood_stress_suite(
    n_spots: int = 360, seed: int = 42, out_dir: Path | None = None,
    train_iters: int = 600, test_iters: int = 450, device: str = "auto", verbose: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    all_metrics, all_calib = [], []

    for r_idx, (regime, cfg) in enumerate(STRESS_REGIMES.items()):
        t0 = time.time()
        ref_obs, cohort = simulate_cohort(
            n_spots=n_spots, seed=seed,
            batch_scale=cfg["batch_scale"], platform_scale=cfg["platform_scale"],
            diff_scale=cfg["diff_scale"], ref_noise_scale=cfg["ref_noise_scale"],
        )
        drop_type = cfg["drop_type"]
        kept_idx = [c for c, ct in enumerate(CELL_TYPES) if ct != drop_type] if drop_type else None
        ref_use = ref_obs[kept_idx, :] if kept_idx is not None else ref_obs
        smask_use = STRATUM_MASK[:, kept_idx] if kept_idx is not None else STRATUM_MASK

        for i, test_slide in enumerate(cohort):
            train_slides = [s for j, s in enumerate(cohort) if j != i]
            fit_project_pca(train_slides, test_slide, k=16)
            for s in cohort:
                build_spatial_graphs(s)

            classical = MorphoBayesianDeconvolver(ref_use, stratum_mask=smask_use)
            classical.fit_training_priors(train_slides)
            outputs = classical.evaluate_ablation_suite(test_slide, seed=seed + i, include_oracle=False)

            learned = run_learned_models(
                classical, train_slides, test_slide, outputs["M1_Cellpose_Prior"][0],
                ["none", "global", "learned"], seed * 100 + r_idx * 10 + i, train_iters, test_iters, device,
            )
            for name, res in learned.items():
                outputs[name] = (res["w_mean"], res["p_mean"])
                c_row, _, _ = learned_diagnostics(test_slide, name, res, seed, kept_indices=kept_idx)
                c_row["Regime"] = regime
                all_calib.append(c_row)

            df_fold, _ = evaluate_slide(test_slide, outputs, kept_indices=kept_idx)
            df_fold.insert(0, "Regime", regime)
            all_metrics.append(df_fold)

        if verbose:
            print(f"  OOD regime {regime:<22s} | 4-fold LOSO done in {time.time() - t0:5.1f}s", flush=True)

    df_stress, df_calib = pd.concat(all_metrics, ignore_index=True), pd.DataFrame(all_calib)
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        df_stress.to_csv(out_dir / "ood_stress_metrics.csv", index=False)
        df_calib.to_csv(out_dir / "ood_stress_calibration.csv", index=False)
        save_stress_summary_figure(df_stress, out_dir / "ood_stress_summary.png")
    return df_stress, df_calib
