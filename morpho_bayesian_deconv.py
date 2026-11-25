#!/usr/bin/env python3
"""Backward-compatible entry point and re-exports for `morpho_deconv`.

All core implementations now live in the modular `src/morpho_deconv/` package.
This wrapper preserves existing CLI usage (`python morpho_bayesian_deconv.py ...`)
and direct Python imports.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import torch

from morpho_deconv.benchmark import run_learned_models, run_loso_benchmark
from morpho_deconv.classical import MorphoBayesianDeconvolver
from morpho_deconv.graphs import build_spatial_graphs, fit_project_pca, heuristic_mix_op
from morpho_deconv.metrics import (
    block_bootstrap,
    collapse_lineages,
    column_correlations,
    evaluate_slide,
    fdr_bh,
    js_divergence,
    learned_diagnostics,
    slide_level_tests,
)
from morpho_deconv.plotting import save_learned_figure, save_spatial_slide_maps, save_summary_figure
from morpho_deconv.simulator import simulate_cohort, synthesize_he_patch
from morpho_deconv.types import (
    CELL_TYPES,
    HEURISTIC_BLEED_RATE,
    LEARNED_MODEL_NAMES,
    LINEAGE_MAP,
    RNA_BIOMASS,
    STRATUM_MASK,
    SpatialSlide,
    area_normalized_count,
)
from morpho_deconv.vision import patch_color_features, segment_patch_nuclei

__all__ = [
    "CELL_TYPES",
    "LINEAGE_MAP",
    "RNA_BIOMASS",
    "STRATUM_MASK",
    "HEURISTIC_BLEED_RATE",
    "LEARNED_MODEL_NAMES",
    "SpatialSlide",
    "area_normalized_count",
    "segment_patch_nuclei",
    "patch_color_features",
    "synthesize_he_patch",
    "fit_project_pca",
    "build_spatial_graphs",
    "heuristic_mix_op",
    "MorphoBayesianDeconvolver",
    "js_divergence",
    "column_correlations",
    "collapse_lineages",
    "block_bootstrap",
    "fdr_bh",
    "evaluate_slide",
    "simulate_cohort",
    "run_learned_models",
    "learned_diagnostics",
    "slide_level_tests",
    "save_summary_figure",
    "save_learned_figure",
    "save_spatial_slide_maps",
    "run_loso_benchmark",
    "main",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Morpho-Bayesian Deconvolution LOSO-CV benchmark.")
    parser.add_argument("--spots-per-slide", type=int, default=360)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--realism", choices=["realistic", "legacy"], default="realistic")
    parser.add_argument(
        "--learned-modes",
        nargs="*",
        default=["none", "global", "learned"],
        choices=["none", "global", "learned"],
        help="Learned PyTorch variants to run; pass with no values to skip.",
    )
    parser.add_argument("--train-iters", type=int, default=800)
    parser.add_argument("--test-iters", type=int, default=550)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--output-dir", type=str, default="./results_morpho_bayesian")
    args = parser.parse_args()

    if args.learned_modes and args.workers == 1:
        torch.set_num_threads(args.threads)

    t0 = time.time()
    res = run_loso_benchmark(
        n_spots=args.spots_per_slide,
        seeds=args.seeds,
        out_dir=Path(args.output_dir),
        realism=args.realism,
        learned_modes=args.learned_modes,
        train_iters=args.train_iters,
        test_iters=args.test_iters,
        device=args.device,
        workers=args.workers,
        threads=args.threads,
    )
    cols = ["MAE_27", "JSD_27", "MAE_9", "MAE_Cells", "r_Cells", "MAE_Boundary", "MAE_Interior", "MAE_DAM", "r_PIG"]
    summary = res["metrics"].groupby("Model", sort=False)[cols].mean().reset_index()

    print(
        f"\nCompleted {len(args.seeds)} seed(s) x 4-fold LOSO-CV ({args.realism}, "
        f"{args.spots_per_slide} spots/slide) in {time.time() - t0:.1f}s\n"
    )
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\nSlide-level paired tests (unit = seed x held-out slide):")
    ss = res["slide_stats"]
    print(ss[ss["Metric"] == "MAE_27"].to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    if not res["calibration"].empty:
        print("\nPosterior calibration (nominal 90%, exact full-covariance Laplace HPD):")
        print(
            res["calibration"]
            .groupby("Model")[["Coverage_90_All", "Coverage_90_Present", "Mean_CI_Width"]]
            .mean()
            .to_string(float_format=lambda x: f"{x:.3f}")
        )
        print("\nDiffusion-rate recovery:")
        print(
            res["beta"]
            .groupby(["Model", "Genotype"])[
                ["Spearman_beta", "SUB_effect_hat_adj_density", "SUB_effect_true_adj_density"]
            ]
            .mean()
            .to_string(float_format=lambda x: f"{x:.3f}")
        )


if __name__ == "__main__":
    main()
