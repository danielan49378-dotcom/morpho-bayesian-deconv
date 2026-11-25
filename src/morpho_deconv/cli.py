"""Command-line interface (`morpho-deconv`) for benchmarks, OOD stress tests, and real Visium runs."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import pandas as pd
import torch

from morpho_deconv.benchmark import run_loso_benchmark
from morpho_deconv.classical import MorphoBayesianDeconvolver
from morpho_deconv.graphs import build_spatial_graphs, fit_project_pca
from morpho_deconv.io import (
    align_slide_and_reference,
    load_anndata,
    load_reference_signatures,
    load_visium_spaceranger,
)
from morpho_deconv.learned import LearnedDeconvolver, build_slide_tensors
from morpho_deconv.stress import run_ood_stress_suite


def _cmd_benchmark(args: argparse.Namespace) -> None:
    if args.learned_modes:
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
        print("\nPosterior calibration (nominal 90%, exact full-covariance Laplace):")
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


def _cmd_stress(args: argparse.Namespace) -> None:
    torch.set_num_threads(args.threads)
    t0 = time.time()
    df_stress, df_calib = run_ood_stress_suite(
        n_spots=args.spots_per_slide,
        seed=args.seed,
        out_dir=Path(args.output_dir),
        train_iters=args.train_iters,
        test_iters=args.test_iters,
        device=args.device,
    )
    print(f"\nCompleted OOD stress suite in {time.time() - t0:.1f}s\n")
    piv = df_stress.pivot_table(index="Regime", columns="Model", values="MAE_27")
    print("Mean MAE_27 across OOD stress regimes:")
    print(piv.to_string(float_format=lambda x: f"{x:.4f}"))
    print("\nMean 90% Laplace Coverage across OOD stress regimes:")
    print(df_calib.pivot_table(index="Regime", columns="Model", values="Coverage_90_All").to_string(float_format=lambda x: f"{x:.3f}"))


def _cmd_run_visium(args: argparse.Namespace) -> None:
    torch.set_num_threads(args.threads)
    t0 = time.time()
    src = Path(args.input)
    if src.is_dir():
        slide = load_visium_spaceranger(src, slide_id=args.slide_id, genotype=args.genotype)
    else:
        slide = load_anndata(src, slide_id=args.slide_id, genotype=args.genotype)

    ref_df, smask = load_reference_signatures(args.reference, cell_type_col=args.cell_type_col)
    slide, ref_mat, cell_types, smask, shared = align_slide_and_reference(
        slide, ref_df, stratum_mask=smask, max_genes=args.max_genes
    )
    fit_project_pca([slide], None, k=min(16, slide.plip_raw.shape[1]))
    build_spatial_graphs(slide)

    classical = MorphoBayesianDeconvolver(ref_mat, stratum_mask=smask)
    classical.fit_training_priors([slide])
    ref_scaled = classical.ref_g * classical.umi_scale

    st = build_slide_tensors(slide, classical.train_anchor_w[0])
    dec = LearnedDeconvolver(
        ref_scaled,
        smask,
        mode=args.mode,
        train_iters=args.train_iters,
        test_iters=args.test_iters,
        seed=args.seed,
        device=args.device,
    ).fit([st])
    res = dec.infer(st)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df_p = pd.DataFrame(res["p_mean"], index=slide.barcodes, columns=cell_types)
    df_p["total_cells_hat"] = res["w_mean"].sum(axis=1)
    df_p["beta_hat"] = res["beta"]
    df_p["mean_ci90_width"] = (res["p_hi"] - res["p_lo"]).mean(axis=1)
    df_p.to_csv(out_dir / f"{slide.slide_id}_proportions.csv")
    pd.DataFrame(res["p_lo"], index=slide.barcodes, columns=cell_types).to_csv(out_dir / f"{slide.slide_id}_ci90_low.csv")
    pd.DataFrame(res["p_hi"], index=slide.barcodes, columns=cell_types).to_csv(out_dir / f"{slide.slide_id}_ci90_high.csv")
    print(
        f"Deconvolved {slide.slide_id} ({slide.coords.shape[0]} spots x {len(shared)} genes, "
        f"{len(cell_types)} cell types) in {time.time() - t0:.1f}s -> {out_dir}"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="morpho-deconv", description="Morpho-Bayesian Spatial Deconvolution CLI.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_bench = sub.add_parser("benchmark", help="Run multi-seed 4-fold LOSO-CV benchmark.")
    p_bench.add_argument("--spots-per-slide", type=int, default=360)
    p_bench.add_argument("--seeds", type=int, nargs="+", default=[42])
    p_bench.add_argument("--realism", choices=["realistic", "legacy"], default="realistic")
    p_bench.add_argument("--learned-modes", nargs="*", default=["none", "global", "learned"], choices=["none", "global", "learned"])
    p_bench.add_argument("--train-iters", type=int, default=800)
    p_bench.add_argument("--test-iters", type=int, default=550)
    p_bench.add_argument("--threads", type=int, default=8)
    p_bench.add_argument("--workers", type=int, default=1, help="Parallel worker processes across seeds.")
    p_bench.add_argument("--device", type=str, default="auto")
    p_bench.add_argument("--output-dir", type=str, default="./results_360")
    p_bench.set_defaults(func=_cmd_benchmark)

    p_stress = sub.add_parser("stress", help="Run out-of-distribution robustness stress suite.")
    p_stress.add_argument("--spots-per-slide", type=int, default=360)
    p_stress.add_argument("--seed", type=int, default=42)
    p_stress.add_argument("--train-iters", type=int, default=600)
    p_stress.add_argument("--test-iters", type=int, default=450)
    p_stress.add_argument("--threads", type=int, default=8)
    p_stress.add_argument("--device", type=str, default="auto")
    p_stress.add_argument("--output-dir", type=str, default="./results_stress")
    p_stress.set_defaults(func=_cmd_stress)

    p_vis = sub.add_parser("run-visium", help="Run deconvolution on a real 10x Visium directory or .h5ad file.")
    p_vis.add_argument("--input", required=True, help="Path to Space Ranger outs/ directory or .h5ad file.")
    p_vis.add_argument("--reference", required=True, help="Path to scRNA-seq reference (.csv, .tsv, or .h5ad).")
    p_vis.add_argument("--cell-type-col", default="cell_type")
    p_vis.add_argument("--slide-id", default=None)
    p_vis.add_argument("--genotype", default="unknown")
    p_vis.add_argument("--mode", choices=["none", "global", "learned"], default="learned")
    p_vis.add_argument("--max-genes", type=int, default=500)
    p_vis.add_argument("--train-iters", type=int, default=600)
    p_vis.add_argument("--test-iters", type=int, default=450)
    p_vis.add_argument("--seed", type=int, default=42)
    p_vis.add_argument("--threads", type=int, default=8)
    p_vis.add_argument("--device", type=str, default="auto")
    p_vis.add_argument("--output-dir", type=str, default="./results_visium")
    p_vis.set_defaults(func=_cmd_run_visium)

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
