"""CLI (`morpho-deconv`) for benchmarks, OOD stress tests, and 10x Visium runs."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import pandas as pd
import torch

from morpho_deconv.benchmark import run_loso_benchmark
from morpho_deconv.classical import MorphoBayesianDeconvolver
from morpho_deconv.debleed import (
    build_deconvolved_anndata,
    compute_permeabilization_integrity_score,
    generate_clinical_qc_report,
    reconstruct_somatic_counts,
)
from morpho_deconv.graphs import build_spatial_graphs, fit_project_pca
from morpho_deconv.io import align_slide_and_reference, load_anndata, load_reference_signatures, load_visium_spaceranger
from morpho_deconv.learned import LearnedDeconvolver, build_slide_tensors
from morpho_deconv.stress import run_ood_stress_suite


def _cmd_benchmark(args: argparse.Namespace) -> None:
    if args.learned_modes and args.workers == 1 and args.threads > 0:
        torch.set_num_threads(args.threads)
    t0 = time.time()
    res = run_loso_benchmark(
        args.spots_per_slide, args.seeds, Path(args.output_dir), args.learned_modes,
        args.train_iters, args.test_iters, args.device, args.workers, args.threads,
    )
    cols = ["MAE_27", "JSD_27", "MAE_9", "MAE_Cells", "r_Cells", "MAE_Boundary", "MAE_Interior", "MAE_DAM", "r_PIG"]
    print(f"\nCompleted {len(args.seeds)} seed(s) x 4-fold LOSO-CV in {time.time() - t0:.1f}s\n")
    print(res["metrics"].groupby("Model", sort=False)[cols].mean().reset_index().to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    ss = res["slide_stats"]
    print("\nSlide-level paired tests (MAE_27):")
    print(ss[ss["Metric"] == "MAE_27"].to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    if not res["calibration"].empty:
        print("\n90% HPD calibration:")
        print(res["calibration"].groupby("Model", sort=False)[["Coverage_90_All", "Coverage_90_Present", "Mean_CI_Width"]].mean().to_string(float_format=lambda x: f"{x:.3f}"))


def _cmd_stress(args: argparse.Namespace) -> None:
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    t0 = time.time()
    df_s, df_c = run_ood_stress_suite(args.spots_per_slide, args.seed, Path(args.output_dir), args.train_iters, args.test_iters, args.device)
    print(f"\nCompleted OOD stress suite in {time.time() - t0:.1f}s\n")
    print(df_s.pivot_table(index="Regime", columns="Model", values="MAE_27", sort=False).to_string(float_format=lambda x: f"{x:.4f}"))
    print("\n90% HPD Coverage:")
    print(df_c.pivot_table(index="Regime", columns="Model", values="Coverage_90_All", sort=False).to_string(float_format=lambda x: f"{x:.3f}"))


def _cmd_run_visium(args: argparse.Namespace) -> None:
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    t0 = time.time()
    src = Path(args.input)
    slide = load_visium_spaceranger(src, args.slide_id, args.genotype) if src.is_dir() else load_anndata(src, args.slide_id, args.genotype)
    ref_df, smask = load_reference_signatures(args.reference, cell_type_col=args.cell_type_col)
    slide, ref_mat, cell_types, smask, shared = align_slide_and_reference(slide, ref_df, smask, args.max_genes)
    fit_project_pca([slide], None, k=min(16, slide.plip_raw.shape[1]))
    build_spatial_graphs(slide)

    classical = MorphoBayesianDeconvolver(ref_mat, stratum_mask=smask)
    classical.fit_training_priors([slide])
    st = build_slide_tensors(slide, classical.train_anchor_w[0])
    dec = LearnedDeconvolver(classical.ref_g * classical.umi_scale, smask, args.mode, args.train_iters, args.test_iters, args.seed, args.device).fit([st])
    res = dec.infer(st)
    deb = reconstruct_somatic_counts(dec, st, slide.counts, slide.off_counts)
    qc = compute_permeabilization_integrity_score(slide, res)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df_p = pd.DataFrame(res["p_mean"], index=slide.barcodes, columns=cell_types)
    df_p["total_cells_hat"] = res["w_mean"].sum(axis=1)
    df_p["beta_hat"] = res["beta"]
    df_p["glass_loss_frac"] = res["glass_loss_frac"]
    df_p["mean_ci90_width"] = (res["p_hi"] - res["p_lo"]).mean(axis=1)
    df_p.to_csv(out_dir / f"{slide.slide_id}_proportions.csv")
    pd.DataFrame(res["p_lo"], index=slide.barcodes, columns=cell_types).to_csv(out_dir / f"{slide.slide_id}_ci90_low.csv")
    pd.DataFrame(res["p_hi"], index=slide.barcodes, columns=cell_types).to_csv(out_dir / f"{slide.slide_id}_ci90_high.csv")
    pd.DataFrame(res["lfsr"], index=slide.barcodes, columns=cell_types).to_csv(out_dir / f"{slide.slide_id}_lfsr.csv")
    adata_out = build_deconvolved_anndata(slide, res, cell_types, counts_somatic=deb["counts_somatic"])
    adata_out.write_h5ad(out_dir / f"{slide.slide_id}_debled.h5ad")
    generate_clinical_qc_report(slide, res, deb, out_dir=out_dir)
    print(f"Deconvolved {slide.slide_id} ({slide.coords.shape[0]} spots x {len(shared)} genes, {len(cell_types)} types) in {time.time() - t0:.1f}s | SPIS={qc['SPIS_score']:.1f} ({qc['QC_grade']}) -> {out_dir}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="morpho-deconv")
    sub = parser.add_subparsers(dest="command", required=True)

    pb = sub.add_parser("benchmark", help="Run multi-seed 4-fold LOSO-CV benchmark.")
    pb.add_argument("--spots-per-slide", type=int, default=360)
    pb.add_argument("--seeds", type=int, nargs="+", default=[42])
    pb.add_argument("--learned-modes", nargs="*", default=["none", "global", "learned"], choices=["none", "global", "learned"])
    pb.add_argument("--train-iters", type=int, default=800)
    pb.add_argument("--test-iters", type=int, default=550)
    pb.add_argument("--threads", type=int, default=8)
    pb.add_argument("--workers", type=int, default=1)
    pb.add_argument("--device", default="auto")
    pb.add_argument("--output-dir", default="./results")
    pb.set_defaults(func=_cmd_benchmark)

    ps = sub.add_parser("stress", help="Run 4-regime OOD perturbation stress suite.")
    ps.add_argument("--spots-per-slide", type=int, default=360)
    ps.add_argument("--seed", type=int, default=42)
    ps.add_argument("--train-iters", type=int, default=600)
    ps.add_argument("--test-iters", type=int, default=450)
    ps.add_argument("--threads", type=int, default=8)
    ps.add_argument("--device", default="auto")
    ps.add_argument("--output-dir", default="./results_stress")
    ps.set_defaults(func=_cmd_stress)

    pv = sub.add_parser("run-visium", help="Deconvolve a real 10x Visium outs/ directory or .h5ad file.")
    pv.add_argument("--input", required=True)
    pv.add_argument("--reference", required=True)
    pv.add_argument("--cell-type-col", default="cell_type")
    pv.add_argument("--slide-id", default=None)
    pv.add_argument("--genotype", default="unknown")
    pv.add_argument("--mode", choices=["none", "global", "learned"], default="learned")
    pv.add_argument("--max-genes", type=int, default=500)
    pv.add_argument("--train-iters", type=int, default=600)
    pv.add_argument("--test-iters", type=int, default=450)
    pv.add_argument("--seed", type=int, default=42)
    pv.add_argument("--threads", type=int, default=8)
    pv.add_argument("--device", default="auto")
    pv.add_argument("--output-dir", default="./results_visium")
    pv.set_defaults(func=_cmd_run_visium)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
