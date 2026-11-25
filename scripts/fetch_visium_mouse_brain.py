#!/usr/bin/env python3
"""Run morpho-deconv on public 10x Mouse Brain Visium (accepts real scRNA-seq --reference, or falls back to a canonical marker pseudo-reference for quick demos)."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from morpho_deconv.classical import MorphoBayesianDeconvolver
from morpho_deconv.graphs import build_spatial_graphs, fit_project_pca
from morpho_deconv.io import align_slide_and_reference, load_anndata, load_reference_signatures
from morpho_deconv.learned import LearnedDeconvolver, build_slide_tensors
from morpho_deconv.types import build_stratum_mask

CANONICAL_MARKERS: dict[str, list[str]] = {
    "Ctx_Excitatory": ["Slc17a7", "Satb2", "Neurod6", "Camk2a", "Rorb", "Cux2", "Fezf2", "Bcl11b", "Tbr1"],
    "Hpf_Pyramidal": ["Spink8", "Fibcd1", "Wfs1", "Prox1", "C1ql2", "Calb1", "Grik4", "Neurod2"],
    "Inh_GABAergic": ["Gad1", "Gad2", "Slc32a1", "Pvalb", "Sst", "Vip", "Lamp5", "Npy", "Calb2"],
    "Astrocyte": ["Aqp4", "Gfap", "Aldh1l1", "Slc1a2", "Slc1a3", "S100b", "Gja1", "Apoe"],
    "Microglia": ["Cx3cr1", "P2ry12", "Tmem119", "C1qa", "C1qb", "C1qc", "Tyrobp", "Trem2", "Ctss"],
    "Oligodendrocyte": ["Mbp", "Plp1", "Mog", "Mobp", "Mag", "Cnp", "Olig1", "Olig2", "Pdgfra"],
    "Vascular": ["Cldn5", "Flt1", "Pecam1", "Vtn", "Pdgfrb", "Rgs5", "Kdr", "Acta2"],
}


def build_marker_pseudo_reference(slide_genes: list[str], counts: np.ndarray) -> pd.DataFrame:
    """Heuristic marker-enriched pseudo-reference used only when no real scRNA-seq --reference is supplied."""
    gmap = {g.lower(): g for g in slide_genes}
    markers = list(dict.fromkeys(gmap[m.lower()] for ms in CANONICAL_MARKERS.values() for m in ms if m.lower() in gmap))
    if len(markers) < 12:
        raise RuntimeError(f"Only {len(markers)} canonical markers matched.")
    mean_expr = np.maximum(counts[:, [slide_genes.index(g) for g in markers]].mean(axis=0), 0.05)
    rows = {}
    for ct, ms in CANONICAL_MARKERS.items():
        mset = {m.lower() for m in ms}
        rows[ct] = np.where([g.lower() in mset for g in markers], 4.0 * mean_expr + 1.5, 0.25 * mean_expr)
    return pd.DataFrame(rows, index=markers).T


def save_visium_maps(slide, res: dict, cell_types: list[str], out_png: Path) -> None:
    p, beta, ci_w = res["p_mean"], res["beta"], (res["p_hi"] - res["p_lo"]).mean(axis=1)
    top = np.argsort(p.mean(axis=0))[::-1][: min(3, len(cell_types))]
    fig, axes = plt.subplots(2, 3, figsize=(15, 9.5), dpi=200)
    x, y = slide.coords[:, 0], slide.coords[:, 1]
    panels = [
        *[(axes[0, k], p[:, idx], f"Predicted {cell_types[idx]}", "viridis") for k, idx in enumerate(top)],
        (axes[1, 0], slide.n_tilde, "H&E Nuclear Density (n_tilde)", "magma"),
        (axes[1, 1], beta, "Learned Lateral Diffusion Rate (beta_hat)", "inferno"),
        (axes[1, 2], ci_w, "Mean 90% Posterior CI Width", "cividis"),
    ]
    for ax, vals, title, cmap in panels:
        sc = ax.scatter(x, y, c=vals, s=14, cmap=cmap, edgecolors="none")
        ax.invert_yaxis()
        ax.set_aspect("equal")
        ax.set_title(title, fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
        fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle(f"Real 10x Visium Deconvolution: {slide.slide_id} ({slide.coords.shape[0]} spots)", fontsize=12)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample-id", default="V1_Mouse_Brain_Sagittal_Anterior")
    ap.add_argument("--reference", default=None, help="Real scRNA-seq reference (.h5ad or .csv).")
    ap.add_argument("--max-spots", type=int, default=0, help="Subsample spots (0 = full slide).")
    ap.add_argument("--max-genes", type=int, default=400)
    ap.add_argument("--train-iters", type=int, default=450)
    ap.add_argument("--test-iters", type=int, default=350)
    ap.add_argument("--output-dir", default="./results_visium_demo")
    args = ap.parse_args()

    import scanpy as sc

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    h5ad_cache = out_dir / f"{args.sample_id}.h5ad"
    t0 = time.time()
    if not h5ad_cache.exists():
        adata = sc.datasets.visium_sge(sample_id=args.sample_id, include_hires_tiff=False)
        adata.var_names_make_unique()
        adata.write_h5ad(h5ad_cache)

    slide = load_anndata(h5ad_cache, slide_id=args.sample_id, genotype="WT_10xVisium")
    if args.max_spots > 0 and slide.coords.shape[0] > args.max_spots:
        order = np.argsort(np.linalg.norm(slide.coords - np.median(slide.coords, axis=0), axis=1))[: args.max_spots]
        slide.coords, slide.counts, slide.n_tilde = slide.coords[order], slide.counts[order], slide.n_tilde[order]
        slide.strata, slide.plip_raw = slide.strata[order], slide.plip_raw[order]
        if slide.he_feats is not None:
            slide.he_feats = slide.he_feats[order]
        if slide.barcodes is not None:
            slide.barcodes = [slide.barcodes[i] for i in order]

    ref_df, smask = load_reference_signatures(args.reference) if args.reference else (
        build_marker_pseudo_reference(slide.gene_names, slide.counts), build_stratum_mask(list(CANONICAL_MARKERS))
    )
    slide, ref_mat, cell_types, smask, shared = align_slide_and_reference(slide, ref_df, smask, args.max_genes)
    fit_project_pca([slide], None, k=min(16, slide.plip_raw.shape[1]))
    build_spatial_graphs(slide)

    classical = MorphoBayesianDeconvolver(ref_mat, stratum_mask=smask)
    classical.fit_training_priors([slide])
    st = build_slide_tensors(slide, classical.train_anchor_w[0])
    res = LearnedDeconvolver(classical.ref_g * classical.umi_scale, smask, "learned", args.train_iters, args.test_iters, seed=42).fit([st]).infer(st)

    df = pd.DataFrame(res["p_mean"], index=slide.barcodes, columns=cell_types)
    df["total_cells_hat"], df["beta_hat"], df["mean_ci90_width"] = res["w_mean"].sum(1), res["beta"], (res["p_hi"] - res["p_lo"]).mean(1)
    df.to_csv(out_dir / f"{args.sample_id}_deconvolution.csv")
    save_visium_maps(slide, res, cell_types, out_dir / f"{args.sample_id}_spatial_maps.png")
    print(f"Finished {args.sample_id} ({slide.coords.shape[0]} spots x {len(shared)} genes) in {time.time() - t0:.1f}s -> {out_dir}")


if __name__ == "__main__":
    main()
