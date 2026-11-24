#!/usr/bin/env python3
"""Fetch and run Morpho-Bayesian Deconvolution on a public 10x Mouse Brain Visium slide.

Downloads the public 10x Genomics Mouse Brain Sagittal Anterior Visium dataset via
`scanpy.datasets.visium_sge`, builds a marker-anchored canonical mouse brain reference
panel from curated literature markers (or accepts a user-provided scRNA-seq `.h5ad` / CSV
reference via `--reference`), and runs `LearnedDeconvolver` with full spatial maps.

Usage:
    python scripts/fetch_visium_mouse_brain.py --output-dir ./results_visium_demo
    python scripts/fetch_visium_mouse_brain.py --reference /path/to/allen_brain_ref.h5ad
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from morpho_deconv.classical import MorphoBayesianDeconvolver
from morpho_deconv.graphs import build_spatial_graphs, fit_project_pca
from morpho_deconv.io import align_slide_and_reference, load_anndata, load_reference_signatures
from morpho_deconv.learned import LearnedDeconvolver, build_slide_tensors
from morpho_deconv.types import build_stratum_mask


# Curated Allen Brain Atlas mouse canonical lineage markers for zero-friction demo runs
# when no external scRNA-seq reference `.h5ad` is supplied.
CANONICAL_MOUSE_MARKERS: dict[str, list[str]] = {
    "Ctx_Excitatory": ["Slc17a7", "Satb2", "Neurod6", "Camk2a", "Rorb", "Cux2", "Fezf2", "Bcl11b", "Tbr1"],
    "Hpf_Pyramidal": ["Spink8", "Fibcd1", "Wfs1", "Prox1", "C1ql2", "Calb1", "Grik4", "Neurod2"],
    "Inh_GABAergic": ["Gad1", "Gad2", "Slc32a1", "Pvalb", "Sst", "Vip", "Lamp5", "Npy", "Calb2"],
    "Astrocyte": ["Aqp4", "Gfap", "Aldh1l1", "Slc1a2", "Slc1a3", "S100b", "Gja1", "Apoe"],
    "Microglia": ["Cx3cr1", "P2ry12", "Tmem119", "C1qa", "C1qb", "C1qc", "Tyrobp", "Trem2", "Ctss"],
    "Oligodendrocyte": ["Mbp", "Plp1", "Mog", "Mobp", "Mag", "Cnp", "Olig1", "Olig2", "Pdgfra"],
    "Vascular": ["Cldn5", "Flt1", "Pecam1", "Vtn", "Pdgfrb", "Rgs5", "Kdr", "Acta2"],
}


def build_marker_reference(slide_genes: list[str], counts: np.ndarray) -> pd.DataFrame:
    """Constructs a clean marker-based signature matrix restricted to genes present in the slide."""
    gene_map = {g.lower(): g for g in slide_genes}
    present_markers: list[str] = []
    for markers in CANONICAL_MOUSE_MARKERS.values():
        for m in markers:
            if m.lower() in gene_map and gene_map[m.lower()] not in present_markers:
                present_markers.append(gene_map[m.lower()])
    if len(present_markers) < 12:
        raise RuntimeError(f"Only {len(present_markers)} canonical markers matched the dataset genes.")

    # Empirical mean expression baseline + 8x enrichment on canonical lineage markers
    g_idx = [slide_genes.index(g) for g in present_markers]
    mean_expr = np.maximum(counts[:, g_idx].mean(axis=0), 0.05)
    rows = {}
    for ct, markers in CANONICAL_MOUSE_MARKERS.items():
        prof = 0.25 * mean_expr.copy()
        m_set = {m.lower() for m in markers}
        for j, g in enumerate(present_markers):
            if g.lower() in m_set:
                prof[j] = 4.0 * mean_expr[j] + 1.5
        rows[ct] = prof
    return pd.DataFrame(rows, index=present_markers).T


def save_visium_maps(slide, res: dict, cell_types: list[str], out_png: Path) -> None:
    p = res["p_mean"]
    beta = res["beta"]
    ci_w = (res["p_hi"] - res["p_lo"]).mean(axis=1)
    n_show = min(4, len(cell_types))
    top_cts = np.argsort(p.mean(axis=0))[::-1][:n_show]

    fig, axes = plt.subplots(2, 3, figsize=(15, 9.5), dpi=200)
    x, y = slide.coords[:, 0], slide.coords[:, 1]
    panels = [
        (axes[0, 0], p[:, top_cts[0]], f"Predicted {cell_types[top_cts[0]]}", "viridis"),
        (axes[0, 1], p[:, top_cts[1]] if n_show > 1 else p[:, 0], f"Predicted {cell_types[top_cts[1]]}" if n_show > 1 else "", "viridis"),
        (axes[0, 2], p[:, top_cts[2]] if n_show > 2 else p[:, 0], f"Predicted {cell_types[top_cts[2]]}" if n_show > 2 else "", "viridis"),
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
    parser = argparse.ArgumentParser(description="Fetch & run Morpho-Bayesian Deconvolution on public 10x Mouse Brain Visium.")
    parser.add_argument("--sample-id", type=str, default="V1_Mouse_Brain_Sagittal_Anterior")
    parser.add_argument("--reference", type=str, default=None, help="Optional path to scRNA-seq reference (.h5ad or .csv).")
    parser.add_argument("--max-spots", type=int, default=800, help="Subsample spots for fast CPU demo (0 = all spots).")
    parser.add_argument("--max-genes", type=int, default=400)
    parser.add_argument("--train-iters", type=int, default=400)
    parser.add_argument("--test-iters", type=int, default=350)
    parser.add_argument("--output-dir", type=str, default="./results_visium_demo")
    args = parser.parse_args()

    try:
        import scanpy as sc
    except ImportError as exc:
        raise ImportError("Install scanpy (`pip install -e '.[visium-fetch]'`) to fetch public 10x Visium datasets.") from exc

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    h5ad_cache = out_dir / f"{args.sample_id}.h5ad"

    t0 = time.time()
    if not h5ad_cache.exists():
        print(f"Downloading 10x Genomics Visium dataset '{args.sample_id}' via scanpy...")
        adata = sc.datasets.visium_sge(sample_id=args.sample_id, include_hires_tiff=False)
        adata.var_names_make_unique()
        adata.write_h5ad(h5ad_cache)
    else:
        print(f"Using cached dataset: {h5ad_cache}")

    slide = load_anndata(h5ad_cache, slide_id=args.sample_id, genotype="WT_10xVisium")
    if args.max_spots > 0 and slide.coords.shape[0] > args.max_spots:
        # Take a spatially contiguous crop around the slide center to preserve local neighborhoods
        center = np.median(slide.coords, axis=0)
        order = np.argsort(np.linalg.norm(slide.coords - center, axis=1))[: args.max_spots]
        slide.coords = slide.coords[order]
        slide.counts = slide.counts[order]
        slide.n_tilde = slide.n_tilde[order]
        slide.strata = slide.strata[order]
        slide.plip_raw = slide.plip_raw[order]
        if slide.he_feats is not None:
            slide.he_feats = slide.he_feats[order]
        if slide.barcodes is not None:
            slide.barcodes = [slide.barcodes[i] for i in order]

    if args.reference:
        ref_df, smask = load_reference_signatures(args.reference)
    else:
        ref_df = build_marker_reference(slide.gene_names, slide.counts)
        smask = build_stratum_mask(list(ref_df.index))

    slide, ref_mat, cell_types, smask, shared_genes = align_slide_and_reference(
        slide, ref_df, stratum_mask=smask, max_genes=args.max_genes
    )
    print(f"Aligned {slide.coords.shape[0]} spots x {len(shared_genes)} genes across {len(cell_types)} cell types.")

    fit_project_pca([slide], None, k=min(16, slide.plip_raw.shape[1]))
    build_spatial_graphs(slide)

    classical = MorphoBayesianDeconvolver(ref_mat, stratum_mask=smask)
    classical.fit_training_priors([slide])
    ref_scaled = classical.ref_g * classical.umi_scale

    st = build_slide_tensors(slide, classical.train_anchor_w[0])
    dec = LearnedDeconvolver(
        ref_scaled, smask, mode="learned", train_iters=args.train_iters, test_iters=args.test_iters, seed=42
    ).fit([st])
    res = dec.infer(st)

    df_out = pd.DataFrame(res["p_mean"], index=slide.barcodes, columns=cell_types)
    df_out["total_cells_hat"] = res["w_mean"].sum(axis=1)
    df_out["beta_hat"] = res["beta"]
    df_out["mean_ci90_width"] = (res["p_hi"] - res["p_lo"]).mean(axis=1)
    df_out.to_csv(out_dir / f"{args.sample_id}_deconvolution.csv")
    save_visium_maps(slide, res, cell_types, out_dir / f"{args.sample_id}_spatial_maps.png")
    print(f"Finished real Visium demo in {time.time() - t0:.1f}s -> {out_dir}")


if __name__ == "__main__":
    main()
