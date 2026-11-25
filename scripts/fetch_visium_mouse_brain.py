#!/usr/bin/env python3
"""Real-tissue validation on 10x Visium Mouse Brain Sagittal Anterior + Allen/BICCN MOp snRNA-seq.

Downloads (if not cached in ./data/):
  1. 10x Genomics Space Ranger raw_feature_bc_matrix.h5 + spatial/ (tissue + off-tissue glass spots + H&E hires)
  2. Allen Institute / BICCN Mouse Motor Cortex snRNA-seq atlas (26,431 nuclei, 18 subclasses; Yao et al. 2021)

Runs full-slide deconvolution (2,695 tissue spots + peripheral glass spots), saves spatial laminar maps
and per-spot outputs, and runs an 80/20 held-out gene benchmark comparing Ext_NNLS, Ext_SpotClean_2Step,
M0_Baseline, M6a, M6b, and M6_Learned_MorphoKernel on real tissue.
"""

from __future__ import annotations

import argparse
import gzip
from pathlib import Path
import shutil
import tarfile
import time
import urllib.request

import anndata as ad
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse, stats
import torch

from morpho_deconv.classical import MorphoBayesianDeconvolver
from morpho_deconv.graphs import build_spatial_graphs, fit_project_pca
from morpho_deconv.io import align_slide_and_reference, load_reference_signatures, load_visium_spaceranger
from morpho_deconv.learned import LearnedDeconvolver, build_slide_tensors
from morpho_deconv.types import build_stratum_mask

VISIUM_RAW_URL = "https://cf.10xgenomics.com/samples/spatial-exp/1.1.0/V1_Mouse_Brain_Sagittal_Anterior/V1_Mouse_Brain_Sagittal_Anterior_raw_feature_bc_matrix.h5"
VISIUM_SPATIAL_URL = "https://cf.10xgenomics.com/samples/spatial-exp/1.1.0/V1_Mouse_Brain_Sagittal_Anterior/V1_Mouse_Brain_Sagittal_Anterior_spatial.tar.gz"
ALLEN_SNRNA_URL = "https://storage.googleapis.com/tommaso-brain-data/tangram_demo/mop_sn_tutorial.h5ad.gz"


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        print(f"Downloading {url} -> {dest}...", flush=True)
        urllib.request.urlretrieve(url, dest)


def ensure_real_datasets(data_dir: Path) -> tuple[Path, Path]:
    outs = data_dir / "visium_anterior" / "outs"
    raw_h5 = outs / "raw_feature_bc_matrix.h5"
    _download(VISIUM_RAW_URL, raw_h5)
    if not (outs / "spatial" / "tissue_hires_image.png").exists():
        tgz = data_dir / "visium_anterior" / "spatial.tar.gz"
        _download(VISIUM_SPATIAL_URL, tgz)
        with tarfile.open(tgz, "r:gz") as tf:
            tf.extractall(outs)

    sn_h5ad = data_dir / "allen_snrna" / "mop_sn_tutorial.h5ad"
    if not sn_h5ad.exists():
        gz = sn_h5ad.with_suffix(".h5ad.gz")
        _download(ALLEN_SNRNA_URL, gz)
        with gzip.open(gz, "rb") as f_in, open(sn_h5ad, "wb") as f_out:
            shutil.copyfileobj(f_in, f_out)
    return outs, sn_h5ad


def build_allen_subclass_reference(
    sn_h5ad: Path, slide_genes: list[str], out_csv: Path, top_per_subclass: int = 25, max_genes: int = 350
) -> pd.DataFrame:
    """Computes real empirical subclass mean UMI profiles from 26,431 Allen/BICCN snRNA-seq nuclei."""
    if out_csv.exists():
        return pd.read_csv(out_csv, index_col=0)

    adata = ad.read_h5ad(sn_h5ad)
    labels = adata.obs["subclass_label"].astype(str).to_numpy()
    subclasses = sorted(np.unique(labels))
    sn_genes = list(adata.var_names.astype(str))
    sn_map = {g: i for i, g in enumerate(sn_genes)}
    shared = [g for g in slide_genes if g in sn_map]
    col_idx = np.array([sn_map[g] for g in shared], dtype=np.int64)

    x_mat = adata.X[:, col_idx]
    if sparse.issparse(x_mat):
        x_mat = x_mat.tocsr()

    # Exact empirical mean UMI count per subclass across all real nuclei
    means = np.zeros((len(subclasses), len(shared)), dtype=np.float64)
    for k, sc_name in enumerate(subclasses):
        idx = np.where(labels == sc_name)[0]
        means[k] = np.asarray(x_mat[idx].mean(axis=0)).ravel()

    # Select top subclass-specific marker genes (highest log fold-change vs rest + minimum mean expression)
    eps = 0.05
    chosen: list[int] = []
    seen: set[int] = set()
    for k in range(len(subclasses)):
        other = np.delete(means, k, axis=0).mean(axis=0)
        lfc = np.log2((means[k] + eps) / (other + eps))
        score = np.where(means[k] >= 0.15, lfc, -1e9)
        for g_i in np.argsort(score)[::-1][:top_per_subclass]:
            gi = int(g_i)
            if gi not in seen and score[gi] > 0.5:
                seen.add(gi)
                chosen.append(gi)
    if len(chosen) > max_genes:
        g_sub = means[:, chosen]
        cv = g_sub.std(axis=0) / np.maximum(g_sub.mean(axis=0), 1e-6)
        chosen = [chosen[i] for i in np.argsort(cv)[::-1][:max_genes]]
    chosen = sorted(chosen)

    ref_df = pd.DataFrame(means[:, chosen], index=subclasses, columns=[shared[i] for i in chosen])
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    ref_df.to_csv(out_csv)
    print(f"Built real Allen/BICCN snRNA-seq reference ({len(subclasses)} subclasses x {ref_df.shape[1]} markers from {adata.n_obs:,} nuclei) -> {out_csv}", flush=True)
    return ref_df


def save_visium_laminar_maps(slide, res: dict, cell_types: list[str], out_png: Path) -> None:
    p, beta, ci_w = res["p_mean"], res["beta"], (res["p_hi"] - res["p_lo"]).mean(axis=1)
    ct_idx = {c: i for i, c in enumerate(cell_types)}
    # 2x4 panel: cortical laminar cascade (L2/3 IT -> L5 IT -> L6 CT -> Oligo) + Vascular + H&E + beta + CI width
    fig, axes = plt.subplots(2, 4, figsize=(18, 8.8), dpi=200)
    x, y = slide.coords[:, 0], slide.coords[:, 1]
    vasc_cols = [ct_idx[c] for c in ("VLMC", "Endo", "Peri") if c in ct_idx]
    vasc_p = p[:, vasc_cols].sum(axis=1) if vasc_cols else p[:, 0]

    panels = [
        (axes[0, 0], p[:, ct_idx["L2/3 IT"]], "A. Cortex Layer 2/3 (L2/3 IT)", "viridis"),
        (axes[0, 1], p[:, ct_idx["L5 IT"]], "B. Cortex Layer 5 (L5 IT)", "viridis"),
        (axes[0, 2], p[:, ct_idx["L6 CT"]], "C. Cortex Layer 6 (L6 CT)", "viridis"),
        (axes[0, 3], p[:, ct_idx["Oligo"]], "D. White Matter (Oligodendrocyte)", "viridis"),
        (axes[1, 0], vasc_p, "E. Meninges & Vessels (VLMC+Endo+Peri)", "viridis"),
        (axes[1, 1], slide.n_tilde, "F. OpenCV H&E Nuclear Density (n_tilde)", "magma"),
        (axes[1, 2], beta, "G. Learned Lateral Diffusion Rate (beta_hat)", "inferno"),
        (axes[1, 3], ci_w, "H. Mean 90% HC1 Sandwich CI Width", "cividis"),
    ]
    for ax, vals, title, cmap in panels:
        vmax = float(np.percentile(vals, 99.5)) if vals.max() > 0 else 1.0
        sc = ax.scatter(x, y, c=vals, s=11, cmap=cmap, vmin=0.0, vmax=max(vmax, 1e-3), edgecolors="none")
        ax.invert_yaxis()
        ax.set_aspect("equal")
        ax.set_title(title, fontsize=9.5)
        ax.set_xticks([])
        ax.set_yticks([])
        fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.03)

    n_off = slide.off_coords.shape[0] if slide.off_coords is not None else 0
    fig.suptitle(
        f"Real 10x Visium Space Ranger ({slide.coords.shape[0]} tissue + {n_off} glass spots) + Allen/BICCN snRNA-seq (18 subclasses)",
        fontsize=11.5,
    )
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)


def run_heldout_gene_benchmark(
    slide_full, ref_df: pd.DataFrame, smask: np.ndarray, train_iters: int, test_iters: int, seed: int = 42
) -> pd.DataFrame:
    """80/20 held-out marker gene validation on real 10x Visium tissue (strictly blind to held-out genes)."""
    genes = list(ref_df.columns)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(genes))
    n_hold = max(20, len(genes) // 5)
    hold_idx = np.sort(perm[:n_hold])
    train_idx = np.sort(perm[n_hold:])
    train_genes = [genes[i] for i in train_idx]
    hold_genes = [genes[i] for i in hold_idx]

    # Align slide strictly to the 80% training genes
    slide_tr, ref_tr, _, smask_tr, _ = align_slide_and_reference(slide_full, ref_df[train_genes], smask)
    fit_project_pca([slide_tr], None, k=min(16, slide_tr.plip_raw.shape[1]))
    build_spatial_graphs(slide_tr)

    # Extract true held-out counts on the 20% unseen genes
    g_map = {g: i for i, g in enumerate(slide_full.gene_names)}
    x_hold = slide_full.counts[:, [g_map[g] for g in hold_genes]].astype(np.float64)
    r_hold = ref_df[hold_genes].to_numpy(dtype=np.float64)

    classical = MorphoBayesianDeconvolver(ref_tr, stratum_mask=smask_tr)
    classical.fit_training_priors([slide_tr])
    ref_scaled = classical.ref_g * classical.umi_scale

    outs: dict[str, tuple[np.ndarray, np.ndarray | None]] = {
        "Ext_NNLS": (classical.solve_nnls(slide_tr)[0], None),
        "Ext_SpotClean_2Step": (classical.solve_spotclean_twostep(slide_tr)[0], None),
        "M0_Baseline": (classical.solve_slide(slide_tr, np.full(slide_tr.coords.shape[0], classical.n_hat), tau_w=0.15)[0], None),
    }

    st = build_slide_tensors(slide_tr, classical.train_anchor_w[0])
    base = LearnedDeconvolver(ref_scaled, smask_tr, "none", train_iters, test_iters, seed=seed).fit_stage1([st])
    for mode, mname in (("none", "M6a_Learned_NoUnmix"), ("global", "M6b_Learned_GlobalKernel"), ("learned", "M6_Learned_MorphoKernel")):
        dec = base.clone_for_mode(mode).fit_stage2_kernel([st])
        res = dec.infer(st, n_post=200)
        with torch.no_grad():
            w_t = torch.as_tensor(res["w_mean"], dtype=st.counts_t.dtype, device=dec.device)
            w_cap = dec.model.capture_tissue(w_t, st).cpu().numpy()
        outs[mname] = (w_cap, res)

    rows = []
    lib_hold = np.maximum(x_hold.sum(axis=1, keepdims=True), 1.0)
    x_norm = np.log1p(x_hold / lib_hold * 1e4)
    for mname, (w_eff, res) in outs.items():
        pred_raw = np.maximum(w_eff @ r_hold, 1e-8)
        pred_norm = np.log1p(pred_raw / np.maximum(pred_raw.sum(axis=1, keepdims=True), 1e-8) * 1e4)
        pears, spears, cosines = [], [], []
        for g in range(len(hold_genes)):
            if x_norm[:, g].std() > 1e-6 and pred_norm[:, g].std() > 1e-6:
                pears.append(stats.pearsonr(x_norm[:, g], pred_norm[:, g])[0])
                spears.append(stats.spearmanr(x_norm[:, g], pred_norm[:, g])[0])
                cosines.append(float(np.dot(x_norm[:, g], pred_norm[:, g]) / (np.linalg.norm(x_norm[:, g]) * np.linalg.norm(pred_norm[:, g]) + 1e-12)))
        rows.append({
            "Model": mname,
            "n_holdout_genes": len(hold_genes),
            "Mean_Gene_Pearson_r": float(np.mean(pears)),
            "Median_Gene_Pearson_r": float(np.median(pears)),
            "Mean_Gene_Spearman_rho": float(np.mean(spears)),
            "Mean_Gene_Cosine": float(np.mean(cosines)),
            "Lambda_um": res["hyper"]["lambda_um"] if res is not None else float("nan"),
            "Beta_mean": float(res["beta"].mean()) if res is not None else float("nan"),
        })
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="./data")
    ap.add_argument("--output-dir", default="./results_visium_demo")
    ap.add_argument("--reference", default=None, help="Optional custom scRNA-seq reference (.csv/.h5ad).")
    ap.add_argument("--train-iters", type=int, default=450)
    ap.add_argument("--test-iters", type=int, default=350)
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    t0 = time.time()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    outs_dir, sn_h5ad = ensure_real_datasets(Path(args.data_dir))
    slide_raw = load_visium_spaceranger(outs_dir, slide_id="V1_Mouse_Brain_Sagittal_Anterior", genotype="WT_10xVisium")
    print(f"Loaded real Space Ranger slide: {slide_raw.coords.shape[0]} tissue spots, {slide_raw.off_coords.shape[0]} peripheral glass spots, {len(slide_raw.gene_names)} genes.", flush=True)

    if args.reference:
        ref_df, smask = load_reference_signatures(args.reference)
    else:
        ref_csv = out_dir / "allen_mop_18subclasses_ref.csv"
        ref_df = build_allen_subclass_reference(sn_h5ad, slide_raw.gene_names, ref_csv)
        smask = build_stratum_mask(list(ref_df.index))

    # 1. Full-slide 18-subclass deconvolution using ALL aligned markers + real off-tissue glass spots
    slide, ref_mat, cell_types, smask, shared = align_slide_and_reference(slide_raw, ref_df, smask)
    fit_project_pca([slide], None, k=min(16, slide.plip_raw.shape[1]))
    build_spatial_graphs(slide)

    classical = MorphoBayesianDeconvolver(ref_mat, stratum_mask=smask)
    classical.fit_training_priors([slide])
    st = build_slide_tensors(slide, classical.train_anchor_w[0])
    t_fit = time.time()
    dec = LearnedDeconvolver(classical.ref_g * classical.umi_scale, smask, "learned", args.train_iters, args.test_iters, seed=42).fit([st])
    res = dec.infer(st)
    fit_sec = time.time() - t_fit
    print(f"Full-slide deconvolution ({slide.coords.shape[0]} spots x {len(shared)} genes, {len(cell_types)} real snRNA-seq subclasses) in {fit_sec:.1f}s | hyper={res['hyper']}", flush=True)

    df = pd.DataFrame(res["p_mean"], index=slide.barcodes, columns=cell_types)
    df["total_cells_hat"], df["beta_hat"], df["mean_ci90_width"] = res["w_mean"].sum(1), res["beta"], (res["p_hi"] - res["p_lo"]).mean(1)
    df["n_tilde"] = slide.n_tilde
    df.to_csv(out_dir / "V1_Mouse_Brain_Sagittal_Anterior_deconvolution.csv")
    save_visium_laminar_maps(slide, res, cell_types, out_dir / "V1_Mouse_Brain_Sagittal_Anterior_spatial_maps.png")

    # 2. Quantitative 80/20 held-out marker gene validation on real tissue
    df_hold = run_heldout_gene_benchmark(slide_raw, ref_df, smask, args.train_iters, args.test_iters, seed=42)
    df_hold.to_csv(out_dir / "real_visium_heldout_gene_benchmark.csv", index=False)
    print("\n=== REAL 10x VISIUM HELD-OUT GENE BENCHMARK (20% UNSEEN GENES) ===")
    print(df_hold.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # 3. Cortical laminar & edge-diffusion summary
    low_q = np.quantile(slide.n_tilde, 0.15)
    high_q = np.quantile(slide.n_tilde, 0.50)
    b_low = res["beta"][slide.n_tilde <= low_q].mean()
    b_high = res["beta"][slide.n_tilde >= high_q].mean()
    rho_umi = stats.spearmanr(res["beta"], slide.counts.sum(axis=1))
    print(f"\nEdge/low-density beta_hat ({b_low:.4f}) vs dense parenchyma ({b_high:.4f}) = {b_low / b_high:.2f}x")
    print(f"Spearman(beta_hat, UMI) = {rho_umi.statistic:.4f} (p={rho_umi.pvalue:.3e})")
    print(f"Total runtime: {time.time() - t0:.1f}s -> {out_dir}")


if __name__ == "__main__":
    main()
