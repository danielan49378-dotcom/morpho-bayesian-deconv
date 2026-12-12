#!/usr/bin/env python3
"""Multi-slide 10x Visium v4.0 validation: 3-plane mouse brain, zero-shot cross-slide physics transfer,
subcellular transcript mobility discovery, SPIS pathology QC (incl. Human Glioblastoma), and phantom L-R elimination.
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
import numpy as np
import pandas as pd
from scipy import sparse, stats
import torch

from morpho_deconv.classical import MorphoBayesianDeconvolver
from morpho_deconv.debleed import (
    analyze_spatial_ligand_receptor_crosstalk,
    compute_permeabilization_integrity_score,
    reconstruct_somatic_counts,
)
from morpho_deconv.graphs import build_spatial_graphs, fit_project_pca
from morpho_deconv.io import align_slide_and_reference, load_visium_spaceranger
from morpho_deconv.learned import LearnedDeconvolver, build_slide_tensors
from morpho_deconv.types import build_stratum_mask

DATASETS_10X = {
    "V1_Mouse_Brain_Sagittal_Anterior": (
        "visium_anterior",
        "https://cf.10xgenomics.com/samples/spatial-exp/1.1.0/V1_Mouse_Brain_Sagittal_Anterior/V1_Mouse_Brain_Sagittal_Anterior_raw_feature_bc_matrix.h5",
        "https://cf.10xgenomics.com/samples/spatial-exp/1.1.0/V1_Mouse_Brain_Sagittal_Anterior/V1_Mouse_Brain_Sagittal_Anterior_spatial.tar.gz",
    ),
    "V1_Mouse_Brain_Sagittal_Posterior": (
        "visium_posterior",
        "https://cf.10xgenomics.com/samples/spatial-exp/1.1.0/V1_Mouse_Brain_Sagittal_Posterior/V1_Mouse_Brain_Sagittal_Posterior_raw_feature_bc_matrix.h5",
        "https://cf.10xgenomics.com/samples/spatial-exp/1.1.0/V1_Mouse_Brain_Sagittal_Posterior/V1_Mouse_Brain_Sagittal_Posterior_spatial.tar.gz",
    ),
    "V1_Adult_Mouse_Brain_Coronal": (
        "visium_coronal",
        "https://cf.10xgenomics.com/samples/spatial-exp/1.1.0/V1_Adult_Mouse_Brain/V1_Adult_Mouse_Brain_raw_feature_bc_matrix.h5",
        "https://cf.10xgenomics.com/samples/spatial-exp/1.1.0/V1_Adult_Mouse_Brain/V1_Adult_Mouse_Brain_spatial.tar.gz",
    ),
    "Human_Glioblastoma_Visium": (
        "visium_human_gbm",
        "https://cf.10xgenomics.com/samples/spatial-exp/1.2.0/Parent_Visium_Human_Glioblastoma/Parent_Visium_Human_Glioblastoma_raw_feature_bc_matrix.h5",
        "https://cf.10xgenomics.com/samples/spatial-exp/1.2.0/Parent_Visium_Human_Glioblastoma/Parent_Visium_Human_Glioblastoma_spatial.tar.gz",
    ),
}
ALLEN_SNRNA_URL = "https://storage.googleapis.com/tommaso-brain-data/tangram_demo/mop_sn_tutorial.h5ad.gz"

# Known subcellular compartment benchmarks in neuroscience (nuclear TFs/lncRNAs vs somatodendritic/synaptic/myelin cytosolic mRNAs)
NUCLEAR_ENRICHED_MARKERS = {
    "Malat1", "Meg3", "Xist", "Snhg11", "Satb2", "Cux2", "Rorb", "Foxp2", "Tle4", "Bcl11b",
    "Fezf2", "Sox10", "Olig1", "Olig2", "Sox9", "Lhx6", "Prox1", "Neurod6", "Neurod2", "Tbr1",
    "Mef2c", "Zbtb20", "Nr4a2", "Etv1", "Tshz2", "Pou3f1", "Pou3f2", "Nfib", "Nfia", "Tox",
}
CYTOSOLIC_NEUROPIL_MARKERS = {
    "Camk2a", "Snap25", "Calm1", "Calm2", "Atp1b1", "Map2", "Mbp", "Plp1", "Mobp", "Mag",
    "Mog", "Cnp", "Apoe", "Cst3", "Sparcl1", "Aldoc", "Slc1a2", "Slc1a3", "Gad1", "Gad2",
    "Slc17a7", "Syp", "Vamp2", "Nefl", "Nefm", "Pvalb", "Sst", "Npy", "Cck", "Penk", "Ttr", "Ptgds",
}


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        print(f"Downloading {url} -> {dest}...", flush=True)
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as f:
            shutil.copyfileobj(r, f)


def ensure_spaceranger_slide(data_dir: Path, key: str) -> Path:
    folder, h5_url, sp_url = DATASETS_10X[key]
    outs = data_dir / folder / "outs"
    _download(h5_url, outs / "raw_feature_bc_matrix.h5")
    if not (outs / "spatial" / "tissue_hires_image.png").exists():
        tgz = data_dir / folder / "spatial.tar.gz"
        _download(sp_url, tgz)
        with tarfile.open(tgz, "r:gz") as tf:
            tf.extractall(outs)
    return outs


def ensure_allen_snrna(data_dir: Path) -> Path:
    sn_h5ad = data_dir / "allen_snrna" / "mop_sn_tutorial.h5ad"
    if not sn_h5ad.exists():
        gz = sn_h5ad.with_suffix(".h5ad.gz")
        _download(ALLEN_SNRNA_URL, gz)
        with gzip.open(gz, "rb") as f_in, open(sn_h5ad, "wb") as f_out:
            shutil.copyfileobj(f_in, f_out)
    return sn_h5ad


def build_allen_subclass_reference(
    sn_h5ad: Path, shared_genes: list[str], out_csv: Path, top_per_subclass: int = 25, max_genes: int = 350
) -> pd.DataFrame:
    if out_csv.exists():
        df = pd.read_csv(out_csv, index_col=0)
        keep = [g for g in df.columns if g in set(shared_genes)]
        if len(keep) >= 250:
            return df[keep]

    adata = ad.read_h5ad(sn_h5ad)
    labels = adata.obs["subclass_label"].astype(str).to_numpy()
    subclasses = sorted(np.unique(labels))
    sn_genes = list(adata.var_names.astype(str))
    sn_map = {g: i for i, g in enumerate(sn_genes)}
    shared = [g for g in shared_genes if g in sn_map]
    col_idx = np.array([sn_map[g] for g in shared], dtype=np.int64)

    x_mat = adata.X[:, col_idx]
    if sparse.issparse(x_mat):
        x_mat = x_mat.tocsr()

    means = np.zeros((len(subclasses), len(shared)), dtype=np.float64)
    for k, sc_name in enumerate(subclasses):
        idx = np.where(labels == sc_name)[0]
        means[k] = np.asarray(x_mat[idx].mean(axis=0)).ravel()

    eps = 0.05
    chosen, seen = [], set()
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
    return ref_df


def evaluate_heldout_genes_and_glass(
    slide_raw, ref_df: pd.DataFrame, smask: np.ndarray, train_iters: int, test_iters: int,
    frozen_transfer_dec: LearnedDeconvolver | None = None, frozen_pca: tuple | None = None, seed: int = 42,
) -> pd.DataFrame:
    """Evaluates 80/20 unseen genes AND out-of-sample bare-glass total bleed intensity on a real Visium slide."""
    genes = list(ref_df.columns)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(genes))
    n_hold = max(20, len(genes) // 5)
    hold_idx = np.sort(perm[:n_hold])
    train_idx = np.sort(perm[n_hold:])
    train_genes = [genes[i] for i in train_idx]
    hold_genes = [genes[i] for i in hold_idx]

    slide_tr, ref_tr, _, smask_tr, _ = align_slide_and_reference(slide_raw, ref_df[train_genes], smask)
    if frozen_pca is not None:
        p_mean, p_std, p_basis = frozen_pca
        slide_tr.plip_pca = ((slide_tr.plip_raw - p_mean) / p_std) @ p_basis
    else:
        fit_project_pca([slide_tr], None, k=min(16, slide_tr.plip_raw.shape[1]))
    build_spatial_graphs(slide_tr)

    g_map = {g: i for i, g in enumerate(slide_raw.gene_names)}
    x_hold = slide_raw.counts[:, [g_map[g] for g in hold_genes]].astype(np.float64)
    off_hold = slide_raw.off_counts[:, [g_map[g] for g in hold_genes]].astype(np.float64)
    r_hold = ref_df[hold_genes].to_numpy(dtype=np.float64)

    classical = MorphoBayesianDeconvolver(ref_tr, stratum_mask=smask_tr)
    classical.fit_training_priors([slide_tr])
    ref_scaled = classical.ref_g * classical.umi_scale

    outs: dict[str, tuple[np.ndarray, np.ndarray | None, dict | None]] = {
        "Ext_NNLS": (classical.solve_nnls(slide_tr)[0], None, None),
        "Ext_SpotClean_2Step": (classical.solve_spotclean_twostep(slide_tr)[0], None, None),
        "M0_Baseline": (classical.solve_slide(slide_tr, np.full(slide_tr.coords.shape[0], classical.n_hat), tau_w=0.15)[0], None, None),
    }

    st = build_slide_tensors(slide_tr, classical.train_anchor_w[0])
    base = LearnedDeconvolver(ref_scaled, smask_tr, "none", train_iters, test_iters, seed=seed).fit_stage1([st])
    learned_dec = None
    for mode, mname in (("none", "M6a_Learned_NoUnmix"), ("global", "M6b_Learned_GlobalKernel"), ("learned", "M6_Learned_MorphoKernel")):
        dec = base.clone_for_mode(mode).fit_stage2_kernel([st])
        if mode == "learned":
            learned_dec = dec
        res = dec.infer(st, n_post=200)
        with torch.no_grad():
            w_t = torch.as_tensor(res["w_mean"], dtype=st.counts_t.dtype, device=dec.device)
            cap_all = dec.model.capture_all(w_t, st).cpu().numpy()
        outs[mname] = (cap_all[: st.n_tissue], cap_all[st.n_tissue :], res)

    if frozen_transfer_dec is not None:
        res_z = frozen_transfer_dec.infer(st, n_post=200)
        with torch.no_grad():
            w_tz = torch.as_tensor(res_z["w_mean"], dtype=st.counts_t.dtype, device=frozen_transfer_dec.device)
            cap_z = frozen_transfer_dec.model.capture_all(w_tz, st).cpu().numpy()
        outs["M6_ZeroShot_CrossSlide_Transfer"] = (cap_z[: st.n_tissue], cap_z[st.n_tissue :], res_z)

    rows = []
    lib_hold = np.maximum(x_hold.sum(axis=1, keepdims=True), 1.0)
    x_norm = np.log1p(x_hold / lib_hold * 1e4)
    glass_true_umi = off_hold.sum(axis=1)
    b_exp = np.asarray(slide_tr.adj_bleed.sum(axis=1)).ravel()
    bound_m = b_exp >= np.percentile(b_exp, 75.0)

    for mname, (w_eff_t, w_eff_g, res) in outs.items():
        pred_raw = np.maximum(w_eff_t @ r_hold, 1e-8)
        pred_norm = np.log1p(pred_raw / np.maximum(pred_raw.sum(axis=1, keepdims=True), 1e-8) * 1e4)
        pears, b_pears, spears, cosines = [], [], [], []
        for g in range(len(hold_genes)):
            if x_norm[:, g].std() > 1e-6 and pred_norm[:, g].std() > 1e-6:
                pears.append(stats.pearsonr(x_norm[:, g], pred_norm[:, g])[0])
                spears.append(stats.spearmanr(x_norm[:, g], pred_norm[:, g])[0])
                cosines.append(float(np.dot(x_norm[:, g], pred_norm[:, g]) / (np.linalg.norm(x_norm[:, g]) * np.linalg.norm(pred_norm[:, g]) + 1e-12)))
            if x_norm[bound_m, g].std() > 1e-6 and pred_norm[bound_m, g].std() > 1e-6:
                b_pears.append(stats.pearsonr(x_norm[bound_m, g], pred_norm[bound_m, g])[0])

        if w_eff_g is not None and w_eff_g.shape[0] > 5 and w_eff_g.sum() > 1e-6:
            glass_pred_umi = (w_eff_g @ r_hold).sum(axis=1)
            rho_glass = float(stats.spearmanr(glass_true_umi, glass_pred_umi)[0]) if glass_pred_umi.std() > 1e-8 else 0.0
            r_glass = float(stats.pearsonr(np.log1p(glass_true_umi), np.log1p(glass_pred_umi))[0]) if glass_pred_umi.std() > 1e-8 else 0.0
        else:
            rho_glass, r_glass = 0.0, 0.0

        rows.append({
            "Slide": slide_raw.slide_id,
            "Model": mname,
            "n_holdout_genes": len(hold_genes),
            "Mean_Gene_Pearson_r": float(np.mean(pears)),
            "Median_Gene_Pearson_r": float(np.median(pears)),
            "Boundary_Gene_Pearson_r": float(np.mean(b_pears)),
            "Mean_Gene_Spearman_rho": float(np.mean(spears)),
            "Mean_Gene_Cosine": float(np.mean(cosines)),
            "Unseen_Glass_LogUMI_Pearson_r": r_glass,
            "Unseen_Glass_UMI_Spearman_rho": rho_glass,
            "Lambda_um": res["hyper"]["lambda_um"] if res is not None else float("nan"),
            "Beta_mean": float(res["beta"].mean()) if res is not None else float("nan"),
        })
    return pd.DataFrame(rows), learned_dec, (slide_tr if frozen_transfer_dec is None else None)


def build_human_gbm_marker_reference(slide_gbm) -> tuple[pd.DataFrame, np.ndarray]:
    """Builds a literature-curated 6-compartment Human Glioblastoma signature reference on observed tumor genes."""
    signatures = {
        "GBM_MES_Hypoxic": ["VIM", "CD44", "CHI3L1", "VEGFA", "HILPDA", "ADM", "ANXA1", "ANXA2", "SERPINE1", "SPP1", "FN1", "MET"],
        "GBM_AC_OPC_Prolif": ["EGFR", "SOX2", "OLIG1", "OLIG2", "PDGFRA", "GFAP", "S100B", "BCAN", "NCAN", "PTPRZ1", "NES", "MKI67"],
        "Neuron_Parenchyma": ["SNAP25", "SYT1", "RBFOX3", "SLC17A7", "CAMK2A", "NRGN", "GAD1", "GAD2", "STMN2", "NEFL", "NEFM", "MAP2"],
        "Oligo_Myelin": ["MBP", "PLP1", "MOG", "MAG", "MOBP", "CNP", "CLDN11", "TF", "ERMN", "SOX10", "CRYAB", "APOD"],
        "TAM_Microglia_Myeloid": ["CD68", "CD163", "CSF1R", "AIF1", "TYROBP", "TREM2", "C1QA", "C1QB", "C1QC", "APOE", "HLA-DRA", "ITGAM"],
        "Endo_Vascular_Stroma": ["PECAM1", "VWF", "CLDN5", "FLT1", "COL1A1", "COL1A2", "COL3A1", "COL4A1", "PDGFRB", "ACTA2", "RGS5", "IGFBP7"],
    }
    g_set = {g.upper(): g for g in slide_gbm.gene_names}
    all_markers = sorted({g_set[m] for ms in signatures.values() for m in ms if m in g_set})
    g_idx = {g: i for i, g in enumerate(slide_gbm.gene_names)}
    x_sub = slide_gbm.counts[:, [g_idx[g] for g in all_markers]]

    cts = list(signatures.keys())
    mat = np.full((len(cts), len(all_markers)), 0.08, dtype=np.float64)
    col_map = {g: j for j, g in enumerate(all_markers)}
    gene_means = np.maximum(x_sub.mean(axis=0), 0.15)
    for k, ct in enumerate(cts):
        for m in signatures[ct]:
            if m in g_set and g_set[m] in col_map:
                j = col_map[g_set[m]]
                mat[k, j] = 6.0 * gene_means[j]
    ref_df = pd.DataFrame(mat, index=cts, columns=all_markers)
    smask = np.array([
        [1.0, 1.0, 1.0, 0.0, 0.0, 0.0],  # large tumor/neuronal nuclei
        [0.0, 0.0, 0.0, 1.0, 1.0, 0.0],  # glial/TAM nuclei
        [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],  # elongated vascular/stromal nuclei
    ], dtype=np.float64)
    return ref_df, smask


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="./data")
    ap.add_argument("--output-dir", default="./results_visium_v4")
    ap.add_argument("--train-iters", type=int, default=450)
    ap.add_argument("--test-iters", type=int, default=350)
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    t0 = time.time()
    data_dir = Path(args.data_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sn_h5ad = ensure_allen_snrna(data_dir)
    mouse_keys = [
        "V1_Mouse_Brain_Sagittal_Anterior",
        "V1_Mouse_Brain_Sagittal_Posterior",
        "V1_Adult_Mouse_Brain_Coronal",
    ]
    raw_slides = {}
    for key in mouse_keys:
        outs = ensure_spaceranger_slide(data_dir, key)
        s = load_visium_spaceranger(outs, slide_id=key, genotype="WT_10xVisium")
        raw_slides[key] = s
        print(f"Loaded {key}: {s.coords.shape[0]} tissue + {s.off_coords.shape[0]} glass spots, mean porosity={s.porosity.mean():.3f}", flush=True)

    # Strictly require nonzero counts on ALL 3 slides so zero-shot cross-slide transfer shares identical dimensions
    nonzero_sets = []
    for s in raw_slides.values():
        nz_g = {g for g, tot in zip(s.gene_names, s.counts.sum(axis=0)) if tot > 0}
        nonzero_sets.append(nz_g)
    shared_mouse_genes = sorted(set.intersection(*nonzero_sets))
    ref_df = build_allen_subclass_reference(sn_h5ad, shared_mouse_genes, out_dir / "allen_mop_18subclasses_ref.csv")
    smask = build_stratum_mask(list(ref_df.index))

    # 1. Held-out unseen gene & unseen glass benchmark + Zero-Shot Anterior -> Posterior/Coronal Transfer
    hold_dfs = []
    # Fit Anterior first to freeze physics + PCA for zero-shot transfer to Posterior & Coronal
    ant_raw = raw_slides["V1_Mouse_Brain_Sagittal_Anterior"]
    genes_all = list(ref_df.columns)
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(genes_all))
    n_hold = max(20, len(genes_all) // 5)
    train_genes = [genes_all[i] for i in np.sort(perm[n_hold:])]

    ant_tr, _, _, _, _ = align_slide_and_reference(ant_raw, ref_df[train_genes], smask)
    frozen_pca = fit_project_pca([ant_tr], None, k=min(16, ant_tr.plip_raw.shape[1]))

    df_ant, frozen_dec, _ = evaluate_heldout_genes_and_glass(
        ant_raw, ref_df, smask, args.train_iters, args.test_iters, seed=42
    )
    hold_dfs.append(df_ant)
    for key in ("V1_Mouse_Brain_Sagittal_Posterior", "V1_Adult_Mouse_Brain_Coronal"):
        df_k, _, _ = evaluate_heldout_genes_and_glass(
            raw_slides[key], ref_df, smask, args.train_iters, args.test_iters,
            frozen_transfer_dec=frozen_dec, frozen_pca=frozen_pca, seed=42,
        )
        hold_dfs.append(df_k)

    df_hold_all = pd.concat(hold_dfs, ignore_index=True)
    df_hold_all.to_csv(out_dir / "multislide_heldout_gene_and_zeroshot_benchmark.csv", index=False)
    print("\n=== 3-PLANE REAL VISIUM HELD-OUT GENE + BARE-GLASS + ZERO-SHOT TRANSFER BENCHMARK ===")
    print(df_hold_all.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # 2. Full-slide deconvolution across all 3 mouse brain planes + Subcellular Transcript Mobility Discovery + SPIS + Phantom L-R
    qc_rows, mob_cols, lr_dfs = [], {}, []
    for key in mouse_keys:
        s_raw = raw_slides[key]
        slide, ref_mat, cell_types, sm, shared = align_slide_and_reference(s_raw, ref_df, smask)
        fit_project_pca([slide], None, k=min(16, slide.plip_raw.shape[1]))
        build_spatial_graphs(slide)
        classical = MorphoBayesianDeconvolver(ref_mat, stratum_mask=sm)
        classical.fit_training_priors([slide])
        st = build_slide_tensors(slide, classical.train_anchor_w[0])
        t_s = time.time()
        dec = LearnedDeconvolver(classical.ref_g * classical.umi_scale, sm, "learned", args.train_iters, args.test_iters, seed=42).fit([st])
        res = dec.infer(st)
        dt_s = time.time() - t_s

        qc = compute_permeabilization_integrity_score(slide, res)
        qc["runtime_sec"] = dt_s
        qc_rows.append(qc)
        mob_cols[key] = pd.Series(res["gene_mobility"], index=shared)

        # Save Anterior CSV for backward compatibility & poster tables
        df_out = pd.DataFrame(res["p_mean"], index=slide.barcodes, columns=cell_types)
        df_out["total_cells_hat"] = res["w_mean"].sum(1)
        df_out["beta_hat"] = res["beta"]
        df_out["glass_loss_frac"] = res["glass_loss_frac"]
        df_out["porosity"] = slide.porosity
        df_out["mean_ci90_width"] = (res["p_hi"] - res["p_lo"]).mean(1)
        df_out["n_tilde"] = slide.n_tilde
        df_out.to_csv(out_dir / f"{key}_deconvolution.csv")

        # Whole-transcriptome somatic count attribution on ALL expressed genes + Ligand-Receptor phantom bleed test
        expr_keep = s_raw.counts.sum(axis=0) >= 20
        deb = reconstruct_somatic_counts(
            dec, st, s_raw.counts[:, expr_keep], s_raw.off_counts[:, expr_keep]
        )
        g_expr = [g for g, k in zip(s_raw.gene_names, expr_keep) if k]
        df_lr = analyze_spatial_ligand_receptor_crosstalk(
            slide.coords, g_expr, s_raw.counts[:, expr_keep], deb["counts_somatic"], slide.adj_bleed
        )
        df_lr.insert(0, "Slide", key)
        lr_dfs.append(df_lr)
        print(f"Full {key} done in {dt_s:.1f}s | SPIS={qc['SPIS_score']:.1f} ({qc['QC_grade']}) | Glass UMIs recovered={deb['counts_glass_recovered'].sum():,.0f}", flush=True)

    # Subcellular transcript mobility cross-slide reproducibility & nuclear-vs-cytosolic test
    df_mob = pd.DataFrame(mob_cols)
    # Also compute direct empirical glass-to-margin enrichment ratio across all shared whole-transcriptome genes on Anterior
    ant_s = raw_slides["V1_Mouse_Brain_Sagittal_Anterior"]
    well_expr = ant_s.counts.sum(axis=0) >= 150
    g_we = [g for g, k in zip(ant_s.gene_names, well_expr) if k]
    t_mean = ant_s.counts[:, well_expr].mean(axis=0)
    g_mean = ant_s.off_counts[:, well_expr].mean(axis=0)
    emp_glass_ratio = (g_mean + 0.01) / (t_mean + 0.5)
    comp = [
        "Cytosolic_Neuropil_Synaptic" if g in CYTOSOLIC_NEUROPIL_MARKERS else (
            "Nuclear_TF_lncRNA" if g in NUCLEAR_ENRICHED_MARKERS else "Other"
        )
        for g in g_we
    ]
    df_emp_mob = pd.DataFrame({
        "Gene": g_we,
        "Tissue_Mean_UMI": t_mean,
        "Glass_Mean_UMI": g_mean,
        "Glass_to_Tissue_Mobility_Ratio": emp_glass_ratio,
        "Compartment": comp,
    })
    for key, ser in mob_cols.items():
        df_emp_mob[f"Learned_dg_{key}"] = df_emp_mob["Gene"].map(ser)
    df_emp_mob.to_csv(out_dir / "subcellular_transcript_mobility_discovery.csv", index=False)

    cyto_r = df_emp_mob.loc[df_emp_mob["Compartment"] == "Cytosolic_Neuropil_Synaptic", "Glass_to_Tissue_Mobility_Ratio"].to_numpy()
    nucl_r = df_emp_mob.loc[df_emp_mob["Compartment"] == "Nuclear_TF_lncRNA", "Glass_to_Tissue_Mobility_Ratio"].to_numpy()
    u_stat, p_comp = stats.mannwhitneyu(cyto_r, nucl_r, alternative="greater")
    r_ant_post = stats.spearmanr(df_mob["V1_Mouse_Brain_Sagittal_Anterior"], df_mob["V1_Mouse_Brain_Sagittal_Posterior"])
    r_ant_cor = stats.spearmanr(df_mob["V1_Mouse_Brain_Sagittal_Anterior"], df_mob["V1_Adult_Mouse_Brain_Coronal"])
    print(
        f"\n=== SUBCELLULAR TRANSCRIPT MOBILITY DISCOVERY ===\n"
        f"Cytosolic/Synaptic/Myelin median glass-mobility ({np.median(cyto_r):.4f}, n={len(cyto_r)}) vs "
        f"Nuclear TF/lncRNA ({np.median(nucl_r):.4f}, n={len(nucl_r)}) = {np.median(cyto_r)/max(np.median(nucl_r), 1e-8):.2f}x "
        f"(Mann-Whitney p = {p_comp:.3e})\n"
        f"Cross-slide learned d_g reproducibility: Anterior vs Posterior rho={r_ant_post.statistic:.4f} (p={r_ant_post.pvalue:.2e}), "
        f"Anterior vs Coronal rho={r_ant_cor.statistic:.4f} (p={r_ant_cor.pvalue:.2e})",
        flush=True,
    )

    # 3. Human Glioblastoma Oncology Pathology + SPIS Validation
    gbm_outs = ensure_spaceranger_slide(data_dir, "Human_Glioblastoma_Visium")
    s_gbm_raw = load_visium_spaceranger(gbm_outs, slide_id="Human_Glioblastoma_Visium", genotype="Human_GBM")
    gbm_ref, gbm_smask = build_human_gbm_marker_reference(s_gbm_raw)
    s_gbm, gbm_rmat, gbm_cts, gbm_sm, _ = align_slide_and_reference(s_gbm_raw, gbm_ref, gbm_smask)
    fit_project_pca([s_gbm], None, k=min(16, s_gbm.plip_raw.shape[1]))
    build_spatial_graphs(s_gbm)
    c_gbm = MorphoBayesianDeconvolver(gbm_rmat, stratum_mask=gbm_sm)
    c_gbm.fit_training_priors([s_gbm])
    st_gbm = build_slide_tensors(s_gbm, c_gbm.train_anchor_w[0])
    t_g = time.time()
    dec_gbm = LearnedDeconvolver(c_gbm.ref_g * c_gbm.umi_scale, gbm_sm, "learned", args.train_iters, args.test_iters, seed=42).fit([st_gbm])
    res_gbm = dec_gbm.infer(st_gbm)
    dt_g = time.time() - t_g
    qc_gbm = compute_permeabilization_integrity_score(s_gbm, res_gbm)
    qc_gbm["runtime_sec"] = dt_g
    qc_rows.append(qc_gbm)
    pd.DataFrame(res_gbm["p_mean"], index=s_gbm.barcodes, columns=gbm_cts).assign(
        beta_hat=res_gbm["beta"], porosity=s_gbm.porosity, n_tilde=s_gbm.n_tilde
    ).to_csv(out_dir / "Human_Glioblastoma_Visium_deconvolution.csv")

    df_qc = pd.DataFrame(qc_rows)
    df_qc.to_csv(out_dir / "slide_permeabilization_integrity_qc.csv", index=False)
    df_lr_all = pd.concat(lr_dfs, ignore_index=True)
    df_lr_all.to_csv(out_dir / "mouse_brain_phantom_lr_crosstalk.csv", index=False)

    print("\n=== SLIDE PERMEABILIZATION INTEGRITY SCORE (SPIS) CLINICAL QC ===")
    print(df_qc.to_string(index=False, float_format=lambda v: f"{v:.3f}" if isinstance(v, float) else str(v)))
    print(f"\nCompleted full 4-slide multi-plane & human oncology suite in {time.time() - t0:.1f}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
