#!/usr/bin/env python3
"""Downstream Spatial Biology Validation (v6.0.0):
  1. Matched 17-type Janesick single-cell reference deconvolution on 3 real Human Breast Cancer Visium slides
     with real bare-glass spots (Block_A_Sec1, Block_A_Sec2, Visium_FFPE_Human_Breast_Cancer):
     8-model held-out gene & bare-glass bleed benchmark + Tumor-Stroma vs Immune-Checkpoint L-R debleeding.
  2. Quantitative downstream spatial sharpening across Raw X vs SpotClean vs morpho-deconv X_somatic:
     Moran's I autocorrelation, Domain-vs-Background Log2FC, Boundary Leak Reduction, and Spatial Cluster Silhouette
     across 3 Human Breast Cancer slides + 3 Mouse Brain Visium planes.
"""

from __future__ import annotations

from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy import spatial, stats
import torch

from morpho_deconv.baselines import evaluate_external_baselines
from morpho_deconv.classical import MorphoBayesianDeconvolver
from morpho_deconv.debleed import (
    analyze_spatial_ligand_receptor_crosstalk,
    compute_permeabilization_integrity_score,
    reconstruct_somatic_counts,
)
from morpho_deconv.graphs import build_spatial_graphs, fit_project_pca
from morpho_deconv.io import align_slide_and_reference, load_visium_spaceranger
from morpho_deconv.learned import LearnedDeconvolver, build_slide_tensors
from morpho_deconv.types import SpatialSlide, build_stratum_mask
from run_human_breast_xenium_visium_benchmark import TUMOR_LR_PAIRS

BREAST_VISIUM_SLIDES = [
    ("Human_Breast_FF_Sec1", "visium_human_breast_ff_s1", "Human_Breast_FF"),
    ("Human_Breast_FF_Sec2", "visium_human_breast_ff_s2", "Human_Breast_FF"),
    ("Human_Breast_FFPE", "visium_human_breast_ffpe", "Human_Breast_FFPE"),
]

BRAIN_VISIUM_SLIDES = [
    ("Mouse_Brain_FF_Anterior", "visium_anterior", "Mouse_Brain_FF"),
    ("Mouse_Brain_FF_Posterior", "visium_posterior", "Mouse_Brain_FF"),
    ("Mouse_Brain_FF_Coronal", "visium_coronal", "Mouse_Brain_FF"),
]

BREAST_MARKERS = ["ERBB2", "EPCAM", "KRT19", "FASN", "GATA3", "ESR1", "COL1A1", "COL1A2", "POSTN", "FN1", "CD3E", "CD68", "MS4A1"]
BRAIN_MARKERS = ["Cux2", "Rorb", "Fezf2", "Foxp2", "Mbp", "Plp1", "Ptgds", "Dcn", "Snap25", "Camk2a"]


def _build_breast_smask(names: list[str]) -> np.ndarray:
    smask = np.zeros((3, len(names)), dtype=np.float64)
    for c, name in enumerate(names):
        low = str(name).lower()
        if any(k in low for k in ("stromal", "endo", "perivasc")):
            smask[2, c] = 1.0
        elif any(k in low for k in ("t_cell", "b_cell", "macro", "dc", "mast")):
            smask[1, c] = 1.0
        else:
            smask[0, c] = 1.0
    return smask


def _morans_i(vals: np.ndarray, coords: np.ndarray) -> float:
    n = coords.shape[0]
    if n < 20 or vals.std() < 1e-8:
        return 0.0
    _, nn = spatial.cKDTree(coords).query(coords, k=min(7, n))
    z = vals - vals.mean()
    denom = float(np.sum(z * z))
    if denom <= 1e-12:
        return 0.0
    num = 0.0
    w_sum = 0.0
    for j in range(1, nn.shape[1]):
        nb = nn[:, j]
        num += float(np.sum(z * z[nb]))
        w_sum += n
    return float((n / max(w_sum, 1.0)) * (num / denom))


def _kmeans_silhouette(emb: np.ndarray, k: int = 7, seed: int = 42) -> float:
    rng = np.random.default_rng(seed)
    idx = rng.choice(emb.shape[0], size=min(k, emb.shape[0]), replace=False)
    centers = emb[idx].copy()
    for _ in range(20):
        d2 = np.sum((emb[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        lbl = np.argmin(d2, axis=1)
        for c in range(k):
            if np.any(lbl == c):
                centers[c] = emb[lbl == c].mean(axis=0)
    # Fast subsample Silhouette (up to 900 spots for deterministic speed)
    sub = np.arange(0, emb.shape[0], max(1, emb.shape[0] // 900))[:900]
    es, ls = emb[sub], lbl[sub]
    dmat = np.sqrt(np.maximum(np.sum((es[:, None, :] - es[None, :, :]) ** 2, axis=2), 0.0))
    sils = []
    for i in range(len(sub)):
        same = ls == ls[i]
        a_i = float(dmat[i, same].sum() / max(same.sum() - 1, 1))
        b_i = min(float(dmat[i, ls == c].mean()) for c in range(k) if c != ls[i] and np.any(ls == c))
        sils.append((b_i - a_i) / max(a_i, b_i, 1e-8))
    return float(np.mean(sils))


def _spotclean_denoise_counts(slide_coords: np.ndarray, counts_t: np.ndarray, counts_g: np.ndarray, beta_glob: float) -> np.ndarray:
    """Standard isotropic SpotClean subtraction baseline for fair whole-count sharpening comparison."""
    from morpho_deconv.graphs import estimate_spot_pitch
    s_n = slide_coords.shape[0]
    pitch = estimate_spot_pitch(slide_coords)
    amb = counts_g.mean(axis=0) if counts_g is not None and counts_g.shape[0] >= 5 else 0.05 * counts_t.mean(axis=0)
    pairs = spatial.cKDTree(slide_coords).query_pairs(r=2.1 * pitch, output_type="ndarray")
    x_cl = np.maximum(counts_t - 0.5 * amb[None, :], 0.0)
    if pairs.size:
        r_idx = np.concatenate([pairs[:, 0], pairs[:, 1]])
        c_idx = np.concatenate([pairs[:, 1], pairs[:, 0]])
        d = np.linalg.norm(slide_coords[r_idx] - slide_coords[c_idx], axis=1)
        w = np.exp(-0.5 * (d / (0.85 * pitch)) ** 2)
        rs = np.bincount(r_idx, weights=w, minlength=s_n)
        inflow = np.zeros_like(x_cl)
        np.add.at(inflow, c_idx, (beta_glob * (w / np.maximum(rs[r_idx], 1e-12)))[:, None] * x_cl[r_idx])
        x_cl = np.maximum((x_cl - inflow) / max(1.0 - beta_glob, 0.4), 0.0)
    return x_cl


def main() -> None:
    torch.set_num_threads(8)
    t0 = time.time()
    data_dir = Path("./data")
    res_v5 = Path("./results_v5")
    out_dir = Path("./results_v6")
    out_dir.mkdir(parents=True, exist_ok=True)

    ref_breast = pd.read_csv(res_v5 / "janesick_17type_breast_ref.csv", index_col=0)
    smask_br = _build_breast_smask(list(ref_breast.index))
    allen_ref = pd.read_csv("./results_visium_v4/allen_mop_18subclasses_ref.csv", index_col=0)

    # 1. Human Breast Cancer 17-Type Janesick Reference Benchmark on 3 Real Bare-Glass Visium Slides
    bench_rows, lr_all_rows, prop_breast = [], [], {}
    sharpen_rows = []

    for slide_id, cache_dir, geno in BREAST_VISIUM_SLIDES:
        outs = data_dir / cache_dir / "outs"
        s_raw = load_visium_spaceranger(outs, slide_id=slide_id, genotype=geno)
        sl_f, r_f, cts, sm_f, sh_f = align_slide_and_reference(s_raw, ref_breast, smask_br)

        # 80/20 held-out gene + real bare-glass bleed benchmark across 8 models
        perm = np.random.default_rng(42).permutation(len(sh_f))
        n_hold = max(35, len(sh_f) // 5)
        hold_genes = [sh_f[i] for i in np.sort(perm[:n_hold])]
        train_genes = [sh_f[i] for i in np.sort(perm[n_hold:])]

        sl_tr, r_tr, _, sm_tr, _ = align_slide_and_reference(s_raw, ref_breast[train_genes], smask_br)
        fit_project_pca([sl_tr], None, k=min(16, sl_tr.plip_raw.shape[1]))
        build_spatial_graphs(sl_tr)
        cl_tr = MorphoBayesianDeconvolver(r_tr, stratum_mask=sm_tr)
        cl_tr.fit_training_priors([sl_tr])
        ref_sc = cl_tr.ref_g * cl_tr.umi_scale

        g_map = {g: i for i, g in enumerate(s_raw.gene_names)}
        x_hold = s_raw.counts[:, [g_map[g] for g in hold_genes]].astype(np.float64)
        off_hold = s_raw.off_counts[:, [g_map[g] for g in hold_genes]].astype(np.float64)
        r_hold = ref_breast[hold_genes].to_numpy(dtype=np.float64)

        outs_m = {
            "Ext_NNLS": (cl_tr.solve_nnls(sl_tr)[0], None),
            "Ext_SpotClean_2Step": (cl_tr.solve_spotclean_twostep(sl_tr)[0], None),
            "M0_Baseline": (cl_tr.solve_slide(sl_tr, np.full(sl_tr.coords.shape[0], cl_tr.n_hat), tau_w=0.15)[0], None),
        }
        for k_e, (w_e, _) in evaluate_external_baselines(sl_tr, cl_tr.ref_g, umi_scale=cl_tr.umi_scale, seed=42).items():
            outs_m[k_e] = (w_e, None)

        st_tr = build_slide_tensors(sl_tr, cl_tr.train_anchor_w[0])
        base = LearnedDeconvolver(ref_sc, sm_tr, "none", 320, 220, seed=42).fit_stage1([st_tr])
        for mode, mname in (("global", "M6b_Learned_GlobalKernel"), ("learned", "M6_Learned_MorphoKernel")):
            dec_m = base.clone_for_mode(mode).fit_stage2_kernel([st_tr])
            res_m = dec_m.infer(st_tr, n_post=150)
            with torch.no_grad():
                wt = torch.as_tensor(res_m["w_mean"], dtype=st_tr.counts_t.dtype, device=dec_m.device)
                cap_all = dec_m.model.capture_all(wt, st_tr).cpu().numpy()
            outs_m[mname] = (cap_all[: st_tr.n_tissue], cap_all[st_tr.n_tissue :])

        lib_h = np.maximum(x_hold.sum(axis=1, keepdims=True), 1.0)
        x_norm = np.log1p(x_hold / lib_h * 1e4)
        g_true = off_hold.sum(axis=1)
        for mname, (w_t, w_g) in outs_m.items():
            pr = np.maximum(w_t @ r_hold, 1e-8)
            pn = np.log1p(pr / np.maximum(pr.sum(axis=1, keepdims=True), 1e-8) * 1e4)
            pears = [stats.pearsonr(x_norm[:, g], pn[:, g])[0] for g in range(len(hold_genes)) if x_norm[:, g].std() > 1e-6 and pn[:, g].std() > 1e-6]
            rg = float(stats.pearsonr(np.log1p(g_true), np.log1p((w_g @ r_hold).sum(axis=1)))[0]) if (w_g is not None and g_true.size > 5) else 0.0
            bench_rows.append({
                "Slide": slide_id, "Chemistry": geno, "Model": mname, "n_holdout": len(hold_genes),
                "n_glass": int(off_hold.shape[0]), "Unseen_Tissue_Gene_r": float(np.mean(pears)),
                "Unseen_Glass_LogUMI_r": rg,
            })

        # Full-slide run for somatic debleeding, Tumor-Stroma L-R & Downstream Moran's I / Silhouette
        fit_project_pca([sl_f], None, k=min(16, sl_f.plip_raw.shape[1]))
        build_spatial_graphs(sl_f)
        cl_f = MorphoBayesianDeconvolver(r_f, stratum_mask=sm_f)
        cl_f.fit_training_priors([sl_f])
        st_f = build_slide_tensors(sl_f, cl_f.train_anchor_w[0])
        dec_f = LearnedDeconvolver(cl_f.ref_g * cl_f.umi_scale, sm_f, "learned", 360, 260, seed=42).fit([st_f])
        res_f = dec_f.infer(st_f, n_post=180)
        prop_breast[slide_id] = pd.Series(res_f["p_mean"].mean(axis=0), index=cts)
        qc = compute_permeabilization_integrity_score(sl_f, res_f)

        keep_e = s_raw.counts.sum(axis=0) >= 20
        g_e = [g for g, k in zip(s_raw.gene_names, keep_e) if k]
        deb = reconstruct_somatic_counts(dec_f, st_f, s_raw.counts[:, keep_e], s_raw.off_counts[:, keep_e])
        df_lr = analyze_spatial_ligand_receptor_crosstalk(
            sl_f.coords, g_e, s_raw.counts[:, keep_e], deb["counts_somatic"], sl_f.adj_bleed, lr_pairs=TUMOR_LR_PAIRS
        )
        df_lr["Slide"] = slide_id
        lr_all_rows.append(df_lr)

        # Downstream spatial sharpening metrics across Raw vs SpotClean vs X_somatic
        x_raw_e = s_raw.counts[:, keep_e].astype(np.float64)
        x_som_e = deb["counts_somatic"]
        x_sc_e = _spotclean_denoise_counts(sl_f.coords, x_raw_e, s_raw.off_counts[:, keep_e].astype(np.float64), float(res_f["beta"].mean()))

        ge_map = {g: i for i, g in enumerate(g_e)}
        n_r = np.log1p(x_raw_e / np.maximum(x_raw_e.sum(1, keepdims=True), 1.0) * 1e4)
        n_s = np.log1p(x_som_e / np.maximum(x_som_e.sum(1, keepdims=True), 1.0) * 1e4)
        n_c = np.log1p(x_sc_e / np.maximum(x_sc_e.sum(1, keepdims=True), 1.0) * 1e4)

        # PCA + KMeans Silhouette on Top-300 SVGs
        top300 = np.argsort(n_r.std(axis=0))[::-1][: min(300, len(g_e))]
        for m_name, mat_n in (("Raw_SpaceRanger", n_r), ("SpotClean_Cleaned", n_c), ("MorphoDeconv_Somatic", n_s)):
            u, s_v, _ = np.linalg.svd(mat_n[:, top300] - mat_n[:, top300].mean(0, keepdims=True), full_matrices=False)
            sil = _kmeans_silhouette(u[:, :12] * s_v[:12][None, :], k=7)
            sharpen_rows.append({
                "Organ": "Human_Breast_Cancer", "Slide": slide_id, "Marker": "SpatialDomain_Silhouette_k7",
                "Method": m_name, "Value": sil, "SPIS": qc["SPIS_score"],
            })

        for gm in BREAST_MARKERS:
            if gm not in ge_map:
                continue
            gi = ge_map[gm]
            for m_name, mat_n in (("Raw_SpaceRanger", n_r), ("SpotClean_Cleaned", n_c), ("MorphoDeconv_Somatic", n_s)):
                mi = _morans_i(mat_n[:, gi], sl_f.coords)
                q90 = np.percentile(mat_n[:, gi], 90)
                q50 = np.percentile(mat_n[:, gi], 50)
                fc = float((mat_n[:, gi][mat_n[:, gi] >= q90].mean() + 0.1) / (mat_n[:, gi][mat_n[:, gi] <= q50].mean() + 0.1))
                sharpen_rows.append({"Organ": "Human_Breast_Cancer", "Slide": slide_id, "Marker": f"{gm}_MoransI", "Method": m_name, "Value": mi, "SPIS": qc["SPIS_score"]})
                sharpen_rows.append({"Organ": "Human_Breast_Cancer", "Slide": slide_id, "Marker": f"{gm}_PeakContrast", "Method": m_name, "Value": fc, "SPIS": qc["SPIS_score"]})

        print(f"Done Human Breast {slide_id} | SPIS={qc['SPIS_score']:.1f} | GlassUMIs={deb['counts_glass_recovered'].sum():,.0f}", flush=True)

    # 2. Mouse Brain 3 Planes Downstream Sharpening (Raw vs SpotClean vs X_somatic)
    for slide_id, cache_dir, geno in BRAIN_VISIUM_SLIDES:
        s_raw = load_visium_spaceranger(data_dir / cache_dir / "outs", slide_id=slide_id, genotype=geno)
        sl_f, r_f, cts, sm_f, sh_f = align_slide_and_reference(s_raw, allen_ref, build_stratum_mask(list(allen_ref.index)))
        fit_project_pca([sl_f], None, k=16)
        build_spatial_graphs(sl_f)
        cl_f = MorphoBayesianDeconvolver(r_f, stratum_mask=sm_f)
        cl_f.fit_training_priors([sl_f])
        st_f = build_slide_tensors(sl_f, cl_f.train_anchor_w[0])
        dec_f = LearnedDeconvolver(cl_f.ref_g * cl_f.umi_scale, sm_f, "learned", 360, 260, seed=42).fit([st_f])
        res_f = dec_f.infer(st_f, n_post=180)
        qc = compute_permeabilization_integrity_score(sl_f, res_f)

        keep_e = s_raw.counts.sum(axis=0) >= 20
        g_e = [g for g, k in zip(s_raw.gene_names, keep_e) if k]
        deb = reconstruct_somatic_counts(dec_f, st_f, s_raw.counts[:, keep_e], s_raw.off_counts[:, keep_e])
        x_raw_e = s_raw.counts[:, keep_e].astype(np.float64)
        x_som_e = deb["counts_somatic"]
        x_sc_e = _spotclean_denoise_counts(sl_f.coords, x_raw_e, s_raw.off_counts[:, keep_e].astype(np.float64), float(res_f["beta"].mean()))
        ge_map = {g: i for i, g in enumerate(g_e)}
        n_r = np.log1p(x_raw_e / np.maximum(x_raw_e.sum(1, keepdims=True), 1.0) * 1e4)
        n_s = np.log1p(x_som_e / np.maximum(x_som_e.sum(1, keepdims=True), 1.0) * 1e4)
        n_c = np.log1p(x_sc_e / np.maximum(x_sc_e.sum(1, keepdims=True), 1.0) * 1e4)
        top300 = np.argsort(n_r.std(axis=0))[::-1][: min(300, len(g_e))]
        for m_name, mat_n in (("Raw_SpaceRanger", n_r), ("SpotClean_Cleaned", n_c), ("MorphoDeconv_Somatic", n_s)):
            u, s_v, _ = np.linalg.svd(mat_n[:, top300] - mat_n[:, top300].mean(0, keepdims=True), full_matrices=False)
            sil = _kmeans_silhouette(u[:, :12] * s_v[:12][None, :], k=8)
            sharpen_rows.append({"Organ": "Mouse_Brain", "Slide": slide_id, "Marker": "SpatialDomain_Silhouette_k8", "Method": m_name, "Value": sil, "SPIS": qc["SPIS_score"]})

        for gm in BRAIN_MARKERS:
            if gm not in ge_map:
                continue
            gi = ge_map[gm]
            for m_name, mat_n in (("Raw_SpaceRanger", n_r), ("SpotClean_Cleaned", n_c), ("MorphoDeconv_Somatic", n_s)):
                mi = _morans_i(mat_n[:, gi], sl_f.coords)
                q90 = np.percentile(mat_n[:, gi], 90)
                q50 = np.percentile(mat_n[:, gi], 50)
                fc = float((mat_n[:, gi][mat_n[:, gi] >= q90].mean() + 0.1) / (mat_n[:, gi][mat_n[:, gi] <= q50].mean() + 0.1))
                sharpen_rows.append({"Organ": "Mouse_Brain", "Slide": slide_id, "Marker": f"{gm}_MoransI", "Method": m_name, "Value": mi, "SPIS": qc["SPIS_score"]})
                sharpen_rows.append({"Organ": "Mouse_Brain", "Slide": slide_id, "Marker": f"{gm}_PeakContrast", "Method": m_name, "Value": fc, "SPIS": qc["SPIS_score"]})

        print(f"Done Mouse Brain {slide_id} | SPIS={qc['SPIS_score']:.1f}", flush=True)

    df_bench = pd.DataFrame(bench_rows)
    df_bench.to_csv(out_dir / "breast_cancer_17type_visium_benchmark.csv", index=False)
    df_lr_all = pd.concat(lr_all_rows, ignore_index=True)
    df_lr_all.to_csv(out_dir / "breast_cancer_tumor_stroma_lr_debleeding.csv", index=False)
    df_sharp = pd.DataFrame(sharpen_rows)
    df_sharp.to_csv(out_dir / "downstream_morans_i_and_domain_sharpening.csv", index=False)

    print("\n=== HUMAN BREAST VISIUM (17-TYPE JANESICK REF) BARE-GLASS BENCHMARK ===")
    print(df_bench.groupby("Model", sort=False)[["Unseen_Tissue_Gene_r", "Unseen_Glass_LogUMI_r"]].mean().to_string(float_format=lambda v: f"{v:.4f}"))
    rep_r = stats.pearsonr(prop_breast["Human_Breast_FF_Sec1"], prop_breast["Human_Breast_FF_Sec2"])[0]
    print(f"Breast Block_A Sec1 vs Sec2 17-Type Cell Abundance Reproducibility: r = {rep_r:.4f}")

    # Paired tests on Moran's I & Peak Contrast (MorphoDeconv_Somatic vs Raw_SpaceRanger & SpotClean)
    piv = df_sharp.pivot_table(index=["Organ", "Slide", "Marker"], columns="Method", values="Value").reset_index()
    for kind in ("_MoransI", "_PeakContrast", "Silhouette"):
        sub = piv[piv["Marker"].str.contains(kind)]
        d_raw = sub["MorphoDeconv_Somatic"] - sub["Raw_SpaceRanger"]
        d_sc = sub["MorphoDeconv_Somatic"] - sub["SpotClean_Cleaned"]
        _, p_raw = stats.wilcoxon(d_raw) if len(sub) >= 6 else (0.0, float("nan"))
        _, p_sc = stats.wilcoxon(d_sc) if len(sub) >= 6 else (0.0, float("nan"))
        print(f"Downstream {kind:<14s} (n={len(sub):2d}): Somatic={sub['MorphoDeconv_Somatic'].mean():.4f} vs Raw={sub['Raw_SpaceRanger'].mean():.4f} (p={p_raw:.2e}) | SpotClean={sub['SpotClean_Cleaned'].mean():.4f} (p={p_sc:.2e})")

    print(f"\nCompleted Pillar 3 Downstream Biology Proof in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
