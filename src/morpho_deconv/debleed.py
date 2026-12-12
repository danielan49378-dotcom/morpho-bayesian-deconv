"""Bayes-optimal somatic count attribution, Permeabilization Integrity QC (SPIS), and phantom L-R discovery."""

from __future__ import annotations

import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse, spatial, stats
import torch

from morpho_deconv.learned import LearnedDeconvolver, SlideTensors
from morpho_deconv.types import SpatialSlide

# Curated mouse/human brain Ligand-Receptor pairs spanning boundary interfaces and AD neuro-immune niches
BRAIN_LR_PAIRS: list[tuple[str, str, str]] = [
    # Meningeal / Vascular <-> Superficial Cortex interfaces (prone to lateral bleed false co-localization)
    ("Col1a1", "Itgb1", "Boundary_Meningeal_Cortex"),
    ("Col1a2", "Cd44", "Boundary_Meningeal_Cortex"),
    ("Col1a2", "Itgb1", "Boundary_Meningeal_Cortex"),
    ("Igf2", "Igf1r", "Boundary_Meningeal_Cortex"),
    ("Igf2", "Igf2r", "Boundary_Meningeal_Cortex"),
    ("Fn1", "Itgb1", "Boundary_Meningeal_Cortex"),
    ("Fn1", "Itgav", "Boundary_Meningeal_Cortex"),
    ("Ptgds", "Ptgdr", "Boundary_Meningeal_Cortex"),
    ("Ptgds", "Sdc4", "Boundary_Meningeal_Cortex"),
    ("Dcn", "Egfr", "Boundary_Meningeal_Cortex"),
    ("Lum", "Itgb2", "Boundary_Meningeal_Cortex"),
    ("Mgp", "Bmpr2", "Boundary_Meningeal_Cortex"),
    ("Cxcl12", "Ackr3", "Boundary_Meningeal_Cortex"),
    ("Bmp4", "Bmpr1a", "Boundary_Meningeal_Cortex"),
    # White Matter Myelin / Tract <-> Gray Matter Neuron interfaces
    ("Mag", "Rtn4r", "Boundary_WhiteMatter_Neuron"),
    ("Omg", "Rtn4r", "Boundary_WhiteMatter_Neuron"),
    ("Rtn4", "Rtn4r", "Boundary_WhiteMatter_Neuron"),
    ("Sema4d", "Plxnb1", "Boundary_WhiteMatter_Neuron"),
    ("Cntn1", "Notch1", "Boundary_WhiteMatter_Neuron"),
    ("Cntn2", "Cntnap2", "Boundary_WhiteMatter_Neuron"),
    ("Tnr", "Cntn1", "Boundary_WhiteMatter_Neuron"),
    ("Pros1", "Tyro3", "Boundary_WhiteMatter_Neuron"),
    ("Gas6", "Tyro3", "Boundary_WhiteMatter_Neuron"),
    ("Fgf1", "Fgfr1", "Boundary_WhiteMatter_Neuron"),
    ("Fgf1", "Fgfr2", "Boundary_WhiteMatter_Neuron"),
    ("Ptn", "Ptprz1", "Boundary_WhiteMatter_Neuron"),
    ("Mdk", "Ptprz1", "Boundary_WhiteMatter_Neuron"),
    # Choroid / Regional Neuropeptide interfaces
    ("Ttr", "Lrp2", "Boundary_Choroid_Parenchyma"),
    ("Cck", "Cckbr", "Regional_Neuropeptide"),
    ("Penk", "Oprd1", "Regional_Neuropeptide"),
    ("Penk", "Oprm1", "Regional_Neuropeptide"),
    ("Npy", "Npy1r", "Regional_Neuropeptide"),
    ("Sst", "Sstr2", "Regional_Neuropeptide"),
    # Alzheimer's / Neuro-Immune DAM & Reactive Glia Microenvironment (true local niche co-expression)
    ("Apoe", "Trem2", "AD_Plaque_NeuroImmune"),
    ("Apoe", "Lrp1", "AD_Plaque_NeuroImmune"),
    ("Apoe", "Vldlr", "AD_Plaque_NeuroImmune"),
    ("Apoe", "Ldlr", "AD_Plaque_NeuroImmune"),
    ("C1qa", "Lrp1", "AD_Plaque_NeuroImmune"),
    ("C1qb", "Lrp1", "AD_Plaque_NeuroImmune"),
    ("C1qc", "Csf1r", "AD_Plaque_NeuroImmune"),
    ("Spp1", "Cd44", "AD_Plaque_NeuroImmune"),
    ("Spp1", "Itgav", "AD_Plaque_NeuroImmune"),
    ("Csf1", "Csf1r", "AD_Plaque_NeuroImmune"),
    ("Il34", "Csf1r", "AD_Plaque_NeuroImmune"),
    ("Ccl3", "Ccr5", "AD_Plaque_NeuroImmune"),
    ("Ccl4", "Ccr5", "AD_Plaque_NeuroImmune"),
    ("Ccl6", "Ccr1", "AD_Plaque_NeuroImmune"),
    ("Tgfb1", "Tgfbr1", "AD_Plaque_NeuroImmune"),
    ("Tgfb1", "Tgfbr2", "AD_Plaque_NeuroImmune"),
    ("Grn", "Sort1", "AD_Plaque_NeuroImmune"),
    ("Lgals3", "Mertk", "AD_Plaque_NeuroImmune"),
    ("C3", "Itgam", "AD_Plaque_NeuroImmune"),
    ("Cx3cl1", "Cx3cr1", "AD_Plaque_NeuroImmune"),
]


def extract_transport_matrix(dec: LearnedDeconvolver, st: SlideTensors) -> sparse.csr_matrix:
    """Extracts the exact column-stochastic open-boundary transport matrix M_all of shape (n_all, n_tissue).

    Column s sums strictly to 1.0 across (tissue U bare-glass) spots:
        M_all[s, s] = 1 - beta_s * has_any_nb_s
        M_all[dst, src] += beta_src * K_all(src -> dst)
    """
    assert dec.model is not None
    st.to(dec.device)
    dec._standardize(st)
    dec.model.eval()
    with torch.no_grad():
        beta = (dec.model.spot_beta(st) * st.has_any_nb).cpu().numpy().astype(np.float64)
        k_all = dec.model.unified_edge_kernel(st).cpu().numpy().astype(np.float64)
        src = st.all_src.cpu().numpy().astype(np.int64)
        dst = st.all_dst.cpu().numpy().astype(np.int64)

    s_n, a_n = st.n_tissue, st.n_all
    diag_idx = np.arange(s_n, dtype=np.int64)
    rows = np.concatenate([diag_idx, dst])
    cols = np.concatenate([diag_idx, src])
    vals = np.concatenate([1.0 - beta, beta[src] * k_all])
    return sparse.csr_matrix((vals, (rows, cols)), shape=(a_n, s_n), dtype=np.float64)


def reconstruct_somatic_counts(
    dec: LearnedDeconvolver,
    st: SlideTensors,
    counts_tissue: np.ndarray,
    counts_glass: np.ndarray | None = None,
    n_rl_iters: int = 5,
    subtract_ambient: bool = True,
) -> dict[str, np.ndarray]:
    """Bayes-optimal / Richardson-Lucy somatic UMI attribution across ANY gene set (up to whole-transcriptome).

    Guarantees:
      1. Exact non-negativity: X_somatic >= 0 everywhere (zero clipping artifacts).
      2. Zero hallucination: X_somatic[s, g] == 0 whenever local neighborhood observed counts are 0.
      3. Open-boundary mass conservation: every non-ambient UMI on tissue AND bare glass is attributed back
         to its originating tissue soma: X_somatic.sum(0) == (X_all - X_ambient_attributed).sum(0).
    """
    x_t = np.asarray(counts_tissue, dtype=np.float64)
    s_n, g_n = x_t.shape
    has_glass = counts_glass is not None and counts_glass.shape[0] > 0 and (s_n + counts_glass.shape[0] == st.n_all)
    if has_glass:
        x_g = np.asarray(counts_glass, dtype=np.float64)
        x_all = np.vstack([x_t, x_g])
    else:
        x_g = np.zeros((0, g_n), dtype=np.float64)
        x_all = x_t

    m_all = extract_transport_matrix(dec, st)
    if not has_glass and m_all.shape[0] > s_n:
        m_use = m_all[:s_n, :].tocsr()
        col_scale = np.maximum(np.asarray(m_use.sum(axis=0)).ravel(), 1e-12)
    else:
        m_use = m_all
        col_scale = np.ones(s_n, dtype=np.float64)

    # Estimate uniform ambient background b_g conservatively from far/quiet bare-glass spots if available
    if subtract_ambient and has_glass and x_g.shape[0] >= 8:
        g_tot = x_g.sum(axis=1)
        q25 = np.percentile(g_tot, 25.0)
        far_mask = g_tot <= max(q25, 1.0)
        b_g = 0.50 * (x_g[far_mask].mean(axis=0) if np.any(far_mask) else x_g.mean(axis=0))
    else:
        b_g = np.zeros(g_n, dtype=np.float64)

    # Positive initialization from observed tissue counts
    x_self = np.maximum(x_t, 1e-12)
    zero_tissue = x_t == 0.0

    for _ in range(max(1, n_rl_iters)):
        mu_pred = (m_use @ x_self) + b_g[None, :]
        ratio = x_all / np.maximum(mu_pred, 1e-12)
        backproj = (m_use.T @ ratio) / col_scale[:, None]
        x_self = x_self * backproj

    # Final exact single-pass Rao-Blackwell multinomial attribution of observed integer/float UMIs
    mu_final = (m_use @ x_self) + b_g[None, :]
    inv_mu = np.where(x_all > 0.0, x_all / np.maximum(mu_final, 1e-12), 0.0)
    x_somatic = x_self * (m_use.T @ inv_mu)
    # Clean numerical 1e-12 floor where neighborhood observed counts were identically zero
    nb_obs = m_use.T @ x_all
    x_somatic = np.where(nb_obs <= 0.0, 0.0, x_somatic)
    ambient_removed = np.where(x_all > 0.0, x_all * (b_g[None, :] / np.maximum(mu_final, 1e-12)), 0.0)

    # Track how many UMIs per spot were specifically recovered back from bare-glass barcodes
    if has_glass:
        m_glass = m_use[s_n:, :]
        glass_recovered = x_self * (m_glass.T @ inv_mu[s_n:, :])
        glass_recovered = np.where((m_glass.T @ x_g) <= 0.0, 0.0, glass_recovered)
    else:
        glass_recovered = np.zeros_like(x_somatic)

    return {
        "counts_somatic": x_somatic,
        "counts_glass_recovered": glass_recovered,
        "ambient_umis_removed": ambient_removed,
        "ambient_profile": b_g,
        "zero_mask_preserved": float(np.mean(x_somatic[zero_tissue] < 1e-6)) if np.any(zero_tissue) else 1.0,
    }


def compute_permeabilization_integrity_score(
    slide: SpatialSlide, res: dict
) -> dict[str, float | str]:
    """Computes the clinical Slide Permeabilization Integrity Score (SPIS in [0, 100]) from H&E + bleed physics."""
    beta = np.asarray(res["beta"], dtype=np.float64)
    lam = float(res["hyper"].get("lambda_um", 70.0))
    glass_loss = np.asarray(res.get("glass_loss_frac", np.zeros_like(beta)), dtype=np.float64)

    t_umi_med = max(float(np.median(slide.counts.sum(axis=1))), 1.0)
    if slide.off_counts is not None and slide.off_counts.shape[0] > 0:
        g_umi_p75 = float(np.percentile(slide.off_counts.sum(axis=1), 75.0))
        glass_ratio = float(np.clip(g_umi_p75 / t_umi_med, 0.0, 1.0))
    else:
        glass_ratio = float(beta.mean() * 0.5)

    b_med = float(np.median(beta))
    b_p95 = float(np.percentile(beta, 95.0))
    high_risk = float(np.mean(beta > 0.20))
    lam_excess = max(0.0, (lam - 45.0) / 110.0)

    penalty = 100.0 * (0.42 * (b_med / 0.30) + 0.23 * (b_p95 / 0.40) + 0.20 * glass_ratio + 0.15 * lam_excess)
    spis = float(np.clip(100.0 - penalty, 0.0, 100.0))
    if spis >= 82.0:
        grade = "A (Intact Permeabilization)"
    elif spis >= 66.0:
        grade = "B (Mild Lateral Diffusion)"
    elif spis >= 48.0:
        grade = "C (Moderate Lateral Bleed - Debleeding Recommended)"
    else:
        grade = "D (Severe Over-Permeabilization - Mandatory Debleeding)"

    return {
        "slide_id": slide.slide_id,
        "SPIS_score": spis,
        "QC_grade": grade,
        "lambda_um": lam,
        "beta_median": b_med,
        "beta_p95": b_p95,
        "glass_p75_to_tissue_umi_ratio": glass_ratio,
        "margin_glass_loss_mean": float(glass_loss[glass_loss > 0].mean()) if np.any(glass_loss > 0) else 0.0,
        "high_bleed_spot_frac": high_risk,
    }


def analyze_spatial_ligand_receptor_crosstalk(
    coords: np.ndarray,
    gene_names: list[str],
    counts_raw: np.ndarray,
    counts_debled: np.ndarray,
    adj_bleed: sparse.spmatrix | np.ndarray,
    lr_pairs: list[tuple[str, str, str]] | None = None,
    plaque_genes: tuple[str, ...] = ("Trem2", "Tyrobp", "Cst7", "C1qa", "C1qb", "Apoe", "Cd68", "Lyz2"),
) -> pd.DataFrame:
    """Quantifies spatial Ligand-Receptor (L-R) co-signaling BEFORE vs AFTER physical mRNA debleeding.

    Measures:
      - Boundary co-localization score on morphologically discordant spots (where phantom bleed inflates L*R).
      - Plaque-niche enrichment fold-change (top 10% PIG/DAM spots vs background parenchyma).
    """
    pairs = lr_pairs or BRAIN_LR_PAIRS
    g_map = {g.lower(): i for i, g in enumerate(gene_names)}

    lib_raw = np.maximum(counts_raw.sum(axis=1, keepdims=True), 1.0)
    lib_deb = np.maximum(counts_debled.sum(axis=1, keepdims=True), 1.0)
    norm_raw = np.log1p(counts_raw / lib_raw * 1e4)
    norm_deb = np.log1p(counts_debled / lib_deb * 1e4)

    # Identify discordant anatomical boundary spots (top 25% of morphology-discordant bleed exposure)
    b_exposure = np.asarray(adj_bleed.sum(axis=1)).ravel()
    bound_thresh = np.percentile(b_exposure, 75.0)
    bound_mask = b_exposure >= max(bound_thresh, 1e-4)
    if not np.any(bound_mask):
        bound_mask = np.ones(coords.shape[0], dtype=bool)

    # Identify disease/plaque-associated microglial niche spots (top 10% PIG/DAM signature)
    p_idx = [g_map[g.lower()] for g in plaque_genes if g.lower() in g_map]
    if p_idx:
        niche_score = norm_deb[:, p_idx].mean(axis=1)
        niche_mask = niche_score >= np.percentile(niche_score, 90.0)
        bg_mask = niche_score <= np.percentile(niche_score, 50.0)
    else:
        niche_mask = np.zeros(coords.shape[0], dtype=bool)
        bg_mask = np.ones(coords.shape[0], dtype=bool)

    pitch_d, nn_idx = spatial.cKDTree(coords).query(coords, k=min(7, coords.shape[0]))
    pitch = max(float(np.median(pitch_d[:, 1])), 1.0) if coords.shape[0] > 1 else 100.0
    t_pairs = spatial.cKDTree(coords).query_pairs(r=1.5 * pitch, output_type="ndarray")
    if t_pairs.size:
        r_e = np.concatenate([t_pairs[:, 0], t_pairs[:, 1]])
        c_e = np.concatenate([t_pairs[:, 1], t_pairs[:, 0]])
        deg = np.maximum(np.bincount(r_e, minlength=coords.shape[0]), 1)
        w_adj = sparse.csr_matrix((1.0 / deg[r_e], (r_e, c_e)), shape=(coords.shape[0], coords.shape[0]))
    else:
        w_adj = sparse.csr_matrix((coords.shape[0], coords.shape[0]))

    rows = []
    for lig, rec, category in pairs:
        li, ri = g_map.get(lig.lower()), g_map.get(rec.lower())
        if li is None or ri is None:
            continue
        l_raw, r_raw = norm_raw[:, li], norm_raw[:, ri]
        l_deb, r_deb = norm_deb[:, li], norm_deb[:, ri]
        if l_raw.max() <= 0 or r_raw.max() <= 0:
            continue

        # Within-spot + immediate-neighbor bivariate spatial L-R signaling potential
        co_raw = np.sqrt(l_raw * r_raw) + 0.5 * (np.sqrt(l_raw * (w_adj @ r_raw)) + np.sqrt((w_adj @ l_raw) * r_raw))
        co_deb = np.sqrt(l_deb * r_deb) + 0.5 * (np.sqrt(l_deb * (w_adj @ r_deb)) + np.sqrt((w_adj @ l_deb) * r_deb))

        # Local within-spot colocalization on discordant anatomical borders (direct measure of bleed overlap)
        spot_bound_raw = float(np.sqrt(l_raw[bound_mask] * r_raw[bound_mask]).mean())
        spot_bound_deb = float(np.sqrt(l_deb[bound_mask] * r_deb[bound_mask]).mean())
        if spot_bound_raw <= 1e-6:
            continue

        pct_attenuation = 100.0 * (spot_bound_raw - spot_bound_deb) / max(spot_bound_raw, 1e-8)
        false_pos_raw = (l_raw[bound_mask] > 0.1) & (r_raw[bound_mask] > 0.1)
        false_pos_deb = (l_deb[bound_mask] > 0.1) & (r_deb[bound_mask] > 0.1)
        n_fp_raw = int(false_pos_raw.sum())
        n_fp_eliminated = max(0, n_fp_raw - int(false_pos_deb.sum()))

        if np.any(niche_mask) and np.any(bg_mask):
            enr_raw = float((co_raw[niche_mask].mean() + 1e-4) / (co_raw[bg_mask].mean() + 1e-4))
            enr_deb = float((co_deb[niche_mask].mean() + 1e-4) / (co_deb[bg_mask].mean() + 1e-4))
        else:
            enr_raw = enr_deb = float("nan")

        _, p_val = stats.wilcoxon(np.sqrt(l_raw[bound_mask] * r_raw[bound_mask]) - np.sqrt(l_deb[bound_mask] * r_deb[bound_mask])) if np.any(
            np.abs(np.sqrt(l_raw[bound_mask] * r_raw[bound_mask]) - np.sqrt(l_deb[bound_mask] * r_deb[bound_mask])) > 1e-9
        ) else (0.0, 1.0)

        rows.append({
            "Ligand": gene_names[li],
            "Receptor": gene_names[ri],
            "Category": category,
            "Boundary_Score_Raw": spot_bound_raw,
            "Boundary_Score_Debled": spot_bound_deb,
            "Boundary_Phantom_Reduction_Pct": pct_attenuation,
            "Boundary_CoPositive_Spots_Raw": n_fp_raw,
            "Phantom_Spots_Eliminated": n_fp_eliminated,
            "Plaque_Niche_FoldEnrich_Raw": enr_raw,
            "Plaque_Niche_FoldEnrich_Debled": enr_deb,
            "Wilcoxon_p": float(p_val),
        })

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("Boundary_Phantom_Reduction_Pct", ascending=False).reset_index(drop=True)
    return df


def build_deconvolved_anndata(
    slide: SpatialSlide,
    res: dict,
    cell_types: list[str],
    counts_somatic: np.ndarray | None = None,
) -> ad.AnnData:
    """Packages de-bled counts, cell-type posteriors, lfsr, H&E stain-physics, and SPIS QC into Scanpy AnnData."""
    qc = compute_permeabilization_integrity_score(slide, res)
    obs = pd.DataFrame(
        {
            "slide_id": slide.slide_id,
            "genotype": slide.genotype,
            "n_tilde": slide.n_tilde,
            "bleed_beta": res["beta"],
            "glass_loss_frac": res.get("glass_loss_frac", np.zeros_like(res["beta"])),
            "total_cells_hat": res["w_mean"].sum(axis=1),
            "mean_ci90_width": (res["p_hi"] - res["p_lo"]).mean(axis=1),
            "porosity": slide.porosity if slide.porosity is not None else np.full(slide.coords.shape[0], 0.5),
            "hem_od": slide.hem_od if slide.hem_od is not None else np.full(slide.coords.shape[0], 0.2),
            "eosin_od": slide.eosin_od if slide.eosin_od is not None else np.full(slide.coords.shape[0], 0.2),
        },
        index=slide.barcodes if slide.barcodes is not None else [f"spot_{i}" for i in range(slide.coords.shape[0])],
    )
    var = pd.DataFrame(index=slide.gene_names if slide.gene_names is not None else [f"G_{g}" for g in range(slide.counts.shape[1])])
    if "gene_mobility" in res and len(res["gene_mobility"]) == len(var):
        var["transcript_mobility_dg"] = res["gene_mobility"]

    x_main = counts_somatic.astype(np.float32) if counts_somatic is not None else slide.counts.astype(np.float32)
    adata = ad.AnnData(X=x_main, obs=obs, var=var)
    adata.layers["counts_raw"] = slide.counts.astype(np.float32)
    if counts_somatic is not None:
        adata.layers["counts_debled"] = counts_somatic.astype(np.float32)

    adata.obsm["spatial"] = slide.coords.copy()
    adata.obsm["cell_type_proportions"] = res["p_mean"].copy()
    adata.obsm["cell_type_abundances"] = res["w_mean"].copy()
    adata.obsm["cell_type_ci90_low"] = res["p_lo"].copy()
    adata.obsm["cell_type_ci90_high"] = res["p_hi"].copy()
    if "p_sd" in res:
        adata.obsm["cell_type_sd"] = res["p_sd"].copy()
    if "lfsr" in res:
        adata.obsm["cell_type_lfsr"] = res["lfsr"].copy()

    adata.uns["cell_types"] = list(cell_types)
    adata.uns["permeabilization_qc"] = qc
    adata.uns["morpho_deconv_hyper"] = dict(res.get("hyper", {}))
    return adata


def generate_clinical_qc_report(
    slide: SpatialSlide,
    res: dict,
    debled: dict,
    lr_df: pd.DataFrame | None = None,
    out_dir: str | Path | None = None,
) -> dict:
    """Generates a deployable clinical Spatial Pathology Permeabilization QC Report (JSON + Markdown sheet)."""
    qc = compute_permeabilization_integrity_score(slide, res)
    porosity = slide.porosity if slide.porosity is not None else np.full(slide.coords.shape[0], 0.5)
    n_tissue = int(slide.coords.shape[0])
    n_glass = int(slide.off_coords.shape[0]) if slide.off_coords is not None else 0
    glass_umis = float(np.sum(debled.get("counts_glass_recovered", 0.0)))
    ambient_umis = float(np.sum(debled.get("ambient_umis_removed", 0.0)))
    raw_umis = float(np.sum(slide.counts))

    action = (
        "PASS — Tissue permeabilization intact; standard downstream deconvolution safe."
        if qc["SPIS_score"] >= 82.0
        else (
            "REVIEW — Mild lateral diffusion detected; use somatic de-bled layer (counts_debled) for boundary L-R."
            if qc["SPIS_score"] >= 66.0
            else "ALERT — Elevated lateral permeabilization bleed; mandatory somatic UMI de-bleeding prior to crosstalk calling."
        )
    )

    lr_alerts: list[dict] = []
    if lr_df is not None and not lr_df.empty and "Boundary_Phantom_Reduction_Pct" in lr_df.columns:
        top_lr = lr_df.sort_values("Boundary_Phantom_Reduction_Pct", ascending=False).head(5)
        for _, r in top_lr.iterrows():
            lr_alerts.append({
                "ligand": str(r.get("Ligand", "")),
                "receptor": str(r.get("Receptor", "")),
                "category": str(r.get("Category", "")),
                "phantom_reduction_pct": float(r["Boundary_Phantom_Reduction_Pct"]),
                "plaque_or_niche_fold_debled": float(r.get("Plaque_Niche_FoldEnrich_Debled", 1.0)),
            })

    report = {
        "slide_id": slide.slide_id,
        "genotype": slide.genotype,
        "n_tissue_spots": n_tissue,
        "n_glass_spots": n_glass,
        "raw_tissue_umis": raw_umis,
        "glass_umis_recovered": glass_umis,
        "ambient_umis_removed": ambient_umis,
        "SPIS_score": float(qc["SPIS_score"]),
        "QC_grade": str(qc["QC_grade"]),
        "recommended_action": action,
        "lambda_um": float(qc["lambda_um"]),
        "beta_median": float(qc["beta_median"]),
        "beta_p95": float(qc["beta_p95"]),
        "high_bleed_spot_pct": 100.0 * float(qc["high_bleed_spot_frac"]),
        "porosity_mean": float(np.mean(porosity)),
        "porosity_iqr": float(np.percentile(porosity, 75.0) - np.percentile(porosity, 25.0)),
        "top_phantom_lr_alerts": lr_alerts,
    }

    md_lines = [
        f"# Clinical Spatial Permeabilization QC Report: `{slide.slide_id}`",
        "",
        f"- **Genotype / Specimen:** `{slide.genotype}`",
        f"- **SPIS Integrity Score:** **{report['SPIS_score']:.1f} / 100** — **{report['QC_grade']}**",
        f"- **Recommended Action:** {action}",
        f"- **Capture Footprint:** `{n_tissue:,}` tissue spots | `{n_glass:,}` bare-glass sentinel spots | `{raw_umis:,.0f}` raw tissue UMIs",
        f"- **Bleed Physics:** median $\\hat{{\\beta}} = {report['beta_median']:.3f}$ (P95 `{report['beta_p95']:.3f}`), characteristic length $\\hat{{\\lambda}} = {report['lambda_um']:.1f}\\,\\mu\\text{{m}}$, `{report['high_bleed_spot_pct']:.1f}%` high-bleed spots ($\\hat{{\\beta}} > 0.20$)",
        f"- **H&E Stain Porosity:** mean $\\varepsilon = {report['porosity_mean']:.3f}$ (IQR `{report['porosity_iqr']:.3f}`)",
        f"- **Somatic De-bleeding Accounting:** `{glass_umis:,.0f}` bare-glass UMIs recovered back to originating somas; `{ambient_umis:,.0f}` ambient UMIs removed",
    ]
    if lr_alerts:
        md_lines.extend(["", "## Top Boundary Phantom Crosstalk Alerts", "", "| Ligand–Receptor | Compartment | Boundary Phantom Reduction | Niche Fold (De-bled) |", "| :--- | :--- | :---: | :---: |"])
        for al in lr_alerts:
            md_lines.append(f"| `{al['ligand']}–{al['receptor']}` | `{al['category']}` | `{al['phantom_reduction_pct']:+.1f}%` | `{al['plaque_or_niche_fold_debled']:.2f}x` |")
    md_text = "\n".join(md_lines) + "\n"
    report["markdown"] = md_text

    if out_dir is not None:
        od = Path(out_dir)
        od.mkdir(parents=True, exist_ok=True)
        (od / f"{slide.slide_id}_clinical_qc.json").write_text(
            json.dumps({k: v for k, v in report.items() if k != "markdown"}, indent=2), encoding="utf-8"
        )
        (od / f"{slide.slide_id}_clinical_qc_report.md").write_text(md_text, encoding="utf-8")
    return report
