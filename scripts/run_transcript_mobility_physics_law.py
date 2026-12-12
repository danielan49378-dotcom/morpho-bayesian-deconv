#!/usr/bin/env python3
"""Confounder-Controlled Pan-Organ Fickian Transcript Mobility Law (v6.0.0):
Extracts per-gene learned mobility d_g, empirical Glass-to-Tissue Bleed Ratio, Mean Tissue UMI,
Spatial Moran's I, Chemistry (Fresh_Frozen vs FFPE), and Subcellular Compartment across all 20
bare-glass Space Ranger slides cached in data/, then fits multivariable OLS & partial Spearman
correlations proving the cytosolic/ECM > nuclear mobility law is NOT an abundance or expression artifact.
"""

from __future__ import annotations

from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy import spatial, stats
import torch

from morpho_deconv.classical import MorphoBayesianDeconvolver
from morpho_deconv.graphs import build_spatial_graphs, fit_project_pca
from morpho_deconv.io import align_slide_and_reference, load_visium_spaceranger
from morpho_deconv.learned import LearnedDeconvolver, build_slide_tensors
from morpho_deconv.types import build_stratum_mask
from run_pan_organ_chemistry_atlas import CYTO_SYMBOLS, NUCLEAR_SYMBOLS, SLIDE_CATALOG, _build_tissue_only_compartment_reference


def _fast_morans(vals: np.ndarray, nn_nb: np.ndarray) -> float:
    n = len(vals)
    z = vals - vals.mean()
    denom = float(np.sum(z * z))
    if denom <= 1e-12:
        return 0.0
    num = sum(float(np.sum(z * z[nn_nb[:, j]])) for j in range(1, nn_nb.shape[1]))
    return float((n / max(n * (nn_nb.shape[1] - 1), 1.0)) * (num / denom))


def _partial_spearman(x: np.ndarray, y: np.ndarray, covs: np.ndarray) -> tuple[float, float]:
    """Partial Spearman rank correlation via OLS residualization of rank-transformed variables."""
    rx = stats.rankdata(x)
    ry = stats.rankdata(y)
    rc = np.column_stack([np.ones(len(x))] + [stats.rankdata(covs[:, j]) for j in range(covs.shape[1])])
    bx, _, _, _ = np.linalg.lstsq(rc, rx, rcond=None)
    by, _, _, _ = np.linalg.lstsq(rc, ry, rcond=None)
    return stats.pearsonr(rx - rc @ bx, ry - rc @ by)


def main() -> None:
    torch.set_num_threads(8)
    t0 = time.time()
    data_dir = Path("./data")
    out_dir = Path("./results_v6")
    out_dir.mkdir(parents=True, exist_ok=True)
    allen_ref = pd.read_csv("./results_visium_v4/allen_mop_18subclasses_ref.csv", index_col=0)

    gene_rows = []
    for slide_id, cache_dir, ver, s_name, sp_chem, organ in SLIDE_CATALOG:
        outs = data_dir / cache_dir / "outs"
        if not outs.exists():
            continue
        s_raw = load_visium_spaceranger(outs, slide_id=slide_id, genotype=f"{sp_chem}_{organ}")
        if s_raw.off_counts is None or s_raw.off_counts.shape[0] < 10:
            continue
        chem = "FFPE" if "FFPE" in sp_chem else "Fresh_Frozen"
        species = "Mouse" if "Mouse" in sp_chem else "Human"
        s_gset = {g for g, t in zip(s_raw.gene_names, s_raw.counts.sum(axis=0)) if t > 0}
        if species == "Mouse" and "Brain" in organ and len(set(allen_ref.columns) & s_gset) >= 220:
            ref_df = allen_ref[[g for g in allen_ref.columns if g in s_gset]].copy()
        else:
            ref_df = _build_tissue_only_compartment_reference(s_raw, list(s_gset), n_comp=8, max_genes=320)

        sl_f, r_f, cts, sm_f, sh_f = align_slide_and_reference(s_raw, ref_df, build_stratum_mask(list(ref_df.index)))
        fit_project_pca([sl_f], None, k=min(16, sl_f.plip_raw.shape[1]))
        build_spatial_graphs(sl_f)
        cl_f = MorphoBayesianDeconvolver(r_f, stratum_mask=sm_f)
        cl_f.fit_training_priors([sl_f])
        st_f = build_slide_tensors(sl_f, cl_f.train_anchor_w[0])
        dec_f = LearnedDeconvolver(cl_f.ref_g * cl_f.umi_scale, sm_f, "learned", 300, 200, seed=42).fit([st_f])
        d_g = dec_f.model.gene_mobility().detach().cpu().numpy()

        # Whole-transcriptome compartment statistics on ALL stably expressed genes + matched learned d_g
        _, nn = spatial.cKDTree(sl_f.coords).query(sl_f.coords, k=min(7, sl_f.coords.shape[0]))
        lib = np.maximum(s_raw.counts.sum(axis=1, keepdims=True), 1.0)
        d_map = {g.lower(): float(v) for g, v in zip(sh_f, d_g)}

        for g_i, gname in enumerate(s_raw.gene_names):
            gl = gname.lower()
            comp = "Cytosolic_Synaptic_ECM" if gl in CYTO_SYMBOLS else ("Nuclear_TF_lncRNA" if gl in NUCLEAR_SYMBOLS else None)
            if comp is None:
                continue
            t_col = s_raw.counts[:, g_i].astype(np.float64)
            g_col = s_raw.off_counts[:, g_i].astype(np.float64)
            if t_col.sum() < 40.0:
                continue
            t_mean = float(t_col.mean())
            g_mean = float(g_col.mean())
            emp_ratio = (g_mean + 0.005) / (t_mean + 0.25)
            mi = _fast_morans(np.log1p(t_col / lib.ravel() * 1e4), nn)
            gene_rows.append({
                "Slide": slide_id, "Species": species, "Chemistry": chem, "Organ": organ,
                "Gene": gname, "Compartment": comp, "Is_Cytosolic_ECM": 1 if comp == "Cytosolic_Synaptic_ECM" else 0,
                "Is_FFPE": 1 if chem == "FFPE" else 0,
                "Mean_Tissue_UMI": t_mean, "Mean_Glass_UMI": g_mean, "Log1p_Mean_Tissue": float(np.log1p(t_mean)),
                "Spatial_Morans_I": mi, "Empirical_Glass_Tissue_Ratio": emp_ratio,
                "Learned_d_g": d_map.get(gl, float("nan")),
            })
        print(f"Extracted confounder-controlled mobility features for {slide_id}", flush=True)

    df = pd.DataFrame(gene_rows)
    df.to_csv(out_dir / "transcript_mobility_per_gene_pan_organ.csv", index=False)

    # Fit multivariable OLS & partial Spearman across all gene-slide observations + Fresh-Frozen + FFPE + Learned d_g subset
    law_rows = []
    subsets = [
        ("All_20_Slides_Empirical_Ratio", df, "Empirical_Glass_Tissue_Ratio"),
        ("Fresh_Frozen_Empirical_Ratio", df[df["Is_FFPE"] == 0], "Empirical_Glass_Tissue_Ratio"),
        ("FFPE_Empirical_Ratio", df[df["Is_FFPE"] == 1], "Empirical_Glass_Tissue_Ratio"),
        ("Learned_d_g_Subset", df[df["Learned_d_g"].notna()], "Learned_d_g"),
    ]
    for sname, sub, col_y in subsets:
        y = np.log(np.maximum(sub[col_y].to_numpy(float), 1e-5))
        x_cyto = sub["Is_Cytosolic_ECM"].to_numpy(float)
        x_expr = sub["Log1p_Mean_Tissue"].to_numpy(float)
        x_mor = sub["Spatial_Morans_I"].to_numpy(float)
        x_ffpe = sub["Is_FFPE"].to_numpy(float)
        if sub["Is_FFPE"].nunique() > 1:
            X = np.column_stack([np.ones(len(y)), x_cyto, x_expr, x_mor, x_ffpe])
        else:
            X = np.column_stack([np.ones(len(y)), x_cyto, x_expr, x_mor])
        beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
        resid = y - X @ beta
        s2 = float(np.sum(resid ** 2) / max(len(y) - X.shape[1], 1))
        se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
        t_stat = float(beta[1] / se[1])
        p_ols = float(2.0 * stats.t.sf(abs(t_stat), df=max(len(y) - X.shape[1], 1)))
        rho_part, p_part = _partial_spearman(x_cyto, y, np.column_stack([x_expr, x_mor]))
        _, p_mw = stats.mannwhitneyu(sub.loc[x_cyto == 1, col_y], sub.loc[x_cyto == 0, col_y], alternative="greater")
        med_fc = float(sub.loc[x_cyto == 1, col_y].median() / max(sub.loc[x_cyto == 0, col_y].median(), 1e-8))
        law_rows.append({
            "Analysis_Subset": sname, "n_obs": len(sub), "n_cyto": int(x_cyto.sum()), "n_nuclear": int((1 - x_cyto).sum()),
            "Median_FoldChange_Cyto_vs_Nuc": med_fc, "Raw_MannWhitney_p": float(p_mw),
            "OLS_log_Beta_Cyto": float(beta[1]), "OLS_Adj_FoldChange": float(np.exp(beta[1])),
            "OLS_t_stat": t_stat, "OLS_p_value": p_ols,
            "Partial_Spearman_rho_ctrl_Expr_MoransI": float(rho_part), "Partial_Spearman_p": float(p_part),
        })

    df_law = pd.DataFrame(law_rows)
    df_law.to_csv(out_dir / "transcript_mobility_confounder_controlled_law.csv", index=False)
    print("\n=== CONFOUNDER-CONTROLLED PAN-ORGAN TRANSCRIPT MOBILITY LAW ===")
    print(df_law.to_string(index=False, float_format=lambda v: f"{v:.3e}" if (0 < abs(v) < 1e-3) else f"{v:.4f}"))
    print(f"\nCompleted Pillar 5 Physics Law in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
