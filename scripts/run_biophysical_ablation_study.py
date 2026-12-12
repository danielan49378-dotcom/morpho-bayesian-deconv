#!/usr/bin/env python3
"""Mechanistic Biophysical Component Ablation Study (v6.0.0):
Isolates exact marginal contributions of Beer-Lambert H&E stain physics, transcript mobility d_g,
and open-boundary bare-glass mass conservation across:
  (1) 6 real cached 10x Visium Space Ranger slides (Mouse/Human, Fresh-Frozen/FFPE)
  (2) 4-fold Cohort LOSO-CV (MAE_27, Boundary, DAM, Coverage_90_All)
"""

from __future__ import annotations

from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy import stats
import torch

from morpho_deconv.classical import MorphoBayesianDeconvolver
from morpho_deconv.graphs import build_spatial_graphs, fit_project_pca
from morpho_deconv.io import align_slide_and_reference, load_visium_spaceranger
from morpho_deconv.learned import LearnedDeconvolver, build_slide_tensors
from morpho_deconv.metrics import evaluate_slide
from morpho_deconv.simulator import simulate_cohort
from morpho_deconv.types import STRATUM_MASK, build_stratum_mask
from run_pan_organ_chemistry_atlas import _build_tissue_only_compartment_reference

ABLATION_CONFIGS = [
    ("Full_M6", "learned", False, False, False),
    ("M6_NoGeneMobility", "learned", True, False, False),
    ("M6_NoStainPhysics", "learned", False, True, False),
    ("M6_ClosedBoundary", "learned", False, False, True),
    ("M6b_UniformBleed", "global", False, False, False),
    ("M6a_NoUnmix", "none", False, False, False),
]

REAL_VISIUM_ABLATION_SLIDES = [
    ("Mouse_Brain_FF_Anterior_Sec1", "visium_anterior", "Mouse", "Fresh_Frozen", "Brain"),
    ("Mouse_Brain_FF_Posterior_Sec1", "visium_posterior", "Mouse", "Fresh_Frozen", "Brain"),
    ("Mouse_Brain_FF_Coronal", "visium_coronal", "Mouse", "Fresh_Frozen", "Brain"),
    ("Mouse_Brain_FFPE", "visium_mouse_brain_ffpe", "Mouse", "FFPE", "Brain"),
    ("Human_Breast_FF_Sec1", "visium_human_breast_ff_s1", "Human", "Fresh_Frozen", "Breast_Cancer"),
    ("Human_Prostate_Cancer_FFPE", "visium_human_prostate_ca_ffpe", "Human", "FFPE", "Prostate_Cancer"),
]


def run_real_visium_ablation(data_dir: Path, out_dir: Path) -> pd.DataFrame:
    allen_ref_path = Path("./results_visium_v4/allen_mop_18subclasses_ref.csv")
    allen_ref = pd.read_csv(allen_ref_path, index_col=0) if allen_ref_path.exists() else None

    rows = []
    for slide_id, cache_dir, species, chem, organ in REAL_VISIUM_ABLATION_SLIDES:
        outs = data_dir / cache_dir / "outs"
        if not outs.exists():
            print(f"Skipping missing slide {outs}", flush=True)
            continue
        s_raw = load_visium_spaceranger(outs, slide_id=slide_id, genotype=f"{species}_{chem}_{organ}")
        s_gset = {g for g, t in zip(s_raw.gene_names, s_raw.counts.sum(axis=0)) if t > 0}
        if species == "Mouse" and organ == "Brain" and allen_ref is not None and len(set(allen_ref.columns) & s_gset) >= 220:
            ref_df = allen_ref[[g for g in allen_ref.columns if g in s_gset]].copy()
        else:
            ref_df = _build_tissue_only_compartment_reference(s_raw, list(s_gset), n_comp=8, max_genes=320)

        smask = build_stratum_mask(list(ref_df.index))
        genes_all = list(ref_df.columns)
        perm = np.random.default_rng(42).permutation(len(genes_all))
        n_hold = max(25, len(genes_all) // 5)
        hold_genes = [genes_all[i] for i in np.sort(perm[:n_hold])]
        train_genes = [genes_all[i] for i in np.sort(perm[n_hold:])]

        slide_tr, ref_tr, _, sm_tr, _ = align_slide_and_reference(s_raw, ref_df[train_genes], smask)
        fit_project_pca([slide_tr], None, k=min(16, slide_tr.plip_raw.shape[1]))
        build_spatial_graphs(slide_tr)

        g_map = {g: i for i, g in enumerate(s_raw.gene_names)}
        x_hold = s_raw.counts[:, [g_map[g] for g in hold_genes]].astype(np.float64)
        off_hold = s_raw.off_counts[:, [g_map[g] for g in hold_genes]].astype(np.float64)
        r_hold = ref_df[hold_genes].to_numpy(dtype=np.float64)

        cl_tr = MorphoBayesianDeconvolver(ref_tr, stratum_mask=sm_tr)
        cl_tr.fit_training_priors([slide_tr])
        st_tr = build_slide_tensors(slide_tr, cl_tr.train_anchor_w[0])
        base = LearnedDeconvolver(cl_tr.ref_g * cl_tr.umi_scale, sm_tr, "none", 320, 220, seed=42).fit_stage1([st_tr])

        lib_h = np.maximum(x_hold.sum(axis=1, keepdims=True), 1.0)
        x_norm = np.log1p(x_hold / lib_h * 1e4)
        g_true_umi = off_hold.sum(axis=1)

        full_glass_r = None
        slide_rows = []
        for vname, mode, ab_mob, ab_stain, ab_open in ABLATION_CONFIGS:
            dec = base.clone_for_mode(
                mode, ablate_gene_mobility=ab_mob, ablate_stain_physics=ab_stain, ablate_open_boundary=ab_open
            ).fit_stage2_kernel([st_tr])
            res = dec.infer(st_tr, n_post=150)
            with torch.no_grad():
                wt = torch.as_tensor(res["w_mean"], dtype=st_tr.counts_t.dtype, device=dec.device)
                cap_all = dec.model.capture_all(wt, st_tr).cpu().numpy()

            pr = np.maximum(cap_all[: st_tr.n_tissue] @ r_hold, 1e-8)
            pn = np.log1p(pr / np.maximum(pr.sum(axis=1, keepdims=True), 1e-8) * 1e4)
            pears = [stats.pearsonr(x_norm[:, g], pn[:, g])[0] for g in range(len(hold_genes)) if x_norm[:, g].std() > 1e-6 and pn[:, g].std() > 1e-6]

            if cap_all.shape[0] > st_tr.n_tissue and g_true_umi.size > 5 and cap_all[st_tr.n_tissue :].sum() > 1e-6:
                gp = (cap_all[st_tr.n_tissue :] @ r_hold).sum(axis=1)
                r_gl = float(stats.pearsonr(np.log1p(g_true_umi), np.log1p(gp))[0]) if gp.std() > 1e-8 else 0.0
                rho_gl = float(stats.spearmanr(g_true_umi, gp)[0]) if gp.std() > 1e-8 else 0.0
            else:
                r_gl, rho_gl = 0.0, 0.0

            if vname == "Full_M6":
                full_glass_r = r_gl
            slide_rows.append({
                "Slide": slide_id, "Chemistry": chem, "Organ": organ, "Variant": vname,
                "Unseen_Glass_LogUMI_Pearson_r": r_gl, "Unseen_Glass_Spearman_rho": rho_gl,
                "Unseen_Tissue_Gene_r": float(np.mean(pears)),
                "Glass_Loss_Pct": 100.0 * float(res["glass_loss_frac"].mean()),
                "Mean_Beta": float(res["beta"].mean()),
            })
        for r in slide_rows:
            r["Delta_vs_Full_Glass_r"] = r["Unseen_Glass_LogUMI_Pearson_r"] - (full_glass_r or 0.0)
            rows.append(r)
        print(f"Real Visium ablation done: {slide_id} | Full_M6 glass_r={full_glass_r:.4f}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "biophysical_ablation_real_visium.csv", index=False)
    print("\n=== REAL 10X VISIUM 6-SLIDE BIOPHYSICAL ABLATION SUMMARY ===")
    print(df.groupby("Variant", sort=False)[["Unseen_Glass_LogUMI_Pearson_r", "Delta_vs_Full_Glass_r", "Unseen_Tissue_Gene_r", "Glass_Loss_Pct"]].mean().to_string(float_format=lambda v: f"{v:.4f}"))
    return df


def run_loso_ablation(out_dir: Path) -> pd.DataFrame:
    ref_obs, cohort = simulate_cohort(n_spots=360, seed=42)
    rows = []
    for i, test_slide in enumerate(cohort):
        train_slides = [s for j, s in enumerate(cohort) if j != i]
        fit_project_pca(train_slides, test_slide, k=16)
        for s in cohort:
            build_spatial_graphs(s)
        classical = MorphoBayesianDeconvolver(ref_obs, stratum_mask=STRATUM_MASK)
        classical.fit_training_priors(train_slides)
        m1_w, _ = classical.solve_slide(test_slide, test_slide.n_tilde, tau_w=classical.tau, f_strata=test_slide.strata)
        tr_t = [build_slide_tensors(s, w0) for s, w0 in zip(train_slides, classical.train_anchor_w)]
        te_t = build_slide_tensors(test_slide, m1_w)
        base = LearnedDeconvolver(classical.ref_g * classical.umi_scale, STRATUM_MASK, "none", 650, 420, seed=42 + i).fit_stage1(tr_t)

        for vname, mode, ab_mob, ab_stain, ab_open in ABLATION_CONFIGS:
            dec = base.clone_for_mode(
                mode, ablate_gene_mobility=ab_mob, ablate_stain_physics=ab_stain, ablate_open_boundary=ab_open
            ).fit_stage2_kernel(tr_t)
            res = dec.infer(te_t, n_post=240)
            df_m, _ = evaluate_slide(test_slide, {vname: (res["w_mean"], res["p_mean"])})
            m_row = df_m.iloc[0].to_dict()
            m_row["Fold"] = i
            m_row["Coverage_90_All"] = float(((res["p_lo"] <= test_slide.p_true) & (test_slide.p_true <= res["p_hi"])).mean())
            rows.append(m_row)
        print(f"Cohort LOSO ablation fold {test_slide.slide_id} done.", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "biophysical_ablation_loso.csv", index=False)
    print("\n=== COHORT 4-FOLD LOSO-CV BIOPHYSICAL ABLATION SUMMARY ===")
    print(df.groupby("Model", sort=False)[["MAE_27", "JSD_27", "MAE_Boundary", "MAE_DAM", "MAE_Interior", "Coverage_90_All"]].mean().to_string(float_format=lambda v: f"{v:.4f}"))
    return df


def main() -> None:
    torch.set_num_threads(8)
    t0 = time.time()
    data_dir, out_dir = Path("./data"), Path("./results_v6")
    out_dir.mkdir(parents=True, exist_ok=True)
    if not (out_dir / "biophysical_ablation_real_visium.csv").exists():
        run_real_visium_ablation(data_dir, out_dir)
    else:
        df_rv = pd.read_csv(out_dir / "biophysical_ablation_real_visium.csv")
        print("Loaded cached 6-slide real Visium ablation CSV ->", len(df_rv), "rows", flush=True)
    run_loso_ablation(out_dir)
    print(f"\nCompleted Pillar 2 Biophysical Ablation Study in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
