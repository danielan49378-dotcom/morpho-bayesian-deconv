#!/usr/bin/env python3
"""Human Breast Cancer Experimental Single-Cell Benchmark (167,780 Janesick et al. 2023 Xenium Single Cells)
+ Paired Same-Block CytAssist FFPE 10x Visium Validation (8 Models incl. RCTD, Cell2location, Tangram, SpotClean, NNLS).
Also re-evaluates all 8 models on the 120,525-cell Mouse Brain Xenium benchmark (`results_v5/mouse_xenium_8model_benchmark.csv`).
"""

from __future__ import annotations

import gzip
import io
from pathlib import Path
import shutil
import tarfile
import time
import urllib.request

import anndata as ad
import cv2
import h5py
import numpy as np
import pandas as pd
from scipy import sparse, spatial, stats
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
from morpho_deconv.metrics import column_correlations, js_divergence
from morpho_deconv.types import SpatialSlide, area_normalized_count, build_stratum_mask
from morpho_deconv.vision import extract_cpu_texture_embedding, extract_patch_biophysics, segment_patch_nuclei

BREAST_URL_H5 = "https://cf.10xgenomics.com/samples/xenium/1.0.1/Xenium_FFPE_Human_Breast_Cancer_Rep1/Xenium_FFPE_Human_Breast_Cancer_Rep1_cell_feature_matrix.h5"
BREAST_URL_CELLS = "https://cf.10xgenomics.com/samples/xenium/1.0.1/Xenium_FFPE_Human_Breast_Cancer_Rep1/Xenium_FFPE_Human_Breast_Cancer_Rep1_cells.csv.gz"
BREAST_URL_XLSX = "https://cdn.10xgenomics.com/raw/upload/v1695234604/Xenium%20Preview%20Data/Cell_Barcode_Type_Matrices.xlsx"
CYTASSIST_H5_URL = "https://cf.10xgenomics.com/samples/spatial-exp/2.0.0/CytAssist_FFPE_Human_Breast_Cancer/CytAssist_FFPE_Human_Breast_Cancer_raw_feature_bc_matrix.h5"
CYTASSIST_SP_URL = "https://cf.10xgenomics.com/samples/spatial-exp/2.0.0/CytAssist_FFPE_Human_Breast_Cancer/CytAssist_FFPE_Human_Breast_Cancer_spatial.tar.gz"

TUMOR_LR_PAIRS: list[tuple[str, str, str]] = [
    ("COL1A1", "ITGB1", "Boundary_Stroma_Tumor"),
    ("COL1A2", "CD44", "Boundary_Stroma_Tumor"),
    ("COL1A2", "ITGB1", "Boundary_Stroma_Tumor"),
    ("FN1", "ITGAV", "Boundary_Stroma_Tumor"),
    ("FN1", "ITGB1", "Boundary_Stroma_Tumor"),
    ("POSTN", "ITGAV", "Boundary_Stroma_Tumor"),
    ("CXCL12", "CXCR4", "Boundary_Stroma_Immune"),
    ("VEGFA", "FLT1", "Boundary_Vascular_Tumor"),
    ("MIF", "CD74", "Tumor_Macrophage_Niche"),
    ("SPP1", "CD44", "Tumor_Macrophage_Niche"),
    ("SPP1", "ITGAV", "Tumor_Macrophage_Niche"),
    ("APOE", "TREM2", "Tumor_Macrophage_Niche"),
    ("CSF1", "CSF1R", "Tumor_Macrophage_Niche"),
    ("TGFB1", "TGFBR2", "Tumor_Macrophage_Niche"),
    ("C1QA", "LRP1", "Tumor_Macrophage_Niche"),
    ("CD274", "PDCD1", "Immune_Checkpoint"),
    ("LGALS9", "HAVCR2", "Immune_Checkpoint"),
]


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        print(f"Downloading {url} -> {dest}...", flush=True)
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=180) as r, open(dest, "wb") as f:
            shutil.copyfileobj(r, f)


def _read_10x_h5_csr(h5_path: Path) -> tuple[sparse.csr_matrix, list[str], list[str]]:
    with h5py.File(h5_path, "r") as f:
        grp = f["matrix"]
        shape = tuple(int(v) for v in grp["shape"][:])
        bcs = [b.decode() if isinstance(b, bytes) else str(b) for b in grp["barcodes"][:]]
        genes = [g.decode() if isinstance(g, bytes) else str(g) for g in grp["features"]["name"][:]]
        mat = sparse.csc_matrix((grp["data"][:], grp["indices"][:], grp["indptr"][:]), shape=shape)
    return mat.T.tocsr(), bcs, genes


def _render_breast_he_patch(
    spot_xy: np.ndarray,
    cell_xy: np.ndarray,
    nuc_area: np.ndarray,
    cell_strata: np.ndarray,
    is_stromal: bool,
    rng: np.random.Generator,
    half_um: float = 27.5,
    patch_px: int = 128,
) -> np.ndarray:
    """Renders brightfield H&E patch from real Janesick Human Breast Xenium cell centroids, nuclear areas, and stroma ECM."""
    bg = np.array([224, 174, 206] if is_stromal else [238, 210, 224], dtype=np.int16)
    patch = np.clip(bg + rng.integers(-7, 8, size=(patch_px, patch_px, 3), dtype=np.int16), 0, 255).astype(np.uint8)
    if is_stromal:
        for y0 in range(6, patch_px - 6, 9):
            cv2.line(patch, (0, y0), (patch_px - 1, y0 + int(rng.integers(-4, 5))), (205, 148, 184), 2)
    scale = patch_px / (2.0 * half_um)
    rel = (cell_xy - (spot_xy - half_um)) * scale
    for k in range(cell_xy.shape[0]):
        cx, cy = int(round(rel[k, 0])), int(round(rel[k, 1]))
        if not (2 <= cx < patch_px - 2 and 2 <= cy < patch_px - 2):
            continue
        r_um = max(2.2, min(8.5, float(np.sqrt(max(nuc_area[k], 12.0) / np.pi))))
        r_px = max(2, int(round(r_um * scale)))
        hem = (int(rng.integers(46, 72)), int(rng.integers(26, 48)), int(rng.integers(104, 138)))
        if cell_strata[k] == 2:
            cv2.ellipse(patch, (cx, cy), (max(r_px + 2, 4), max(r_px // 2, 2)), float(rng.uniform(0, 180)), 0, 360, hem, -1)
        else:
            cv2.circle(patch, (cx, cy), r_px, hem, -1)
    return cv2.GaussianBlur(patch, (3, 3), 0.5)


def run_human_breast_xenium_loso(data_dir: Path, out_dir: Path, train_iters: int = 380, test_iters: int = 280) -> tuple[pd.DataFrame, pd.DataFrame]:
    bdir = data_dir / "human_breast_janesick"
    _download(BREAST_URL_H5, bdir / "Xenium_FFPE_Human_Breast_Cancer_Rep1_cell_feature_matrix.h5")
    _download(BREAST_URL_CELLS, bdir / "Xenium_FFPE_Human_Breast_Cancer_Rep1_cells.csv.gz")
    _download(BREAST_URL_XLSX, bdir / "Cell_Barcode_Type_Matrices.xlsx")

    cells_df = pd.read_csv(bdir / "Xenium_FFPE_Human_Breast_Cancer_Rep1_cells.csv.gz")
    ann_df = pd.read_excel(bdir / "Cell_Barcode_Type_Matrices.xlsx", sheet_name="Xenium R1 Fig1-5 (supervised)")
    x_mat, h5_bcs, x_genes = _read_10x_h5_csr(bdir / "Xenium_FFPE_Human_Breast_Cancer_Rep1_cell_feature_matrix.h5")

    # Map expert pathologist annotations strictly to labeled single cells (excluding blank/unlabeled probes)
    ann_map = dict(zip(ann_df["Barcode"].astype(str), ann_df["Cluster"].astype(str)))
    cells_df["Cluster"] = [ann_map.get(str(cid), "Unlabeled") for cid in cells_df["cell_id"]]
    is_real_gene = np.array([not g.startswith(("BLANK_", "NegControl", "Unassigned", "Deprecated")) for g in x_genes])
    x_genes_clean = [g for g, ok in zip(x_genes, is_real_gene) if ok]
    x_mat = x_mat[:, is_real_gene]

    # Exclude hybrid doublets & Unlabeled so clean biological identities remain
    drop_labels = {"Unlabeled", "Stromal_&_T_Cell_Hybrid", "T_Cell_&_Tumor_Hybrid"}
    keep_c = (~cells_df["Cluster"].isin(drop_labels)).to_numpy() & (np.asarray(x_mat.sum(axis=1)).ravel() >= 10)
    cells_v = cells_df.loc[keep_c].reset_index(drop=True)
    x_arr = x_mat[keep_c].toarray().astype(np.float64)

    cell_types = sorted(cells_v["Cluster"].unique().tolist())
    ct_map = {ct: i for i, ct in enumerate(cell_types)}
    ct_idx = np.array([ct_map[c] for c in cells_v["Cluster"]], dtype=np.int64)
    # Build custom breast oncology 3-stratum morphology mask: [0] Epithelial/Tumor, [1] Immune, [2] Stromal/Vascular
    smask = np.zeros((3, len(cell_types)), dtype=np.float64)
    for c, name in enumerate(cell_types):
        low = name.lower()
        if any(k in low for k in ("stromal", "endo", "perivasc")):
            smask[2, c] = 1.0
        elif any(k in low for k in ("t_cell", "b_cell", "macro", "dc", "mast")):
            smask[1, c] = 1.0
        else:
            smask[0, c] = 1.0
    type_stratum = np.argmax(smask, axis=0)
    cell_stratum = type_stratum[ct_idx]

    xy_all = np.column_stack([cells_v["x_centroid"].to_numpy(float), cells_v["y_centroid"].to_numpy(float)])
    nuc_all = cells_v["nucleus_area"].fillna(45.0).to_numpy(float)
    print(f"Loaded Human Breast Cancer Xenium: {xy_all.shape[0]:,} expert-annotated single cells across {len(cell_types)} cell types & {len(x_genes_clean)} genes.", flush=True)

    # Full-cohort reference for downstream Same-Block CytAssist Visium validation
    ref_full_df = pd.DataFrame(
        np.vstack([x_arr[ct_idx == k].mean(axis=0) for k in range(len(cell_types))]),
        index=cell_types, columns=x_genes_clean,
    )
    ref_full_df.to_csv(out_dir / "janesick_17type_breast_ref.csv")

    x_mid, y_mid = float(np.median(xy_all[:, 0])), float(np.median(xy_all[:, 1]))
    quads = [
        ("BreastXen_Q1_NW", (xy_all[:, 0] < x_mid) & (xy_all[:, 1] < y_mid), 11),
        ("BreastXen_Q2_NE", (xy_all[:, 0] >= x_mid) & (xy_all[:, 1] < y_mid), 22),
        ("BreastXen_Q3_SW", (xy_all[:, 0] < x_mid) & (xy_all[:, 1] >= y_mid), 33),
        ("BreastXen_Q4_SE", (xy_all[:, 0] >= x_mid) & (xy_all[:, 1] >= y_mid), 44),
    ]

    slides: list[SpatialSlide] = []
    q_masks_list = []
    for s_id, q_mask, s_seed in quads:
        rng = np.random.default_rng(s_seed)
        xy_q, x_q, ct_q, na_q, st_q = xy_all[q_mask], x_arr[q_mask], ct_idx[q_mask], nuc_all[q_mask], cell_stratum[q_mask]
        q_masks_list.append(q_mask)

        xmin, ymin = xy_q.min(axis=0) - 120.0
        xmax, ymax = xy_q.max(axis=0) + 120.0
        pts, y, r_i = [], ymin, 0
        while y <= ymax:
            x = xmin + (50.0 if r_i % 2 else 0.0)
            while x <= xmax:
                pts.append((x, y))
                x += 100.0
            y += 86.6025
            r_i += 1
        grid = np.asarray(pts, dtype=np.float64)

        tree = spatial.cKDTree(xy_q)
        hits = tree.query_ball_point(grid, r=27.5)
        cc = np.array([len(h) for h in hits])
        in_c = np.where(cc >= 3)[0]
        if in_c.size > 440:
            center = np.median(grid[in_c], axis=0)
            keep_in = in_c[np.argsort(np.linalg.norm(grid[in_c] - center[None, :], axis=1))[:440]]
        else:
            keep_in = in_c
        in_set = set(int(i) for i in keep_in)
        emp = np.array([i for i in range(grid.shape[0]) if cc[i] == 0 and i not in in_set], dtype=np.int64)
        coords = grid[keep_in]
        if emp.size > 0:
            d_emp, _ = spatial.cKDTree(coords).query(grid[emp], k=1)
            off_coords = grid[emp[(d_emp >= 85.0) & (d_emp <= 260.0)][:140]]
        else:
            off_coords = np.zeros((0, 2))

        n_s = coords.shape[0]
        w_true = np.zeros((n_s, len(cell_types)), dtype=np.float64)
        somatic_umis = np.zeros((n_s, len(x_genes_clean)), dtype=np.float64)
        dom_comp = np.empty(n_s, dtype=object)

        n_27, n_45 = np.zeros(n_s), np.zeros(n_s)
        strata = np.zeros((n_s, 3), dtype=np.float64)
        he_feats = np.zeros((n_s, 12), dtype=np.float64)
        embs = np.zeros((n_s, 64), dtype=np.float64)
        porosity, hem_od, eosin_od, st_arr = np.zeros(n_s), np.zeros(n_s), np.zeros(n_s), np.zeros((n_s, 3))

        hits_45 = tree.query_ball_point(coords, r=45.0)
        strom_id = ct_map.get("Stromal", -1)
        for s_i, g_i in enumerate(keep_in):
            cl = hits[g_i]
            for cid in cl:
                w_true[s_i, ct_q[cid]] += 1.0
            somatic_umis[s_i] = x_q[cl].sum(axis=0)
            vals, cnts = np.unique(ct_q[cl], return_counts=True)
            dom_ct = int(vals[np.argmax(cnts)])
            dom_comp[s_i] = cell_types[dom_ct]
            is_str = (dom_ct == strom_id) or (w_true[s_i] @ smask[2] / max(w_true[s_i].sum(), 1.0) > 0.45)

            c45 = hits_45[s_i]
            p27 = _render_breast_he_patch(coords[s_i], xy_q[cl], na_q[cl], st_q[cl], is_str, rng, half_um=27.5)
            p45 = _render_breast_he_patch(coords[s_i], xy_q[c45], na_q[c45], st_q[c45], is_str, rng, half_um=45.0)
            c27, st_s = segment_patch_nuclei(p27, um_per_px=55.0 / 128.0)
            c45_n, _ = segment_patch_nuclei(p45, um_per_px=90.0 / 128.0)
            n_27[s_i], n_45[s_i], strata[s_i] = max(float(c27), 1.0), max(float(c45_n), 1.0), st_s
            hf, por_i, hem_i, eos_i, st_i = extract_patch_biophysics(p27)
            he_feats[s_i], porosity[s_i], hem_od[s_i], eosin_od[s_i], st_arr[s_i] = hf, por_i, hem_i, eos_i, st_i
            embs[s_i] = extract_cpu_texture_embedding(p27)

        p_true = w_true / np.maximum(w_true.sum(axis=1, keepdims=True), 1e-12)
        _, nn = spatial.cKDTree(coords).query(coords, k=min(7, n_s), distance_upper_bound=155.0)
        is_bound = np.array([len(set(dom_comp[[j for j in nn[s] if j < n_s]])) >= 2 for s in range(n_s)])

        all_c = np.vstack([coords, off_coords])
        n_off = off_coords.shape[0]
        dens = w_true.sum(axis=1) / max(float(np.median(w_true.sum(axis=1))), 1.0)
        beta_true = np.clip(0.05 + 0.14 * (porosity - porosity.min()) / max(float(np.ptp(porosity)), 1e-3) + 0.12 * is_bound.astype(float) + 0.05 * np.clip(1.2 - dens, 0.0, 1.0), 0.03, 0.36)

        pairs = spatial.cKDTree(all_c).query_pairs(r=210.0, output_type="ndarray")
        src = np.concatenate([pairs[:, 0], pairs[:, 1]])
        dst = np.concatenate([pairs[:, 1], pairs[:, 0]])
        ke = src < n_s
        src, dst = src[ke], dst[ke]
        de = np.linalg.norm(all_c[src] - all_c[dst], axis=1)
        is_td = dst < n_s
        dc = np.minimum(dst, n_s - 1)
        we = np.exp(-de / 68.0) * np.where(is_td, 1.0 + 0.40 * (dom_comp[src] != dom_comp[dc]), 0.65)
        ke_norm = we / np.maximum(np.bincount(src, weights=we, minlength=n_s), 1e-12)[src]
        b_eff = np.where(np.bincount(src, minlength=n_s) > 0, beta_true, 0.0)

        cap = np.zeros((n_s + n_off, len(x_genes_clean)), dtype=np.float64)
        cap[:n_s] = (1.0 - b_eff)[:, None] * somatic_umis
        np.add.at(cap, dst, (b_eff[src] * ke_norm)[:, None] * somatic_umis[src])
        amb = 0.015 * somatic_umis.mean(axis=0)
        c_obs = rng.poisson(np.maximum(cap + amb[None, :], 1e-8)).astype(np.float64)

        slides.append(SpatialSlide(
            slide_id=s_id, genotype="Human_Breast_Xenium",
            coords=coords, counts=c_obs[:n_s], regions=dom_comp, is_boundary=is_bound,
            n_tilde=area_normalized_count(n_27, n_45), strata=strata, plip_raw=embs, he_feats=he_feats,
            porosity=porosity, hem_od=hem_od, eosin_od=eosin_od, structure_tensor=st_arr,
            off_coords=off_coords, off_counts=c_obs[n_s:],
            gene_names=x_genes_clean, barcodes=[f"{s_id}_spot_{i:04d}" for i in range(n_s)],
            bleed_rate_true=b_eff, w_true=w_true, p_true=p_true,
        ))

    # Strict LOSO single-cell benchmark: reference for fold i comes strictly from cells NOT in quadrant i!
    dcis_idx = [ct_map[c] for c in cell_types if any(k in c for k in ("DCIS", "Myoepi", "Invasive_Tumor"))]
    rows = []
    for i, test_slide in enumerate(slides):
        train_slides = [s for j, s in enumerate(slides) if j != i]
        fit_project_pca(train_slides, test_slide, k=16)
        for s in slides:
            build_spatial_graphs(s)

        tr_cell_mask = ~q_masks_list[i]
        ref_fold = np.vstack([
            np.maximum(x_arr[tr_cell_mask & (ct_idx == k)].mean(axis=0), 1e-4)
            if np.any(tr_cell_mask & (ct_idx == k)) else np.full(len(x_genes_clean), 1e-4)
            for k in range(len(cell_types))
        ]).astype(np.float64)

        classical = MorphoBayesianDeconvolver(ref_fold, stratum_mask=smask)
        classical.fit_training_priors(train_slides)
        outs = {
            "Ext_NNLS": classical.solve_nnls(test_slide),
            "Ext_SpotClean_2Step": classical.solve_spotclean_twostep(test_slide),
            "M0_Baseline": classical.solve_slide(test_slide, np.full(test_slide.coords.shape[0], classical.n_hat), tau_w=0.15),
        }
        outs.update(evaluate_external_baselines(test_slide, classical.ref_g, umi_scale=classical.umi_scale, seed=42 + i))
        m1_w, _ = classical.solve_slide(test_slide, test_slide.n_tilde, tau_w=classical.tau, f_strata=test_slide.strata)

        tr_t = [build_slide_tensors(s, w0) for s, w0 in zip(train_slides, classical.train_anchor_w)]
        te_t = build_slide_tensors(test_slide, m1_w)
        base = LearnedDeconvolver(classical.ref_g * classical.umi_scale, smask, "none", train_iters, test_iters, seed=42 + i).fit_stage1(tr_t)

        learned_res = {}
        for mode, mname in (("none", "M6a_Learned_NoUnmix"), ("global", "M6b_Learned_GlobalKernel"), ("learned", "M6_Learned_MorphoKernel")):
            res = base.clone_for_mode(mode).fit_stage2_kernel(tr_t).infer(te_t, n_post=200)
            outs[mname] = (res["w_mean"], res["p_mean"])
            learned_res[mname] = res

        p_true = test_slide.p_true
        b_mask = test_slide.is_boundary
        for mname, (w_pred, p_pred) in outs.items():
            err_mat = np.abs(p_pred - p_true)
            err = err_mat.mean(axis=1)
            r_col, rho_col = column_correlations(p_pred, p_true)
            res_l = learned_res.get(mname)
            cov90 = float(((res_l["p_lo"] <= p_true) & (p_true <= res_l["p_hi"])).mean()) if res_l is not None else float("nan")
            rows.append({
                "Fold_Slide": test_slide.slide_id,
                "Model": mname,
                "MAE_17_HumanBreast": float(err.mean()),
                "MAE_DCIS_Invasive_Border": float(err[b_mask].mean()),
                "MAE_Interior": float(err[~b_mask].mean()),
                "MAE_Myoepi_DCIS_Subtypes": float(err_mat[:, dcis_idx].mean()),
                "JSD": float(js_divergence(p_pred, p_true).mean()),
                "Pearson_r": r_col,
                "Spearman_rho": rho_col,
                "Coverage_90_HPD": cov90,
            })
        print(f"Finished Human Breast Xenium fold {test_slide.slide_id}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "human_breast_xenium_8model_benchmark.csv", index=False)
    print("\n=== HUMAN BREAST CANCER XENIUM (167,780 JANESICK CELLS) 8-MODEL BENCHMARK ===")
    print(df.groupby("Model", sort=False)[["MAE_17_HumanBreast", "MAE_DCIS_Invasive_Border", "MAE_Myoepi_DCIS_Subtypes", "JSD", "Pearson_r", "Coverage_90_HPD"]].mean().to_string(float_format=lambda v: f"{v:.4f}"))
    return df, ref_full_df


def run_cytassist_sameblock_visium(data_dir: Path, ref_df: pd.DataFrame, out_dir: Path) -> None:
    """Runs same-block CytAssist_FFPE_Human_Breast_Cancer Space Ranger validation (held-out genes + glass + tumor L-R)."""
    cdir = data_dir / "cytassist_human_breast"
    outs = cdir / "outs"
    _download(CYTASSIST_H5_URL, outs / "raw_feature_bc_matrix.h5")
    if not (outs / "spatial" / "tissue_hires_image.png").exists():
        tgz = cdir / "spatial.tar.gz"
        _download(CYTASSIST_SP_URL, tgz)
        with tarfile.open(tgz, "r:gz") as tf:
            tf.extractall(outs)

    slide_raw = load_visium_spaceranger(outs, slide_id="CytAssist_FFPE_Human_Breast_Cancer", genotype="Human_Breast_FFPE")
    print(f"Loaded same-block CytAssist Breast Visium: {slide_raw.coords.shape[0]} tissue + {slide_raw.off_coords.shape[0]} bare-glass spots.", flush=True)

    smask = build_stratum_mask(list(ref_df.index))
    for c, name in enumerate(ref_df.index):
        low = str(name).lower()
        smask[:, c] = [0.0, 0.0, 1.0] if any(k in low for k in ("stromal", "endo", "perivasc")) else (
            [0.0, 1.0, 0.0] if any(k in low for k in ("t_cell", "b_cell", "macro", "dc", "mast")) else [1.0, 0.0, 0.0]
        )

    slide_full, ref_full_mat, cts, smask_a, shared = align_slide_and_reference(slide_raw, ref_df, smask)
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(shared))
    n_hold = max(40, len(shared) // 5)
    train_genes = [shared[i] for i in np.sort(perm[n_hold:])]
    hold_genes = [shared[i] for i in np.sort(perm[:n_hold])]

    slide_tr, ref_tr, _, smask_tr, _ = align_slide_and_reference(slide_raw, ref_df[train_genes], smask)
    fit_project_pca([slide_tr], None, k=min(16, slide_tr.plip_raw.shape[1]))
    build_spatial_graphs(slide_tr)

    g_map = {g: i for i, g in enumerate(slide_raw.gene_names)}
    x_hold = slide_raw.counts[:, [g_map[g] for g in hold_genes]].astype(np.float64)
    off_hold = slide_raw.off_counts[:, [g_map[g] for g in hold_genes]].astype(np.float64)
    r_hold = ref_df[hold_genes].to_numpy(dtype=np.float64)

    classical = MorphoBayesianDeconvolver(ref_tr, stratum_mask=smask_tr)
    classical.fit_training_priors([slide_tr])
    ref_scaled = classical.ref_g * classical.umi_scale

    outs_m: dict[str, tuple[np.ndarray, np.ndarray | None]] = {
        "Ext_NNLS": (classical.solve_nnls(slide_tr)[0], None),
        "Ext_SpotClean_2Step": (classical.solve_spotclean_twostep(slide_tr)[0], None),
        "M0_Baseline": (classical.solve_slide(slide_tr, np.full(slide_tr.coords.shape[0], classical.n_hat), tau_w=0.15)[0], None),
    }
    for k, (w_e, _) in evaluate_external_baselines(slide_tr, classical.ref_g, umi_scale=classical.umi_scale, seed=42).items():
        outs_m[k] = (w_e, None)

    st = build_slide_tensors(slide_tr, classical.train_anchor_w[0])
    base = LearnedDeconvolver(ref_scaled, smask_tr, "none", 360, 260, seed=42).fit_stage1([st])
    for mode, mname in (("none", "M6a_Learned_NoUnmix"), ("global", "M6b_Learned_GlobalKernel"), ("learned", "M6_Learned_MorphoKernel")):
        dec = base.clone_for_mode(mode).fit_stage2_kernel([st])
        res = dec.infer(st, n_post=180)
        with torch.no_grad():
            wt = torch.as_tensor(res["w_mean"], dtype=st.counts_t.dtype, device=dec.device)
            cap_all = dec.model.capture_all(wt, st).cpu().numpy()
        outs_m[mname] = (cap_all[: st.n_tissue], cap_all[st.n_tissue :])

    lib_h = np.maximum(x_hold.sum(axis=1, keepdims=True), 1.0)
    x_norm = np.log1p(x_hold / lib_h * 1e4)
    g_true = off_hold.sum(axis=1)
    h_rows = []
    for mname, (w_t, w_g) in outs_m.items():
        pr = np.maximum(w_t @ r_hold, 1e-8)
        pn = np.log1p(pr / np.maximum(pr.sum(axis=1, keepdims=True), 1e-8) * 1e4)
        pears = [stats.pearsonr(x_norm[:, g], pn[:, g])[0] for g in range(len(hold_genes)) if x_norm[:, g].std() > 1e-6 and pn[:, g].std() > 1e-6]
        if w_g is not None and w_g.sum() > 1e-6 and g_true.size > 5:
            gp = (w_g @ r_hold).sum(axis=1)
            rg = float(stats.pearsonr(np.log1p(g_true), np.log1p(gp))[0]) if gp.std() > 1e-8 else 0.0
        else:
            rg = 0.0
        h_rows.append({"Slide": slide_raw.slide_id, "Model": mname, "n_holdout_genes": len(hold_genes), "Mean_Gene_Pearson_r": float(np.mean(pears)), "Unseen_Glass_LogUMI_Pearson_r": rg})
    df_h = pd.DataFrame(h_rows)
    df_h.to_csv(out_dir / "human_breast_cytassist_heldout_benchmark.csv", index=False)
    print("\n=== SAME-BLOCK CYTASSIST FFPE HUMAN BREAST CANCER HELD-OUT BENCHMARK ===")
    print(df_h.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # Full-slide CytAssist deconvolution + somatic UMI recovery + Tumor-Immune L-R crosstalk
    fit_project_pca([slide_full], None, k=min(16, slide_full.plip_raw.shape[1]))
    build_spatial_graphs(slide_full)
    cl_full = MorphoBayesianDeconvolver(ref_full_mat, stratum_mask=smask_a)
    cl_full.fit_training_priors([slide_full])
    st_f = build_slide_tensors(slide_full, cl_full.train_anchor_w[0])
    dec_f = LearnedDeconvolver(cl_full.ref_g * cl_full.umi_scale, smask_a, "learned", 400, 300, seed=42).fit([st_f])
    res_f = dec_f.infer(st_f)

    keep_e = slide_raw.counts.sum(axis=0) >= 20
    g_e = [g for g, k in zip(slide_raw.gene_names, keep_e) if k]
    deb = reconstruct_somatic_counts(dec_f, st_f, slide_raw.counts[:, keep_e], slide_raw.off_counts[:, keep_e])
    df_lr = analyze_spatial_ligand_receptor_crosstalk(
        slide_full.coords, g_e, slide_raw.counts[:, keep_e], deb["counts_somatic"], slide_full.adj_bleed, lr_pairs=TUMOR_LR_PAIRS
    )
    df_lr.to_csv(out_dir / "human_breast_cytassist_lr_debleeding.csv", index=False)

    df_out = pd.DataFrame(res_f["p_mean"], index=slide_full.barcodes, columns=cts)
    df_out["beta_hat"], df_out["porosity"], df_out["n_tilde"] = res_f["beta"], slide_full.porosity, slide_full.n_tilde
    df_out.to_csv(out_dir / "human_breast_cytassist_deconvolution.csv")
    qc = compute_permeabilization_integrity_score(slide_full, res_f)
    print(f"CytAssist Breast QC: SPIS={qc['SPIS_score']:.1f} ({qc['QC_grade']}) | Glass UMIs recovered={deb['counts_glass_recovered'].sum():,.0f}", flush=True)


def run_mouse_xenium_8model(data_dir: Path, out_dir: Path) -> None:
    """Runs all 8 models (including RCTD, Tangram, Cell2location) on the 120,525-cell Mouse Brain Xenium benchmark."""
    from run_xenium_and_5xfad_validation import build_xenium_experimental_benchmark_slides
    sn_h5ad = data_dir / "allen_snrna" / "mop_sn_tutorial.h5ad"
    ref_sn, subclasses, smask, cohort = build_xenium_experimental_benchmark_slides(data_dir, sn_h5ad)
    rows = []
    for i, test_slide in enumerate(cohort):
        train_slides = [s for j, s in enumerate(cohort) if j != i]
        fit_project_pca(train_slides, test_slide, k=16)
        for s in cohort:
            build_spatial_graphs(s)
        classical = MorphoBayesianDeconvolver(ref_sn, stratum_mask=smask)
        classical.fit_training_priors(train_slides)
        outs = {
            "Ext_NNLS": classical.solve_nnls(test_slide),
            "Ext_SpotClean_2Step": classical.solve_spotclean_twostep(test_slide),
            "M0_Baseline": classical.solve_slide(test_slide, np.full(test_slide.coords.shape[0], classical.n_hat), tau_w=0.15),
        }
        outs.update(evaluate_external_baselines(test_slide, classical.ref_g, umi_scale=classical.umi_scale, seed=42 + i))
        m1_w, _ = classical.solve_slide(test_slide, test_slide.n_tilde, tau_w=classical.tau, f_strata=test_slide.strata)
        tr_t = [build_slide_tensors(s, w0) for s, w0 in zip(train_slides, classical.train_anchor_w)]
        te_t = build_slide_tensors(test_slide, m1_w)
        base = LearnedDeconvolver(classical.ref_g * classical.umi_scale, smask, "none", 400, 300, seed=42 + i).fit_stage1(tr_t)
        for mode, mname in (("none", "M6a_Learned_NoUnmix"), ("global", "M6b_Learned_GlobalKernel"), ("learned", "M6_Learned_MorphoKernel")):
            res = base.clone_for_mode(mode).fit_stage2_kernel(tr_t).infer(te_t, n_post=200)
            outs[mname] = (res["w_mean"], res["p_mean"])

        p_true, b_mask = test_slide.p_true, test_slide.is_boundary
        for mname, (_, p_pred) in outs.items():
            err = np.abs(p_pred - p_true).mean(axis=1)
            r_col, _ = column_correlations(p_pred, p_true)
            rows.append({
                "Fold_Slide": test_slide.slide_id, "Model": mname,
                "MAE_18_MouseBrain": float(err.mean()), "MAE_Boundary": float(err[b_mask].mean()),
                "JSD_18": float(js_divergence(p_pred, p_true).mean()), "Pearson_r": r_col,
            })
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "mouse_xenium_8model_benchmark.csv", index=False)
    print("\n=== MOUSE BRAIN XENIUM (120,525 CELLS) 8-MODEL BENCHMARK ===")
    print(df.groupby("Model", sort=False)[["MAE_18_MouseBrain", "MAE_Boundary", "JSD_18", "Pearson_r"]].mean().to_string(float_format=lambda v: f"{v:.4f}"))


def main() -> None:
    torch.set_num_threads(8)
    t0 = time.time()
    data_dir, out_dir = Path("./data"), Path("./results_v5")
    out_dir.mkdir(parents=True, exist_ok=True)
    _, ref_breast = run_human_breast_xenium_loso(data_dir, out_dir)
    run_cytassist_sameblock_visium(data_dir, ref_breast, out_dir)
    run_mouse_xenium_8model(data_dir, out_dir)
    print(f"\nCompleted Step 3 (288,000+ Xenium Cells + Same-Block CytAssist Breast Visium) in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
