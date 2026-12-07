"""End-to-end round-trip tests for real 10x Visium Space Ranger & AnnData (.h5ad) I/O + Vision."""

from __future__ import annotations

import json
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
from PIL import Image
from scipy import sparse

from morpho_deconv.classical import MorphoBayesianDeconvolver
from morpho_deconv.graphs import build_spatial_graphs, fit_project_pca
from morpho_deconv.io import (
    align_slide_and_reference,
    load_anndata,
    load_reference_signatures,
    load_visium_spaceranger,
)
from morpho_deconv.learned import LearnedDeconvolver, build_slide_tensors


def _write_mock_spaceranger(root: Path, n_tissue: int = 36, n_off: int = 12, n_genes: int = 40) -> tuple[Path, Path]:
    """Creates a realistic 10x Space Ranger directory + CSV reference signature matrix."""
    outs = root / "outs"
    sp = outs / "spatial"
    sp.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)

    # 1. Synthetic H&E image (400 x 400 RGB) with eosinophilic tissue + hematoxylin nuclei
    img = np.full((400, 400, 3), [238, 212, 224], dtype=np.uint8)
    for _ in range(180):
        x, y = int(rng.integers(20, 380)), int(rng.integers(20, 380))
        img[y - 3 : y + 3, x - 3 : x + 3] = [55, 35, 118]
    Image.fromarray(img).save(sp / "tissue_hires_image.png")

    sf = {"spot_diameter_fullres": 55.0, "tissue_hires_scalef": 0.5, "tissue_lowres_scalef": 0.2}
    (sp / "scalefactors_json.json").write_text(json.dumps(sf), encoding="utf-8")

    # 2. Positions: 6x6 tissue spots inside, plus peripheral off-tissue glass spots
    rows = []
    barcodes = []
    idx = 0
    for r in range(6):
        for c in range(6):
            bc = f"BARCODE_{idx:04d}-1"
            barcodes.append(bc)
            rows.append([bc, 1, r, c, 200.0 + r * 80.0, 200.0 + c * 80.0])
            idx += 1
    for k in range(n_off):
        bc = f"BARCODE_{idx:04d}-1"
        barcodes.append(bc)
        rows.append([bc, 0, -1, k, 120.0, 200.0 + (k % 6) * 80.0])
        idx += 1
    pd.DataFrame(
        rows,
        columns=["barcode", "in_tissue", "array_row", "array_col", "pxl_row_in_fullres", "pxl_col_in_fullres"],
    ).to_csv(sp / "tissue_positions.csv", index=False)

    # 3. 10x HDF5 raw_feature_bc_matrix.h5 (CSC: n_genes x n_barcodes)
    n_bc = n_tissue + n_off
    genes = [f"Gene_{g:03d}" for g in range(n_genes)]
    counts_t = rng.poisson(12.0, size=(n_tissue, n_genes))
    counts_o = rng.poisson(1.5, size=(n_off, n_genes))
    counts_all = np.vstack([counts_t, counts_o])
    mat_csc = sparse.csc_matrix(counts_all.T.astype(np.int32))  # genes x barcodes

    with h5py.File(outs / "raw_feature_bc_matrix.h5", "w") as f:
        grp = f.create_group("matrix")
        grp.create_dataset("data", data=mat_csc.data)
        grp.create_dataset("indices", data=mat_csc.indices)
        grp.create_dataset("indptr", data=mat_csc.indptr)
        grp.create_dataset("shape", data=np.array(mat_csc.shape, dtype=np.int64))
        grp.create_dataset("barcodes", data=np.array(barcodes, dtype="S"))
        fg = grp.create_group("features")
        fg.create_dataset("name", data=np.array(genes, dtype="S"))

    # 4. Reference CSV (5 cell types x 40 genes)
    cts = ["Ctx_L2_3_IT", "Inh_Pvalb", "Astro_Homeostatic", "Microglia_DAM_Stage1", "Endothelial"]
    ref = pd.DataFrame(rng.gamma(1.5, 1.0, size=(len(cts), n_genes)), index=cts, columns=genes)
    ref_path = root / "reference.csv"
    ref.to_csv(ref_path)
    return outs, ref_path


def test_spaceranger_loader_and_deconvolution_roundtrip(tmp_path: Path):
    outs, ref_path = _write_mock_spaceranger(tmp_path)
    slide = load_visium_spaceranger(outs, slide_id="Mock_Visium", genotype="5xFAD")
    assert slide.coords.shape == (36, 2)
    assert slide.off_coords is not None and slide.off_coords.shape[0] > 0
    assert slide.plip_raw.shape == (36, 64)
    assert slide.strata.shape == (36, 3)

    ref_df, smask = load_reference_signatures(ref_path)
    slide, ref_mat, cell_types, smask, shared = align_slide_and_reference(slide, ref_df, stratum_mask=smask, max_genes=30)
    assert len(shared) == 30
    assert ref_mat.shape == (5, 30)

    fit_project_pca([slide], None, k=8)
    build_spatial_graphs(slide)
    classical = MorphoBayesianDeconvolver(ref_mat, stratum_mask=smask)
    classical.fit_training_priors([slide])
    st = build_slide_tensors(slide, classical.train_anchor_w[0])
    dec = LearnedDeconvolver(classical.ref_g * classical.umi_scale, smask, mode="learned", train_iters=30, test_iters=25, seed=0, device="cpu").fit([st])
    res = dec.infer(st, n_post=60)

    assert res["p_mean"].shape == (36, 5)
    np.testing.assert_allclose(res["p_mean"].sum(axis=1), 1.0, atol=1e-5)
    assert np.all((res["p_lo"] >= 0.0) & (res["p_lo"] <= res["p_hi"]) & (res["p_hi"] <= 1.0))


def test_anndata_loader_roundtrip(tmp_path: Path):
    rng = np.random.default_rng(13)
    n_obs, n_vars = 40, 35
    coords = np.column_stack([np.repeat(np.arange(5), 8) * 100.0, np.tile(np.arange(8), 5) * 100.0])
    in_tissue = np.array([1] * 32 + [0] * 8)
    obs = pd.DataFrame(
        {
            "in_tissue": in_tissue,
            "cell_count": rng.uniform(5.0, 15.0, size=n_obs),
            "s_neur": np.full(n_obs, 0.5),
            "s_glia": np.full(n_obs, 0.4),
            "s_vasc": np.full(n_obs, 0.1),
        },
        index=[f"spot_{i}" for i in range(n_obs)],
    )
    var = pd.DataFrame(index=[f"G{g}" for g in range(n_vars)])
    adata = ad.AnnData(X=rng.poisson(8.0, size=(n_obs, n_vars)).astype(np.float32), obs=obs, var=var)
    adata.obsm["spatial"] = coords
    adata.obsm["plip"] = rng.normal(size=(n_obs, 32))
    h5ad_path = tmp_path / "mock.h5ad"
    adata.write_h5ad(h5ad_path)

    slide = load_anndata(
        h5ad_path,
        n_tilde_col="cell_count",
        strata_cols=("s_neur", "s_glia", "s_vasc"),
        plip_obsm_key="plip",
    )
    assert slide.coords.shape == (32, 2)
    assert slide.off_coords is not None and slide.off_coords.shape[0] > 0
    assert slide.plip_raw.shape == (32, 32)


def test_sparse_h5ad_reference_and_string_in_tissue(tmp_path: Path):
    """Verifies memory-safe sparse .h5ad reference loading (ignoring NaN labels & duplicate genes) and string in_tissue."""
    rng = np.random.default_rng(29)
    x_sp = sparse.csr_matrix(rng.poisson(3.0, size=(30, 12)).astype(np.float32))
    labels = ["Ctx_L2_3_IT"] * 12 + ["Oligo"] * 12 + [np.nan] * 6
    obs_ref = pd.DataFrame({"subclass_label": pd.Categorical(labels)}, index=[f"cell_{i}" for i in range(30)])
    # Include a duplicate gene name ("G0") to verify deduplication keeps highest-total column
    g_names = ["G0", "G0"] + [f"G{i}" for i in range(1, 11)]
    adata_ref = ad.AnnData(X=x_sp, obs=obs_ref)
    adata_ref.var_names = g_names
    ref_h5ad = tmp_path / "ref_sn.h5ad"
    adata_ref.write_h5ad(ref_h5ad)

    ref_df, smask = load_reference_signatures(ref_h5ad, cell_type_col="subclass_label")
    assert list(ref_df.index) == ["Ctx_L2_3_IT", "Oligo"]
    assert "nan" not in ref_df.index
    assert ref_df.shape == (2, 11)
    assert smask.shape == (3, 2)

    # String Categorical `in_tissue` in Scanpy Visium .h5ad
    coords = np.column_stack([np.repeat(np.arange(4), 5) * 100.0, np.tile(np.arange(5), 4) * 100.0])
    obs_sp = pd.DataFrame({"in_tissue": pd.Categorical(["1"] * 15 + ["0"] * 5)}, index=[f"s_{i}" for i in range(20)])
    adata_sp = ad.AnnData(X=rng.poisson(5.0, size=(20, 11)).astype(np.float32), obs=obs_sp, var=pd.DataFrame(index=list(ref_df.columns)))
    adata_sp.obsm["spatial"] = coords
    sp_h5ad = tmp_path / "sp_str.h5ad"
    adata_sp.write_h5ad(sp_h5ad)

    slide = load_anndata(sp_h5ad)
    assert slide.coords.shape == (15, 2)
    assert slide.off_coords is not None and slide.off_coords.shape[0] > 0
