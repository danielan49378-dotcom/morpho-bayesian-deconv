"""Real-data loaders for 10x Visium Space Ranger outputs, AnnData (.h5ad), and scRNA-seq references."""

from __future__ import annotations

import json
from pathlib import Path
import warnings

import anndata as ad
import h5py
import numpy as np
import pandas as pd
from PIL import Image
from scipy import sparse, spatial

from morpho_deconv.types import SpatialSlide, build_stratum_mask
from morpho_deconv.vision import OpenCVVisionExtractor


VISIUM_SPOT_DIAMETER_UM = 55.0


def _read_10x_h5(h5_path: Path) -> tuple[sparse.csr_matrix, list[str], list[str]]:
    """Reads a 10x Genomics feature-barcode HDF5 matrix into (spots x genes CSR, barcodes, genes)."""
    with h5py.File(h5_path, "r") as f:
        if "matrix" not in f:
            raise ValueError(f"Expected 'matrix' group in 10x h5 file: {h5_path}")
        grp = f["matrix"]
        data = grp["data"][:]
        indices = grp["indices"][:]
        indptr = grp["indptr"][:]
        shape = tuple(int(v) for v in grp["shape"][:])  # (n_genes, n_barcodes)
        barcodes = [b.decode("utf-8") if isinstance(b, bytes) else str(b) for b in grp["barcodes"][:]]
        feat_grp = grp["features"]
        key = "name" if "name" in feat_grp else "id"
        genes = [g.decode("utf-8") if isinstance(g, bytes) else str(g) for g in feat_grp[key][:]]
    # 10x stores CSC (genes x barcodes); transpose -> CSR (barcodes x genes)
    mat_csc = sparse.csc_matrix((data, indices, indptr), shape=shape)
    return mat_csc.T.tocsr(), barcodes, genes


def _deduplicate_genes(mat: sparse.csr_matrix, genes: list[str]) -> tuple[sparse.csr_matrix, list[str]]:
    """Resolves duplicate gene symbols by keeping the highest-total-count column."""
    seen: dict[str, int] = {}
    totals = np.asarray(mat.sum(axis=0)).ravel()
    for idx, g in enumerate(genes):
        if g not in seen or totals[idx] > totals[seen[g]]:
            seen[g] = idx
    keep_idx = sorted(seen.values())
    return mat[:, keep_idx], [genes[i] for i in keep_idx]


def _read_tissue_positions(spatial_dir: Path) -> pd.DataFrame:
    """Reads Space Ranger v2 (`tissue_positions.csv`) or v1 (`tissue_positions_list.csv`)."""
    v2 = spatial_dir / "tissue_positions.csv"
    v1 = spatial_dir / "tissue_positions_list.csv"
    cols = ["barcode", "in_tissue", "array_row", "array_col", "pxl_row_in_fullres", "pxl_col_in_fullres"]
    if v2.exists():
        df = pd.read_csv(v2)
        if "barcode" not in df.columns:
            df = pd.read_csv(v2, header=None, names=cols)
    elif v1.exists():
        df = pd.read_csv(v1, header=None, names=cols)
    else:
        raise FileNotFoundError(f"Could not find tissue_positions(.csv|_list.csv) in {spatial_dir}")
    return df.set_index("barcode")


def load_reference_signatures(
    ref_path: str | Path,
    cell_type_col: str = "cell_type",
    orient: str = "auto",
) -> tuple[pd.DataFrame, np.ndarray]:
    """Loads a cell-type-by-gene reference signature matrix from CSV/TSV or scRNA-seq `.h5ad`.

    Returns:
        (ref_df [cell_types x genes], stratum_mask [3 x cell_types])
    """
    path = Path(ref_path)
    if path.suffix.lower() == ".h5ad":
        adata = ad.read_h5ad(path)
        if cell_type_col not in adata.obs.columns:
            raise KeyError(f"Column '{cell_type_col}' not found in reference adata.obs")
        x = adata.X.toarray() if sparse.issparse(adata.X) else np.asarray(adata.X, dtype=np.float64)
        df = pd.DataFrame(x, columns=adata.var_names.astype(str))
        df[cell_type_col] = adata.obs[cell_type_col].astype(str).values
        ref_df = df.groupby(cell_type_col).mean()
    else:
        sep = "\t" if path.suffix.lower() in (".tsv", ".txt") else ","
        ref_df = pd.read_csv(path, sep=sep, index_col=0)
        if orient == "genes_by_types" or (orient == "auto" and ref_df.shape[0] > ref_df.shape[1] * 2):
            ref_df = ref_df.T
    ref_df = ref_df.astype(np.float64).clip(lower=0.0)
    ref_df = ref_df.loc[:, ~ref_df.columns.duplicated()]
    stratum_mask = build_stratum_mask(list(ref_df.index.astype(str)))
    return ref_df, stratum_mask


def align_slide_and_reference(
    slide: SpatialSlide,
    ref_df: pd.DataFrame,
    stratum_mask: np.ndarray | None = None,
    max_genes: int | None = None,
) -> tuple[SpatialSlide, np.ndarray, list[str], np.ndarray, list[str]]:
    """Aligns a SpatialSlide's count matrices and a reference DataFrame on their shared genes.

    When `max_genes` is provided and fewer than the shared gene count, selects the most
    cell-type-informative reference marker genes (highest cross-cell-type dispersion).
    """
    if slide.gene_names is None:
        raise ValueError("SpatialSlide.gene_names must be populated to align with a reference.")

    slide_gene_idx = {g: i for i, g in enumerate(slide.gene_names)}
    shared = [g for g in ref_df.columns.astype(str) if g in slide_gene_idx]
    if not shared:
        # Case-insensitive fallback (e.g., mouse vs. human symbol capitalization)
        lower_map = {g.lower(): g for g in slide.gene_names}
        pairs = [(g, lower_map[g.lower()]) for g in ref_df.columns.astype(str) if g.lower() in lower_map]
        if not pairs:
            raise ValueError("Zero overlapping genes between slide and reference signatures.")
        ref_cols = [p[0] for p in pairs]
        slide_cols = [p[1] for p in pairs]
        ref_sub = ref_df[ref_cols].copy()
        ref_sub.columns = slide_cols
        shared = slide_cols
    else:
        ref_sub = ref_df[shared].copy()

    # Drop all-zero genes in either slide or reference
    s_idx = np.array([slide_gene_idx[g] for g in shared], dtype=np.int64)
    c_sub = slide.counts[:, s_idx]
    r_mat = ref_sub.to_numpy(dtype=np.float64)
    nonzero = (c_sub.sum(axis=0) > 0) & (r_mat.sum(axis=0) > 0)
    shared = [g for g, keep in zip(shared, nonzero) if keep]
    s_idx = s_idx[nonzero]
    r_mat = r_mat[:, nonzero]
    c_sub = c_sub[:, nonzero]

    if max_genes is not None and len(shared) > max_genes:
        # Select genes with highest between-cell-type coefficient of variation (marker specificity)
        g_mean = np.maximum(r_mat.mean(axis=0), 1e-6)
        score = r_mat.std(axis=0) / g_mean
        top_idx = np.sort(np.argsort(score)[::-1][:max_genes])
        shared = [shared[i] for i in top_idx]
        s_idx = s_idx[top_idx]
        r_mat = r_mat[:, top_idx]
        c_sub = c_sub[:, top_idx]

    off_sub = slide.off_counts[:, s_idx] if slide.off_counts is not None and slide.off_counts.size else (
        np.zeros((0, len(shared)), dtype=np.float64) if slide.off_counts is not None else None
    )
    cell_types = list(ref_df.index.astype(str))
    smask = stratum_mask if stratum_mask is not None else build_stratum_mask(cell_types)

    aligned = SpatialSlide(
        slide_id=slide.slide_id,
        genotype=slide.genotype,
        coords=slide.coords.copy(),
        counts=c_sub.astype(np.float64),
        n_tilde=slide.n_tilde.copy(),
        strata=slide.strata.copy(),
        plip_raw=slide.plip_raw.copy(),
        regions=slide.regions,
        is_boundary=slide.is_boundary,
        pig_score=slide.pig_score,
        he_feats=slide.he_feats.copy() if slide.he_feats is not None else None,
        off_coords=slide.off_coords.copy() if slide.off_coords is not None else None,
        off_counts=off_sub.astype(np.float64) if off_sub is not None else None,
        gene_names=shared,
        barcodes=slide.barcodes,
    )
    return aligned, r_mat, cell_types, smask, shared


def _select_peripheral_glass_spots(
    tissue_coords: np.ndarray, off_coords: np.ndarray, max_dist_factor: float = 3.0
) -> np.ndarray:
    """Returns boolean mask of off-tissue glass spots within `max_dist_factor` pitches of tissue."""
    if off_coords.shape[0] == 0 or tissue_coords.shape[0] < 2:
        return np.zeros(off_coords.shape[0], dtype=bool)
    d_t, _ = spatial.cKDTree(tissue_coords).query(tissue_coords, k=2)
    pitch = max(float(np.median(d_t[:, 1])), 1e-3)
    d_off, _ = spatial.cKDTree(tissue_coords).query(off_coords, k=1)
    return d_off <= (max_dist_factor * pitch)


def load_visium_spaceranger(
    outs_dir: str | Path,
    slide_id: str | None = None,
    genotype: str = "unknown",
    use_raw_for_glass: bool = True,
    prefer_hires: bool = True,
) -> SpatialSlide:
    """Loads a 10x Visium Space Ranger `outs/` directory into a `SpatialSlide`.

    Automatically ingests physical off-tissue glass capture spots (`in_tissue == 0`) when
    `raw_feature_bc_matrix.h5` is present, and extracts nuclear counts, 3-stratum fractions,
    and 64-d H&E embeddings using the CPU `OpenCVVisionExtractor`.
    """
    outs = Path(outs_dir)
    raw_h5 = outs / "raw_feature_bc_matrix.h5"
    filt_h5 = outs / "filtered_feature_bc_matrix.h5"
    h5_path = raw_h5 if (use_raw_for_glass and raw_h5.exists()) else filt_h5
    if not h5_path.exists():
        raise FileNotFoundError(f"Expected raw_ or filtered_feature_bc_matrix.h5 in {outs}")

    mat, barcodes, genes = _read_10x_h5(h5_path)
    mat, genes = _deduplicate_genes(mat, genes)

    spatial_dir = outs / "spatial"
    pos_df = _read_tissue_positions(spatial_dir)
    bc_keep = [b for b in barcodes if b in pos_df.index]
    bc_to_row = {b: i for i, b in enumerate(barcodes)}
    row_idx = [bc_to_row[b] for b in bc_keep]
    mat = mat[row_idx, :]
    pos = pos_df.loc[bc_keep]

    sf_path = spatial_dir / "scalefactors_json.json"
    with open(sf_path, "r", encoding="utf-8") as fh:
        sf = json.load(fh)
    spot_diam_fullres = float(sf.get("spot_diameter_fullres", 80.0))
    um_per_fullres_px = VISIUM_SPOT_DIAMETER_UM / max(spot_diam_fullres, 1e-6)

    hires_img = spatial_dir / "tissue_hires_image.png"
    lowres_img = spatial_dir / "tissue_lowres_image.png"
    if prefer_hires and hires_img.exists():
        img_path, img_scalef = hires_img, float(sf.get("tissue_hires_scalef", 1.0))
    elif lowres_img.exists():
        img_path, img_scalef = lowres_img, float(sf.get("tissue_lowres_scalef", 1.0))
    else:
        img_path, img_scalef = None, 1.0

    # Full-res pixel coordinates (x = col, y = row) -> microns
    xy_full = np.column_stack([pos["pxl_col_in_fullres"].to_numpy(float), pos["pxl_row_in_fullres"].to_numpy(float)])
    coords_um = xy_full * um_per_fullres_px
    in_tissue = pos["in_tissue"].to_numpy(int) == 1

    t_idx = np.where(in_tissue)[0]
    o_idx = np.where(~in_tissue)[0]
    coords_t = coords_um[t_idx]
    counts_t = mat[t_idx, :].toarray().astype(np.float64)
    barcodes_t = [bc_keep[i] for i in t_idx]

    if o_idx.size > 0:
        off_c_all = coords_um[o_idx]
        near_mask = _select_peripheral_glass_spots(coords_t, off_c_all, max_dist_factor=3.0)
        o_keep = o_idx[near_mask]
        off_coords = coords_um[o_keep]
        off_counts = mat[o_keep, :].toarray().astype(np.float64)
    else:
        off_coords = np.zeros((0, 2), dtype=np.float64)
        off_counts = np.zeros((0, len(genes)), dtype=np.float64)

    if img_path is not None:
        image_rgb = np.asarray(Image.open(img_path).convert("RGB"))
        xy_img = xy_full[t_idx] * img_scalef
        spot_r_px = 0.5 * spot_diam_fullres * img_scalef
        um_per_img_px = um_per_fullres_px / max(img_scalef, 1e-6)
        vis = OpenCVVisionExtractor().extract_slide(image_rgb, xy_img, spot_r_px, um_per_px=um_per_img_px)
        n_tilde, strata, he_feats, plip_raw = vis.n_tilde, vis.strata, vis.he_feats, vis.plip_raw
    else:
        warnings.warn(f"No H&E image found in {spatial_dir}; using uniform cytology/embedding fallback.")
        n_s = coords_t.shape[0]
        n_tilde = np.full(n_s, 10.0, dtype=np.float64)
        strata = np.tile(np.array([0.45, 0.45, 0.10]), (n_s, 1))
        he_feats = np.zeros((n_s, 8), dtype=np.float64)
        plip_raw = np.log1p(counts_t[:, : min(64, counts_t.shape[1])])

    return SpatialSlide(
        slide_id=slide_id or outs.name,
        genotype=genotype,
        coords=coords_t,
        counts=counts_t,
        n_tilde=n_tilde,
        strata=strata,
        plip_raw=plip_raw,
        he_feats=he_feats,
        off_coords=off_coords,
        off_counts=off_counts,
        gene_names=genes,
        barcodes=barcodes_t,
    )


def load_anndata(
    h5ad_path: str | Path,
    slide_id: str | None = None,
    genotype: str = "unknown",
    library_id: str | None = None,
    counts_layer: str | None = None,
    n_tilde_col: str | None = None,
    strata_cols: tuple[str, str, str] | None = None,
    plip_obsm_key: str | None = None,
) -> SpatialSlide:
    """Loads a Scanpy/Squidpy Visium `.h5ad` file into a `SpatialSlide`.

    Supports both precomputed morphology columns in `.obs` / `.obsm` and on-the-fly H&E
    feature extraction from `adata.uns['spatial'][library_id]['images']['hires']`.
    """
    path = Path(h5ad_path)
    adata = ad.read_h5ad(path)

    if counts_layer is not None:
        mat = adata.layers[counts_layer]
    else:
        mat = adata.X
    if sparse.issparse(mat):
        mat = mat.tocsr()
    else:
        mat = sparse.csr_matrix(np.asarray(mat, dtype=np.float64))

    genes = list(adata.var_names.astype(str))
    mat, genes = _deduplicate_genes(mat, genes)

    if "spatial" not in adata.obsm:
        raise KeyError("Expected spatial coordinates in adata.obsm['spatial']")
    xy_full = np.asarray(adata.obsm["spatial"], dtype=np.float64)

    # Resolve scalefactors and embedded H&E image if available
    img_rgb, img_scalef, spot_diam_fullres = None, 1.0, 80.0
    if "spatial" in adata.uns and isinstance(adata.uns["spatial"], dict) and adata.uns["spatial"]:
        lib_key = library_id or next(iter(adata.uns["spatial"].keys()))
        sp_meta = adata.uns["spatial"][lib_key]
        sf = sp_meta.get("scalefactors", {})
        spot_diam_fullres = float(sf.get("spot_diameter_fullres", 80.0))
        imgs = sp_meta.get("images", {})
        if "hires" in imgs:
            raw_img = np.asarray(imgs["hires"])
            img_rgb = (raw_img * 255).clip(0, 255).astype(np.uint8) if raw_img.dtype.kind == "f" else raw_img.astype(np.uint8)
            img_scalef = float(sf.get("tissue_hires_scalef", 1.0))
        elif "lowres" in imgs:
            raw_img = np.asarray(imgs["lowres"])
            img_rgb = (raw_img * 255).clip(0, 255).astype(np.uint8) if raw_img.dtype.kind == "f" else raw_img.astype(np.uint8)
            img_scalef = float(sf.get("tissue_lowres_scalef", 1.0))

    um_per_fullres_px = VISIUM_SPOT_DIAMETER_UM / max(spot_diam_fullres, 1e-6)
    coords_um = xy_full * um_per_fullres_px

    if "in_tissue" in adata.obs.columns:
        in_tissue = adata.obs["in_tissue"].to_numpy(int) == 1
    else:
        in_tissue = np.ones(adata.n_obs, dtype=bool)

    t_idx = np.where(in_tissue)[0]
    o_idx = np.where(~in_tissue)[0]
    coords_t = coords_um[t_idx]
    counts_t = mat[t_idx, :].toarray().astype(np.float64)
    barcodes_t = [str(adata.obs_names[i]) for i in t_idx]

    if o_idx.size > 0:
        off_c_all = coords_um[o_idx]
        near_mask = _select_peripheral_glass_spots(coords_t, off_c_all, max_dist_factor=3.0)
        o_keep = o_idx[near_mask]
        off_coords = coords_um[o_keep]
        off_counts = mat[o_keep, :].toarray().astype(np.float64)
    else:
        off_coords = np.zeros((0, 2), dtype=np.float64)
        off_counts = np.zeros((0, len(genes)), dtype=np.float64)

    # Extract vision features from embedded H&E image if present
    vis = None
    if img_rgb is not None:
        xy_img = xy_full[t_idx] * img_scalef
        spot_r_px = 0.5 * spot_diam_fullres * img_scalef
        um_per_img_px = um_per_fullres_px / max(img_scalef, 1e-6)
        vis = OpenCVVisionExtractor().extract_slide(img_rgb, xy_img, spot_r_px, um_per_px=um_per_img_px)

    n_s = coords_t.shape[0]
    if n_tilde_col and n_tilde_col in adata.obs.columns:
        n_tilde = np.maximum(adata.obs[n_tilde_col].to_numpy(float)[t_idx], 0.5)
    elif vis is not None:
        n_tilde = vis.n_tilde
    else:
        n_tilde = np.full(n_s, 10.0, dtype=np.float64)

    if strata_cols and all(c in adata.obs.columns for c in strata_cols):
        strata = adata.obs[list(strata_cols)].to_numpy(float)[t_idx]
        strata = np.clip(strata, 1e-4, 1.0)
        strata /= strata.sum(axis=1, keepdims=True)
    elif vis is not None:
        strata = vis.strata
    else:
        strata = np.tile(np.array([0.45, 0.45, 0.10]), (n_s, 1))

    if plip_obsm_key and plip_obsm_key in adata.obsm:
        plip_raw = np.asarray(adata.obsm[plip_obsm_key], dtype=np.float64)[t_idx]
    elif vis is not None:
        plip_raw = vis.plip_raw
    else:
        plip_raw = np.log1p(counts_t[:, : min(64, counts_t.shape[1])])

    he_feats = vis.he_feats if vis is not None else np.zeros((n_s, 8), dtype=np.float64)

    return SpatialSlide(
        slide_id=slide_id or path.stem,
        genotype=genotype,
        coords=coords_t,
        counts=counts_t,
        n_tilde=n_tilde,
        strata=strata,
        plip_raw=plip_raw,
        he_feats=he_feats,
        off_coords=off_coords,
        off_counts=off_counts,
        gene_names=genes,
        barcodes=barcodes_t,
    )
