"""Loaders for 10x Visium Space Ranger directories, AnnData (.h5ad), and scRNA-seq references."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
import warnings

import anndata as ad
import h5py
import numpy as np
import pandas as pd
from PIL import Image
from scipy import io as sp_io, sparse, spatial

from morpho_deconv.types import SpatialSlide, build_stratum_mask
from morpho_deconv.vision import OpenCVVisionExtractor

VISIUM_SPOT_DIAMETER_UM = 55.0


def _read_10x_h5(h5_path: Path) -> tuple[sparse.csr_matrix, list[str], list[str]]:
    with h5py.File(h5_path, "r") as f:
        grp = f["matrix"]
        shape = tuple(int(v) for v in grp["shape"][:])
        barcodes = [b.decode() if isinstance(b, bytes) else str(b) for b in grp["barcodes"][:]]
        feat = grp["features"]
        key = "name" if "name" in feat else "id"
        genes = [g.decode() if isinstance(g, bytes) else str(g) for g in feat[key][:]]
        mat = sparse.csc_matrix((grp["data"][:], grp["indices"][:], grp["indptr"][:]), shape=shape)
    return mat.T.tocsr(), barcodes, genes


def _read_10x_mtx_dir(mtx_dir: Path) -> tuple[sparse.csr_matrix, list[str], list[str]]:
    mtx_file = mtx_dir / "matrix.mtx.gz" if (mtx_dir / "matrix.mtx.gz").exists() else mtx_dir / "matrix.mtx"
    bc_file = mtx_dir / "barcodes.tsv.gz" if (mtx_dir / "barcodes.tsv.gz").exists() else mtx_dir / "barcodes.tsv"
    ft_file = next((mtx_dir / n for n in ("features.tsv.gz", "features.tsv", "genes.tsv.gz", "genes.tsv") if (mtx_dir / n).exists()))
    opener = lambda p: gzip.open(p, "rt", encoding="utf-8") if p.suffix == ".gz" else open(p, "r", encoding="utf-8")
    with opener(bc_file) as f:
        barcodes = [line.strip() for line in f if line.strip()]
    with opener(ft_file) as f:
        rows = [line.rstrip("\n").split("\t") for line in f if line.strip()]
        genes = [r[1] if len(r) >= 2 else r[0] for r in rows]
    if mtx_file.suffix == ".gz":
        with gzip.open(mtx_file, "rb") as f:
            mat = sp_io.mmread(f).T.tocsr()
    else:
        mat = sp_io.mmread(str(mtx_file)).T.tocsr()
    return mat, barcodes, genes


def _deduplicate_genes(mat: sparse.csr_matrix, genes: list[str]) -> tuple[sparse.csr_matrix, list[str]]:
    seen: dict[str, int] = {}
    totals = np.asarray(mat.sum(axis=0)).ravel()
    for idx, g in enumerate(genes):
        if g not in seen or totals[idx] > totals[seen[g]]:
            seen[g] = idx
    keep = sorted(seen.values())
    return mat[:, keep], [genes[i] for i in keep]


def _read_tissue_positions(spatial_dir: Path) -> pd.DataFrame:
    cols = ["barcode", "in_tissue", "array_row", "array_col", "pxl_row_in_fullres", "pxl_col_in_fullres"]
    v2, v1 = spatial_dir / "tissue_positions.csv", spatial_dir / "tissue_positions_list.csv"
    if v2.exists():
        df = pd.read_csv(v2)
        if "barcode" not in df.columns:
            df = pd.read_csv(v2, header=None, names=cols)
    elif v1.exists():
        df = pd.read_csv(v1, header=None, names=cols)
    else:
        raise FileNotFoundError(f"Missing tissue_positions(.csv|_list.csv) in {spatial_dir}")
    df = df.set_index("barcode")
    return df[~df.index.duplicated(keep="first")]


def _parse_in_tissue(series: pd.Series) -> np.ndarray:
    """Robustly parses Space Ranger / Scanpy `in_tissue` across int, float, bool, Categorical, and Pandas 3 StringDtype."""
    if pd.api.types.is_bool_dtype(series):
        return series.to_numpy(dtype=bool)
    num = pd.to_numeric(series.astype(str).str.strip().replace({"True": "1", "true": "1", "False": "0", "false": "0"}), errors="coerce")
    return num.fillna(0).to_numpy(dtype=np.int64) == 1


def _select_peripheral_glass_spots(tissue_coords: np.ndarray, off_coords: np.ndarray, max_dist_factor: float = 3.0) -> np.ndarray:
    if off_coords.shape[0] == 0 or tissue_coords.shape[0] < 2:
        return np.zeros(off_coords.shape[0], dtype=bool)
    d_t, _ = spatial.cKDTree(tissue_coords).query(tissue_coords, k=2)
    pitch = max(float(np.median(d_t[:, 1])), 1e-3)
    d_off, _ = spatial.cKDTree(tissue_coords).query(off_coords, k=1)
    return d_off <= (max_dist_factor * pitch)


def _assemble_slide(
    slide_id: str,
    genotype: str,
    mat: sparse.csr_matrix,
    genes: list[str],
    barcodes: list[str],
    xy_full: np.ndarray,
    in_tissue: np.ndarray,
    spot_diam_fullres: float,
    img_rgb: np.ndarray | None,
    img_scalef: float,
    n_tilde_override: np.ndarray | None = None,
    strata_override: np.ndarray | None = None,
    plip_override: np.ndarray | None = None,
) -> SpatialSlide:
    um_per_px = VISIUM_SPOT_DIAMETER_UM / max(spot_diam_fullres, 1e-6)
    coords_um = xy_full * um_per_px
    t_idx, o_idx = np.where(in_tissue)[0], np.where(~in_tissue)[0]
    if t_idx.size == 0:
        raise ValueError(f"Slide '{slide_id}' contains zero in-tissue spots.")
    coords_t = coords_um[t_idx]
    counts_t = mat[t_idx, :].toarray().astype(np.float64)
    barcodes_t = [barcodes[i] for i in t_idx]

    if o_idx.size > 0:
        o_keep = o_idx[_select_peripheral_glass_spots(coords_t, coords_um[o_idx])]
        off_coords, off_counts = coords_um[o_keep], mat[o_keep, :].toarray().astype(np.float64)
    else:
        off_coords, off_counts = np.zeros((0, 2)), np.zeros((0, len(genes)))

    vis = None
    if img_rgb is not None:
        vis = OpenCVVisionExtractor().extract_slide(
            img_rgb, xy_full[t_idx] * img_scalef, 0.5 * spot_diam_fullres * img_scalef, um_per_px / max(img_scalef, 1e-6)
        )
    elif n_tilde_override is None and strata_override is None and plip_override is None:
        warnings.warn(f"No H&E image found for {slide_id}; using uniform cytology fallback.")

    n_s = coords_t.shape[0]
    n_tilde = n_tilde_override if n_tilde_override is not None else (vis.n_tilde if vis is not None else np.full(n_s, 10.0))
    strata = strata_override if strata_override is not None else (vis.strata if vis is not None else np.tile([0.45, 0.45, 0.10], (n_s, 1)))
    if plip_override is not None:
        plip_raw = plip_override
    elif vis is not None:
        plip_raw = vis.plip_raw
    else:
        top_g = np.argsort(counts_t.var(axis=0))[::-1][: min(64, counts_t.shape[1])]
        plip_raw = np.log1p(counts_t[:, np.sort(top_g)])
    he_feats = vis.he_feats if vis is not None else np.zeros((n_s, 12))
    porosity = vis.porosity if vis is not None else np.full(n_s, 0.50)
    hem_od = vis.hem_od if vis is not None else np.full(n_s, 0.20)
    eosin_od = vis.eosin_od if vis is not None else np.full(n_s, 0.20)
    st_arr = vis.structure_tensor if vis is not None else np.zeros((n_s, 3))

    return SpatialSlide(
        slide_id=slide_id, genotype=genotype, coords=coords_t, counts=counts_t,
        n_tilde=n_tilde, strata=strata, plip_raw=plip_raw, he_feats=he_feats,
        porosity=porosity, hem_od=hem_od, eosin_od=eosin_od, structure_tensor=st_arr,
        off_coords=off_coords, off_counts=off_counts, gene_names=genes, barcodes=barcodes_t,
    )


def load_reference_signatures(ref_path: str | Path, cell_type_col: str = "cell_type", orient: str = "auto") -> tuple[pd.DataFrame, np.ndarray]:
    """Loads (cell_types x genes) reference signatures from CSV/TSV or scRNA-seq .h5ad."""
    path = Path(ref_path)
    if path.suffix.lower() == ".h5ad":
        adata = ad.read_h5ad(path)
        if cell_type_col not in adata.obs.columns:
            raise KeyError(f"Column '{cell_type_col}' not found in reference adata.obs")
        valid = adata.obs[cell_type_col].notna().to_numpy(dtype=bool)
        if not np.any(valid):
            raise ValueError(f"Column '{cell_type_col}' contains no non-null cell-type labels")
        labels = adata.obs[cell_type_col].to_numpy()[valid].astype(str)
        mat = adata.X.tocsr()[valid] if sparse.issparse(adata.X) else sparse.csr_matrix(np.asarray(adata.X, dtype=np.float64)[valid])
        mat, genes = _deduplicate_genes(mat, list(adata.var_names.astype(str)))
        cts = sorted(np.unique(labels))
        means = np.vstack([np.asarray(mat[labels == ct].mean(axis=0)).ravel() for ct in cts])
        ref_df = pd.DataFrame(means, index=cts, columns=genes)
    else:
        sep = "\t" if path.suffix.lower() in (".tsv", ".txt") else ","
        ref_df = pd.read_csv(path, sep=sep, index_col=0)
        if orient == "genes_by_types" or (orient == "auto" and ref_df.shape[0] > ref_df.shape[1] * 2):
            ref_df = ref_df.T
    ref_df = ref_df.astype(np.float64).clip(lower=0.0)
    ref_df = ref_df.loc[:, ~ref_df.columns.duplicated()]
    return ref_df, build_stratum_mask(list(ref_df.index.astype(str)))


def align_slide_and_reference(
    slide: SpatialSlide, ref_df: pd.DataFrame, stratum_mask: np.ndarray | None = None, max_genes: int | None = None
) -> tuple[SpatialSlide, np.ndarray, list[str], np.ndarray, list[str]]:
    """Aligns slide counts and reference matrix on shared nonzero genes (optional top-CV selection)."""
    if slide.gene_names is None:
        raise ValueError("SpatialSlide.gene_names must be populated.")
    slide_idx = {g: i for i, g in enumerate(slide.gene_names)}
    shared = [g for g in ref_df.columns.astype(str) if g in slide_idx]
    if shared:
        ref_sub = ref_df[shared].copy()
    else:
        lmap = {g.lower(): g for g in slide.gene_names}
        pairs = [(g, lmap[g.lower()]) for g in ref_df.columns.astype(str) if g.lower() in lmap]
        if not pairs:
            raise ValueError("Zero overlapping genes between slide and reference.")
        ref_sub = ref_df[[p[0] for p in pairs]].copy()
        shared = [p[1] for p in pairs]
        ref_sub.columns = shared

    s_idx = np.array([slide_idx[g] for g in shared], dtype=np.int64)
    c_sub, r_mat = slide.counts[:, s_idx], ref_sub.to_numpy(dtype=np.float64)
    nz = (c_sub.sum(axis=0) > 0) & (r_mat.sum(axis=0) > 0)
    shared = [g for g, k in zip(shared, nz) if k]
    s_idx, r_mat, c_sub = s_idx[nz], r_mat[:, nz], c_sub[:, nz]

    if max_genes is not None and len(shared) > max_genes:
        score = r_mat.std(axis=0) / np.maximum(r_mat.mean(axis=0), 1e-6)
        top = np.sort(np.argsort(score)[::-1][:max_genes])
        shared = [shared[i] for i in top]
        s_idx, r_mat, c_sub = s_idx[top], r_mat[:, top], c_sub[:, top]

    off_sub = None
    if slide.off_counts is not None:
        off_sub = slide.off_counts[:, s_idx].astype(np.float64) if slide.off_counts.size else np.zeros((0, len(shared)))

    cell_types = list(ref_df.index.astype(str))
    smask = stratum_mask if stratum_mask is not None else build_stratum_mask(cell_types)
    aligned = SpatialSlide(
        slide_id=slide.slide_id, genotype=slide.genotype, coords=slide.coords.copy(),
        counts=c_sub.astype(np.float64), n_tilde=slide.n_tilde.copy(), strata=slide.strata.copy(),
        plip_raw=slide.plip_raw.copy(), regions=slide.regions, is_boundary=slide.is_boundary,
        pig_score=slide.pig_score, he_feats=slide.he_feats.copy() if slide.he_feats is not None else None,
        porosity=slide.porosity.copy() if slide.porosity is not None else None,
        hem_od=slide.hem_od.copy() if slide.hem_od is not None else None,
        eosin_od=slide.eosin_od.copy() if slide.eosin_od is not None else None,
        structure_tensor=slide.structure_tensor.copy() if slide.structure_tensor is not None else None,
        off_coords=slide.off_coords.copy() if slide.off_coords is not None else None,
        off_counts=off_sub, gene_names=shared, barcodes=slide.barcodes,
    )
    return aligned, r_mat, cell_types, smask, shared


def load_visium_spaceranger(
    outs_dir: str | Path, slide_id: str | None = None, genotype: str = "unknown", use_raw_for_glass: bool = True, prefer_hires: bool = True
) -> SpatialSlide:
    """Loads a 10x Visium Space Ranger outs/ directory (including peripheral in_tissue == 0 glass spots)."""
    outs = Path(outs_dir)
    raw_h5, filt_h5 = outs / "raw_feature_bc_matrix.h5", outs / "filtered_feature_bc_matrix.h5"
    raw_dir, filt_dir = outs / "raw_feature_bc_matrix", outs / "filtered_feature_bc_matrix"
    if use_raw_for_glass and raw_h5.exists():
        mat, barcodes, genes = _read_10x_h5(raw_h5)
    elif use_raw_for_glass and ((raw_dir / "matrix.mtx.gz").exists() or (raw_dir / "matrix.mtx").exists()):
        mat, barcodes, genes = _read_10x_mtx_dir(raw_dir)
    elif filt_h5.exists():
        mat, barcodes, genes = _read_10x_h5(filt_h5)
    elif (filt_dir / "matrix.mtx.gz").exists() or (filt_dir / "matrix.mtx").exists():
        mat, barcodes, genes = _read_10x_mtx_dir(filt_dir)
    else:
        raise FileNotFoundError(f"Expected raw_/filtered_feature_bc_matrix(.h5 or dir) in {outs}")
    mat, genes = _deduplicate_genes(mat, genes)
    spatial_dir = outs / "spatial"
    pos_df = _read_tissue_positions(spatial_dir)
    bc_keep = [b for b in barcodes if b in pos_df.index]
    bc_map = {b: i for i, b in enumerate(barcodes)}
    mat = mat[[bc_map[b] for b in bc_keep], :]
    pos = pos_df.loc[bc_keep]

    sf_path = spatial_dir / "scalefactors_json.json"
    sf = json.loads(sf_path.read_text(encoding="utf-8")) if sf_path.exists() else {}
    spot_diam = float(sf.get("spot_diameter_fullres", 80.0))
    hires, lowres = spatial_dir / "tissue_hires_image.png", spatial_dir / "tissue_lowres_image.png"
    img_path, img_scalef = (hires, float(sf.get("tissue_hires_scalef", 1.0))) if (prefer_hires and hires.exists()) else (
        (lowres, float(sf.get("tissue_lowres_scalef", 1.0))) if lowres.exists() else (None, 1.0)
    )
    img_rgb = np.asarray(Image.open(img_path).convert("RGB")) if img_path is not None else None
    xy_full = np.column_stack([pos["pxl_col_in_fullres"].to_numpy(float), pos["pxl_row_in_fullres"].to_numpy(float)])
    return _assemble_slide(
        slide_id or outs.name, genotype, mat, genes, bc_keep, xy_full,
        _parse_in_tissue(pos["in_tissue"]), spot_diam, img_rgb, img_scalef,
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
    """Loads a Scanpy/Squidpy Visium .h5ad file into a SpatialSlide."""
    path = Path(h5ad_path)
    adata = ad.read_h5ad(path)
    raw = adata.layers[counts_layer] if counts_layer is not None else adata.X
    mat = raw.tocsr() if sparse.issparse(raw) else sparse.csr_matrix(np.asarray(raw, dtype=np.float64))
    mat, genes = _deduplicate_genes(mat, list(adata.var_names.astype(str)))
    if "spatial" not in adata.obsm:
        raise KeyError("Expected spatial coordinates in adata.obsm['spatial']")
    xy_full = np.asarray(adata.obsm["spatial"], dtype=np.float64)

    img_rgb, img_scalef, spot_diam = None, 1.0, 80.0
    if "spatial" in adata.uns and isinstance(adata.uns["spatial"], dict) and adata.uns["spatial"]:
        sp_meta = adata.uns["spatial"][library_id or next(iter(adata.uns["spatial"]))]
        sf = sp_meta.get("scalefactors", {})
        spot_diam = float(sf.get("spot_diameter_fullres", 80.0))
        imgs = sp_meta.get("images", {})
        for key, sf_key in (("hires", "tissue_hires_scalef"), ("lowres", "tissue_lowres_scalef")):
            if key in imgs:
                arr = np.asarray(imgs[key])
                img_rgb = (arr * 255).clip(0, 255).astype(np.uint8) if arr.dtype.kind == "f" else arr.astype(np.uint8)
                img_scalef = float(sf.get(sf_key, 1.0))
                break

    in_tissue = _parse_in_tissue(adata.obs["in_tissue"]) if "in_tissue" in adata.obs.columns else np.ones(adata.n_obs, dtype=bool)
    t_idx = np.where(in_tissue)[0]
    n_ov = np.maximum(adata.obs[n_tilde_col].to_numpy(float)[t_idx], 0.5) if (n_tilde_col and n_tilde_col in adata.obs.columns) else None
    st_ov = None
    if strata_cols and all(c in adata.obs.columns for c in strata_cols):
        st_ov = np.clip(adata.obs[list(strata_cols)].to_numpy(float)[t_idx], 1e-4, 1.0)
        st_ov /= st_ov.sum(axis=1, keepdims=True)
    plip_ov = np.asarray(adata.obsm[plip_obsm_key], dtype=np.float64)[t_idx] if (plip_obsm_key and plip_obsm_key in adata.obsm) else None

    return _assemble_slide(
        slide_id or path.stem, genotype, mat, genes, list(adata.obs_names.astype(str)),
        xy_full, in_tissue, spot_diam, img_rgb, img_scalef, n_ov, st_ov, plip_ov,
    )
