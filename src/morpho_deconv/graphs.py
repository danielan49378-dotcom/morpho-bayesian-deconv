"""O(|E|) sparse spatial graph construction, PCA projection, and porous-media edge physics."""

from __future__ import annotations

import numpy as np
from scipy import sparse, spatial

from morpho_deconv.types import HEURISTIC_BLEED_RATE, SpatialSlide


def fit_project_pca(
    train_slides: list[SpatialSlide], test_slide: SpatialSlide | None = None, k: int = 16
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fits a PCA basis strictly on `train_slides` and projects train (and optional test) slides."""
    x_tr = np.vstack([s.plip_raw for s in train_slides])
    mean = x_tr.mean(axis=0, keepdims=True)
    std = x_tr.std(axis=0, keepdims=True) + 1e-8
    x_std = (x_tr - mean) / std

    k_eff = min(k, x_std.shape[1], max(x_std.shape[0] - 1, 1))
    cov = (x_std.T @ x_std) / max(x_std.shape[0] - 1, 1)
    eigvals, eigvecs = np.linalg.eigh(cov)
    basis = eigvecs[:, np.argsort(eigvals)[::-1][:k_eff]]

    for s in train_slides:
        s.plip_pca = ((s.plip_raw - mean) / std) @ basis
    if test_slide is not None:
        test_slide.plip_pca = ((test_slide.plip_raw - mean) / std) @ basis
    return mean, std, basis


def estimate_spot_pitch(coords: np.ndarray) -> float:
    """Estimates the characteristic center-to-center spot pitch (in coordinate units)."""
    n = coords.shape[0]
    if n < 2:
        return 100.0
    dists, _ = spatial.cKDTree(coords).query(coords, k=2)
    pitch = float(np.median(dists[:, 1]))
    return max(pitch, 1e-3)


def directional_tortuosity_barrier(
    coords_src: np.ndarray,
    coords_dst: np.ndarray,
    st_src: np.ndarray,
    st_dst: np.ndarray | None = None,
) -> np.ndarray:
    """Computes normalized directional Eosin structure-tensor barrier impedance tau_perp in [0, 1].

    Because grad(E) points normal to fiber tracts / pial membranes, e_ij^T J e_ij is maximal when
    an edge crosses perpendicularly through a dense Eosin/myelin barrier and minimal along tracts.
    """
    if coords_src.shape[0] == 0:
        return np.zeros(0, dtype=np.float64)
    delta = coords_dst - coords_src
    dist = np.maximum(np.linalg.norm(delta, axis=1, keepdims=True), 1e-6)
    ex, ey = delta[:, 0] / dist[:, 0], delta[:, 1] / dist[:, 0]

    j_mat = 0.5 * (st_src + st_dst) if st_dst is not None else st_src
    j_xx, j_xy, j_yy = j_mat[:, 0], j_mat[:, 1], j_mat[:, 2]
    tr = np.maximum(j_xx + j_yy, 1e-6)
    quad = np.maximum(j_xx * ex * ex + 2.0 * j_xy * ex * ey + j_yy * ey * ey, 0.0) / tr
    coh = np.sqrt(np.maximum((j_xx - j_yy) ** 2 + 4.0 * j_xy * j_xy, 0.0)) / tr
    return np.clip(quad * coh, 0.0, 1.0)


def build_spatial_graphs(
    slide: SpatialSlide, max_rad: float | None = None, k_nn: int = 6
) -> None:
    """Builds O(|E|) sparse CSR isotropic (M3), morphology-gated bilateral (M4), and bleed operators.

    Zero O(N^2) dense allocations: scales linearly to 100,000+ Visium HD bins on CPU.
    """
    n = slide.coords.shape[0]
    pitch = estimate_spot_pitch(slide.coords)
    rad = float(max_rad) if max_rad is not None else 1.5 * pitch
    sigma_d = 0.95 * pitch

    if slide.plip_pca is None:
        fit_project_pca([slide], None, k=min(16, slide.plip_raw.shape[1]))

    k_q = min(k_nn + 1, n)
    dists, idxs = spatial.cKDTree(slide.coords).query(slide.coords, k=k_q, distance_upper_bound=rad)

    lib = np.maximum(slide.counts.sum(axis=1, keepdims=True), 1.0)
    # Use top-variance genes if G > 512 so cosine graph construction stays O(N) even at G = 30,000
    if slide.counts.shape[1] > 512:
        v_top = np.argsort(slide.counts.var(axis=0))[-512:]
        expr = np.log1p(slide.counts[:, v_top] / lib * 1e4)
    else:
        expr = np.log1p(slide.counts / lib * 1e4)
    expr /= np.linalg.norm(expr, axis=1, keepdims=True) + 1e-8
    morph = slide.plip_pca / (np.linalg.norm(slide.plip_pca, axis=1, keepdims=True) + 1e-8)

    valid = (idxs[:, 1:] < n) & np.isfinite(dists[:, 1:])
    rows = np.repeat(np.arange(n, dtype=np.int64)[:, None], k_q - 1, axis=1)[valid]
    cols = idxs[:, 1:][valid].astype(np.int64)
    d_edge = dists[:, 1:][valid]

    decay = np.exp(-0.5 * (d_edge / sigma_d) ** 2)
    expr_cos = np.sum(expr[rows] * expr[cols], axis=1)
    morph_cos = np.sum(morph[rows] * morph[cols], axis=1)
    dn = np.abs(slide.n_tilde[rows] - slide.n_tilde[cols])
    ds = np.sum(np.abs(slide.strata[rows] - slide.strata[cols]), axis=1)

    score = 6.5 * (morph_cos - 0.35) - (dn / 4.5) ** 2 - 2.2 * ds + 1.1
    if slide.porosity is not None:
        d_por = np.abs(slide.porosity[rows] - slide.porosity[cols])
        score = score - 1.5 * d_por
    if slide.structure_tensor is not None:
        tau_b = directional_tortuosity_barrier(
            slide.coords[rows], slide.coords[cols], slide.structure_tensor[rows], slide.structure_tensor[cols]
        )
        score = score - 1.2 * tau_b
    gate = 1.0 / (1.0 + np.exp(-np.clip(score, -30.0, 30.0)))

    phys_sum = np.bincount(rows, weights=decay, minlength=n)

    # 1. Isotropic expression-weighted graph (M3) in CSR
    iso_w = decay * np.exp(0.5 * np.maximum(0.0, expr_cos))
    row_sum_iso = np.bincount(rows, weights=iso_w, minlength=n)
    has_nb = (row_sum_iso > 1e-12).astype(np.float64)
    iso_norm = iso_w / np.maximum(row_sum_iso[rows], 1e-12)
    diag_idx = np.arange(n, dtype=np.int64)
    slide.adj_iso = sparse.csr_matrix(
        (
            np.concatenate([1.0 - 0.55 * has_nb, 0.55 * iso_norm]),
            (np.concatenate([diag_idx, rows]), np.concatenate([diag_idx, cols])),
        ),
        shape=(n, n),
        dtype=np.float64,
    )

    # 2. Morphology-gated bilateral graph (M4 / Stage-1 prior smoothing) in CSR
    gated_off = 0.40 * decay * (gate ** 2)
    gated_row_sum = 1.0 + np.bincount(rows, weights=gated_off, minlength=n)
    slide.adj_gated = sparse.csr_matrix(
        (
            np.concatenate([1.0 / gated_row_sum, gated_off / gated_row_sum[rows]]),
            (np.concatenate([diag_idx, rows]), np.concatenate([diag_idx, cols])),
        ),
        shape=(n, n),
        dtype=np.float64,
    )

    # 3. Cross-boundary bleed graph in CSR
    bleed_w = decay * ((1.0 - gate) ** 2) / np.maximum(phys_sum[rows], 1e-12)
    slide.adj_bleed = sparse.csr_matrix((bleed_w, (rows, cols)), shape=(n, n), dtype=np.float64)


def heuristic_mix_op(slide: SpatialSlide, rate: float = HEURISTIC_BLEED_RATE) -> sparse.csr_matrix:
    """Observable-only sparse CSR bleed operator: zero O(N^2) dense allocation, zero simulator leakage."""
    n = slide.coords.shape[0]
    b = (rate * slide.adj_bleed).tocsr()
    b_sum = np.asarray(b.sum(axis=1)).ravel()
    diag = sparse.diags(1.0 - b_sum, offsets=0, shape=(n, n), format="csr", dtype=np.float64)
    return (diag + b).tocsr()
