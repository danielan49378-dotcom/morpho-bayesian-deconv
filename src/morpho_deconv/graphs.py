"""Spatial graph construction, PCA projection, and observable heuristic mixing."""

from __future__ import annotations

import numpy as np
from scipy import spatial

from morpho_deconv.types import HEURISTIC_BLEED_RATE, SpatialSlide


def fit_project_pca(train_slides: list[SpatialSlide], test_slide: SpatialSlide | None = None, k: int = 16) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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


def build_spatial_graphs(
    slide: SpatialSlide, max_rad: float | None = None, k_nn: int = 6
) -> None:
    """Builds isotropic (M3), morphology-gated bilateral (M4), and cross-boundary bleed matrices.

    If `max_rad` is None, scales the neighbor search radius to 1.5x the slide's
    median center-to-center spot pitch (150 um on standard 100 um Visium grids).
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
    expr = np.log1p(slide.counts / lib * 1e4)
    expr /= np.linalg.norm(expr, axis=1, keepdims=True) + 1e-8
    morph = slide.plip_pca / (np.linalg.norm(slide.plip_pca, axis=1, keepdims=True) + 1e-8)

    valid = (idxs[:, 1:] < n) & np.isfinite(dists[:, 1:])
    rows = np.repeat(np.arange(n)[:, None], k_q - 1, axis=1)[valid]
    cols = idxs[:, 1:][valid]
    d_edge = dists[:, 1:][valid]

    decay = np.exp(-0.5 * (d_edge / sigma_d) ** 2)
    expr_cos = np.sum(expr[rows] * expr[cols], axis=1)
    morph_cos = np.sum(morph[rows] * morph[cols], axis=1)
    dn = np.abs(slide.n_tilde[rows] - slide.n_tilde[cols])
    ds = np.sum(np.abs(slide.strata[rows] - slide.strata[cols]), axis=1)

    score = 6.5 * (morph_cos - 0.35) - (dn / 4.5) ** 2 - 2.2 * ds + 1.1
    gate = 1.0 / (1.0 + np.exp(-np.clip(score, -30.0, 30.0)))

    w_phys = np.zeros((n, n), dtype=np.float64)
    w_phys[rows, cols] = decay

    adj_iso = np.zeros((n, n), dtype=np.float64)
    adj_iso[rows, cols] = decay * np.exp(0.5 * np.maximum(0.0, expr_cos))
    row_sum_iso = adj_iso.sum(axis=1, keepdims=True)
    adj_iso = np.divide(adj_iso, np.maximum(row_sum_iso, 1e-12))
    has_nb = (row_sum_iso[:, 0] > 1e-12).astype(np.float64)[:, None]
    slide.adj_iso = (1.0 - 0.55 * has_nb) * np.eye(n, dtype=np.float64) + 0.55 * adj_iso

    adj_gated = np.eye(n, dtype=np.float64)
    adj_gated[rows, cols] = 0.40 * decay * (gate ** 2)
    slide.adj_gated = adj_gated / np.maximum(adj_gated.sum(axis=1, keepdims=True), 1e-12)

    w_bleed = np.zeros((n, n), dtype=np.float64)
    w_bleed[rows, cols] = decay * ((1.0 - gate) ** 2)
    slide.adj_bleed = w_bleed / np.maximum(w_phys.sum(axis=1, keepdims=True), 1e-12)


def heuristic_mix_op(slide: SpatialSlide, rate: float = HEURISTIC_BLEED_RATE) -> np.ndarray:
    """Observable-only bleed operator: assumes a fixed fraction `rate` of each spot's capture
    comes from morphology-discordant neighbors (adj_bleed). Zero simulator leakage."""
    b = rate * slide.adj_bleed
    return np.diag(1.0 - b.sum(axis=1)) + b
