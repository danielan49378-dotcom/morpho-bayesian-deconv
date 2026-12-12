#!/usr/bin/env python3
"""Computational scalability & memory benchmark up to 100,000 Visium HD (8 um) subcellular bins on CPU."""

from __future__ import annotations

import gc
import math
from pathlib import Path
import time
import tracemalloc

import numpy as np
import pandas as pd
import torch

from morpho_deconv.graphs import build_spatial_graphs, fit_project_pca
from morpho_deconv.learned import LearnedDeconvolver, build_slide_tensors
from morpho_deconv.types import SpatialSlide, build_stratum_mask


def _make_visium_hd_grid_slide(n_bins: int, n_genes: int = 120, n_types: int = 18, seed: int = 42) -> tuple[np.ndarray, SpatialSlide]:
    """Constructs a continuous 8 um square-grid Visium HD synthetic tissue slice of size n_bins."""
    rng = np.random.default_rng(seed)
    side = int(math.ceil(math.sqrt(n_bins)))
    xs = (np.arange(n_bins, dtype=np.float64) % side) * 8.0
    ys = (np.arange(n_bins, dtype=np.float64) // side) * 8.0
    coords = np.column_stack([xs, ys])

    ref = rng.gamma(1.2, 0.8, size=(n_types, n_genes)).astype(np.float64)
    for c in range(n_types):
        g0 = (c * (n_genes // n_types)) % max(n_genes - 4, 1)
        ref[c, g0 : g0 + 4] += 5.0

    # Laminar spatial bands across y
    band = ((ys / max(float(ys.max()), 1.0)) * min(n_types, 6)).astype(int) % n_types
    w0 = np.full((n_bins, n_types), 0.04, dtype=np.float64)
    w0[np.arange(n_bins), band] += 0.80
    counts = rng.poisson(np.maximum(w0 @ ref, 0.05)).astype(np.float32)

    n_tilde = rng.uniform(0.8, 2.2, size=n_bins)
    strata = np.tile(np.array([0.55, 0.35, 0.10]), (n_bins, 1))
    plip_raw = rng.normal(0.0, 1.0, size=(n_bins, 16))
    plip_raw[:, 0] += band * 0.6
    porosity = np.clip(0.55 + 0.15 * np.sin(xs / 60.0), 0.15, 0.95)
    st_arr = np.column_stack([np.full(n_bins, 0.08), np.zeros(n_bins), np.full(n_bins, 0.02)])
    he_feats = np.column_stack([porosity, np.full((n_bins, 11), 0.2)])

    # Peripheral bare-glass rim along top border
    n_glass = min(max(64, side * 2), 2000)
    off_coords = np.column_stack([np.arange(n_glass, dtype=np.float64) * 8.0, np.full(n_glass, -8.0)])
    off_counts = rng.poisson(0.15, size=(n_glass, n_genes)).astype(np.float32)

    slide = SpatialSlide(
        slide_id=f"VisiumHD_{n_bins}bins",
        genotype="VisiumHD_8um",
        coords=coords,
        counts=counts,
        n_tilde=n_tilde,
        strata=strata,
        plip_raw=plip_raw,
        he_feats=he_feats,
        porosity=porosity,
        structure_tensor=st_arr,
        off_coords=off_coords,
        off_counts=off_counts,
    )
    return ref, slide


def run_scalability_benchmark(out_dir: Path, grid_sizes: tuple[int, ...] = (500, 3000, 15000, 50000, 100000)) -> pd.DataFrame:
    torch.set_num_threads(8)
    smask = build_stratum_mask([f"Type_{i}" for i in range(18)])

    # Pre-train a compact physics + prior model once on a 1,500-bin calibration tile, then benchmark zero-shot/fast inference scaling
    ref_cal, slide_cal = _make_visium_hd_grid_slide(1500, n_genes=96, n_types=18, seed=7)
    pca_mean, pca_std, pca_basis = fit_project_pca([slide_cal], None, k=8)
    build_spatial_graphs(slide_cal)
    w_init_cal = np.full((1500, 18), 1.0 / 18.0)
    st_cal = build_slide_tensors(slide_cal, w_init_cal)
    dec = LearnedDeconvolver(ref_cal, smask, mode="learned", train_iters=120, test_iters=60, seed=7, device="cpu").fit([st_cal])

    rows = []
    for n_bins in grid_sizes:
        gc.collect()
        _, slide = _make_visium_hd_grid_slide(n_bins, n_genes=96, n_types=18, seed=42)
        tracemalloc.start()
        t0 = time.perf_counter()
        slide.plip_pca = ((slide.plip_raw - pca_mean) / pca_std) @ pca_basis
        build_spatial_graphs(slide)
        t_graph = time.perf_counter() - t0

        t1 = time.perf_counter()
        w0 = np.repeat((slide.n_tilde / 18.0)[:, None], 18, axis=1)
        st = build_slide_tensors(slide, w0)
        res = dec.infer(st, n_post=60)
        t_infer = time.perf_counter() - t1
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        # Dense O(N^2) memory requirement for 4 float64 N x N matrices (graphs.py v3.1)
        dense_4mat_mb = (4.0 * (float(n_bins) ** 2) * 8.0) / (1024.0 ** 2)
        sparse_nnz = int(slide.adj_gated.nnz + slide.adj_iso.nnz + slide.adj_bleed.nnz)
        peak_mb = peak_bytes / (1024.0 ** 2)

        row = {
            "n_bins": n_bins,
            "n_glass_bins": int(slide.off_coords.shape[0]),
            "sparse_graph_edges": int(st.all_src.numel()),
            "graph_build_sec": t_graph,
            "vi_sandwich_infer_sec": t_infer,
            "total_sec": t_graph + t_infer,
            "bins_per_sec": float(n_bins / max(t_graph + t_infer, 1e-6)),
            "sparse_peak_ram_mb": peak_mb,
            "v3_dense_4mat_ram_mb": dense_4mat_mb,
            "ram_reduction_factor": dense_4mat_mb / max(peak_mb, 1.0),
            "mean_beta_hat": float(res["beta"].mean()),
        }
        rows.append(row)
        print(
            f"VisiumHD scale n={n_bins:>7,d} bins | graph={t_graph:5.2f}s | infer={t_infer:5.2f}s | "
            f"total={t_graph + t_infer:5.2f}s ({row['bins_per_sec']:,.0f} bins/s) | "
            f"sparse RAM={peak_mb:6.1f} MB vs dense O(N^2)={dense_4mat_mb:9.1f} MB ({row['ram_reduction_factor']:.1f}x less)",
            flush=True,
        )

    df = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "visium_hd_scalability_benchmark.csv", index=False)
    return df


if __name__ == "__main__":
    run_scalability_benchmark(Path("./results"))
