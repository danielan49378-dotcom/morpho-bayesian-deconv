"""5xFAD spatial transcriptomics + H&E cohort simulator (platform bias, anisotropic diffusion, stain noise)."""

from __future__ import annotations

import math
import cv2
import numpy as np
from scipy import spatial

from morpho_deconv.types import CELL_TYPES, RNA_BIOMASS, STRATUM_MASK, SpatialSlide, area_normalized_count
from morpho_deconv.vision import extract_patch_biophysics, segment_patch_nuclei


def synthesize_he_patch(
    w_spot: np.ndarray, is_plaque: bool, rng: np.random.Generator, stain: dict, patch_px: int = 128
) -> np.ndarray:
    """Renders a synthetic H&E RGB patch with stain jitter, overlapping nuclei, and blur."""
    patch = np.clip(np.array(stain["bg"], dtype=np.int16) + rng.integers(-9, 10, size=(patch_px, patch_px, 3), dtype=np.int16), 0, 255).astype(np.uint8)
    if is_plaque:
        c = (patch_px // 2 + int(rng.integers(-16, 17)), patch_px // 2 + int(rng.integers(-16, 17)))
        cv2.circle(patch, c, int(rng.integers(16, 26)), tuple(int(v) for v in stain["plaque"]), -1)

    w_strata = w_spot @ STRATUM_MASK.T
    n_vis = [max(0, int(np.round(v + rng.normal(0.0, 0.85)))) for v in w_strata]
    if sum(n_vis) == 0:
        n_vis[int(np.argmax(w_strata))] = 1

    hem_base = np.array(stain["hem"], dtype=np.int16)
    pts: list[tuple[int, int]] = []
    for st_type, n_k in enumerate(n_vis):
        for _ in range(int(n_k)):
            for _ in range(12):
                cx, cy = (int(v) for v in rng.integers(8, patch_px - 8, size=2))
                if all((cx - x) ** 2 + (cy - y) ** 2 >= 196 for x, y in pts):
                    break
            pts.append((cx, cy))
            hem = tuple(int(c) for c in np.clip(hem_base + rng.integers(-12, 13, size=3), 0, 255))
            if st_type == 0:
                cv2.circle(patch, (cx, cy), int(round(rng.uniform(5.4, 7.0))), hem, -1)
            elif st_type == 1:
                cv2.circle(patch, (cx, cy), int(round(rng.uniform(3.0, 4.5))), hem, -1)
            else:
                axes = (int(round(rng.uniform(5.5, 7.5))), int(round(rng.uniform(1.6, 2.3))))
                cv2.ellipse(patch, (cx, cy), axes, float(rng.uniform(0.0, 180.0)), 0, 360, hem, -1)
    return cv2.GaussianBlur(patch, (3, 3), 0.6)


def _hex_grid(n: int) -> np.ndarray:
    cols = int(math.ceil(math.sqrt(n * 1.25)))
    rows = int(math.ceil(n / cols))
    return np.array([(c * 100.0 + (50.0 if r % 2 else 0.0), r * 86.6025) for r in range(rows) for c in range(cols)][:n], dtype=np.float64)


def _anisotropic_diffusion(
    coords: np.ndarray, off_coords: np.ndarray, w_true: np.ndarray, regions: np.ndarray,
    is_bound: np.ndarray, is_plaque: np.ndarray, rng: np.random.Generator,
    lam_um: float = 65.0, radius_um: float = 210.0, diff_scale: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    n_t = coords.shape[0]
    all_c = np.vstack([coords, off_coords])
    dens = w_true.sum(axis=1) / np.median(w_true.sum(axis=1))
    beta = diff_scale * (0.04 + 0.07 * np.clip(1.25 - dens, 0.0, 1.0) + 0.16 * is_bound.astype(float) + 0.09 * is_plaque.astype(float))
    beta = np.clip(beta + rng.normal(0.0, 0.012, n_t), 0.02, 0.40)

    t_pairs = spatial.cKDTree(coords).query_pairs(r=radius_um, output_type="ndarray")
    mix_all = np.zeros((all_c.shape[0], n_t), dtype=np.float64)
    if t_pairs.size:
        r_idx, c_idx = np.concatenate([t_pairs[:, 0], t_pairs[:, 1]]), np.concatenate([t_pairs[:, 1], t_pairs[:, 0]])
        d_tt = np.linalg.norm(coords[r_idx] - coords[c_idx], axis=1)
        k_tt = np.exp(-d_tt / lam_um) * (1.0 + 0.45 * (regions[r_idx] != regions[c_idx]))
        k_tt /= np.maximum(np.bincount(r_idx, weights=k_tt, minlength=n_t), 1e-12)[r_idx]
        beta_tt = np.where(np.bincount(r_idx, minlength=n_t) > 0, beta, 0.0)
        mix_all[np.arange(n_t), np.arange(n_t)] = 1.0 - beta_tt
        np.add.at(mix_all, (r_idx, c_idx), beta_tt[r_idx] * k_tt)
    else:
        mix_all[np.arange(n_t), np.arange(n_t)] = 1.0

    if off_coords.shape[0] > 0:
        pairs = spatial.cKDTree(all_c).query_pairs(r=radius_um, output_type="ndarray")
        if pairs.size:
            src, dst = np.concatenate([pairs[:, 0], pairs[:, 1]]), np.concatenate([pairs[:, 1], pairs[:, 0]])
            keep = src < n_t
            src, dst = src[keep], dst[keep]
            if src.size:
                k_all = np.exp(-np.linalg.norm(all_c[src] - all_c[dst], axis=1) / lam_um)
                k_all /= np.maximum(np.bincount(src, weights=k_all, minlength=n_t), 1e-12)[src]
                off_m = dst >= n_t
                np.add.at(mix_all, (dst[off_m], src[off_m]), k_all[off_m] * beta[src[off_m]])
    return beta, mix_all


def simulate_cohort(
    n_spots: int = 360, n_genes: int = 180, seed: int = 42,
    batch_scale: float = 1.0, platform_scale: float = 1.0, diff_scale: float = 1.0, ref_noise_scale: float = 1.0,
) -> tuple[np.ndarray, list[SpatialSlide]]:
    """Simulates a 4-slide WT/5xFAD cohort. Returns (observed_reference, slides)."""
    rng = np.random.default_rng(seed)
    c_types = len(CELL_TYPES)
    ref_g = rng.gamma(0.6, 0.4, size=(c_types, n_genes))
    step = max(n_genes // c_types, 4)
    for c, name in enumerate(CELL_TYPES):
        g0 = (c * step) % (n_genes - step)
        snr = (2.5, 4.5) if ("DAM" in name or "Astro_Reactive" in name) else (6.0, 12.0)
        ref_g[c, g0 : g0 + step] += rng.uniform(*snr, size=step)
        ref_g[c] *= RNA_BIOMASS[name] / ref_g[c].mean()

    emb_b1 = rng.normal(0.0, 4.0, size=(c_types, 64))
    emb_b2 = rng.normal(0.0, 1.0, size=(64, 512)) / 8.0
    emb_b3 = rng.normal(0.0, 1.0, size=512)
    platform = np.exp(rng.normal(0.0, 0.35 * platform_scale, size=n_genes))[None, :]
    ref_obs = ref_g * platform * np.exp(rng.normal(0.0, 0.15 * ref_noise_scale, size=ref_g.shape))

    specs = [
        ("Slide_1_WT_Coronal", "WT", 101),
        ("Slide_2_5xFAD_Coronal", "5xFAD", 202),
        ("Slide_3_WT_Sagittal", "WT", 303),
        ("Slide_4_5xFAD_Sagittal", "5xFAD", 404),
    ]
    seed_offset = (seed - 42) * 10007
    slides = []

    for s_id, geno, s_seed in specs:
        sr = np.random.default_rng(s_seed + seed_offset if (s_seed + seed_offset) >= 0 else s_seed + seed * 10007)
        grid = _hex_grid(int(math.ceil(n_spots / 0.754)))
        gx, gy = grid[:, 0] / grid[:, 0].max(), grid[:, 1] / grid[:, 1].max()
        in_tissue = ((gx - 0.5) / 0.49) ** 2 + ((gy - 0.5) / 0.49) ** 2 <= 1.0
        order = np.concatenate([np.where(in_tissue)[0], np.where(~in_tissue)[0]])
        n_s = int(in_tissue.sum())
        coords, off_coords = grid[order[:n_s]], grid[order[n_s:]]
        nx, ny = gx[order[:n_s]], gy[order[:n_s]]
        stain = {
            "bg": [int(sr.integers(232, 249)), int(sr.integers(204, 226)), int(sr.integers(218, 237))],
            "hem": [int(sr.integers(40, 76)), int(sr.integers(20, 56)), int(sr.integers(95, 146))],
            "plaque": [int(sr.integers(218, 234)), int(sr.integers(168, 190)), int(sr.integers(196, 212))],
        }

        regions = np.empty(n_s, dtype=object)
        alpha_prior, n_cell_base = np.zeros((n_s, c_types)), np.zeros(n_s)
        for s in range(n_s):
            a = np.full(c_types, 0.025)
            if ny[s] < 0.28:
                regions[s], n_c = "CTX", sr.uniform(9.0, 14.0)
                a[0:7], a[12:17], a[17], a[19] = [2.6, 2.1, 2.3, 1.9, 1.5, 1.2, 0.8], 0.9, 1.5, 1.0
            elif ny[s] < 0.40:
                regions[s], n_c = "FT", sr.uniform(4.0, 7.0)
                a[22:24], a[17] = [5.8, 2.2], 1.2
            elif ny[s] < 0.62 and nx[s] < 0.58:
                regions[s], n_c = "HPF", sr.uniform(20.0, 28.0)
                a[7:11], a[12:15], a[17] = [4.6, 2.0, 3.6, 5.4], 1.1, 1.2
            elif ny[s] < 0.68 and nx[s] >= 0.58:
                regions[s] = "SUB_Plaque"
                if geno == "5xFAD":
                    n_c, a[11], a[18], a[20:22], a[26] = sr.uniform(16.0, 24.0), 1.8, 4.0, [4.8, 5.5], 0.9
                else:
                    n_c, a[11], a[17], a[19] = sr.uniform(9.0, 14.0), 5.2, 1.8, 1.5
            elif nx[s] < 0.50:
                regions[s], n_c = "TH", sr.uniform(7.5, 11.5)
                a[4:6], a[12:15], a[17], a[24:26] = 2.6, 1.8, 1.8, 1.2
            else:
                regions[s], n_c = "STR", sr.uniform(8.0, 12.0)
                a[12:17], a[17], a[22], a[24:26] = 2.6, 1.8, 1.5, 1.1
            if geno == "5xFAD" and regions[s] in ("CTX", "HPF"):
                a[18] += 1.4
                a[20:22] += [2.2, 2.6]
                n_c += sr.uniform(2.0, 4.5)
            alpha_prior[s], n_cell_base[s] = a, n_c

        _, nn = spatial.cKDTree(coords).query(coords, k=min(7, max(n_s, 1)), distance_upper_bound=150.0)
        nn = np.reshape(nn, (n_s, -1))
        is_bound = np.array([len(set(regions[[j for j in nn[s] if j < n_s]])) >= 2 for s in range(n_s)])

        w_raw = np.array([n_cell_base[s] * sr.dirichlet(alpha_prior[s] * (0.65 if is_bound[s] else 1.35)) for s in range(n_s)])
        w_true = np.zeros_like(w_raw)
        for s in range(n_s):
            same = [j for j in nn[s] if j < n_s and regions[j] == regions[s]]
            w_true[s] = 0.72 * w_raw[s] + 0.28 * w_raw[same].mean(axis=0) if len(same) > 1 else w_raw[s]

        w_tot = w_true.sum(axis=1)
        p_true = w_true / w_tot[:, None]
        pig = sr.poisson(np.maximum(20.0 * (w_true[:, 18] + w_true[:, 20] + 1.8 * w_true[:, 21]) + 1.0, 0.2)).astype(float)
        is_plaque = (regions == "SUB_Plaque") & (geno == "5xFAD")

        bleed_rate, mix_all = _anisotropic_diffusion(coords, off_coords, w_true, regions, is_bound, is_plaque, sr, diff_scale=diff_scale)
        n_off = off_coords.shape[0]
        y_tech = sr.gamma(6.0, 1.0 / 6.0, size=n_s + n_off)
        if geno == "5xFAD":
            pm = np.concatenate([regions == "SUB_Plaque", np.zeros(n_off, dtype=bool)])
            y_tech[pm] *= sr.uniform(0.58, 0.78, size=pm.sum())

        bg = (w_true @ ref_g).mean(axis=0)
        bg = 0.20 * np.median(w_tot) * (bg / bg.sum())
        mu = y_tech[:, None] * ((mix_all @ w_true) @ ref_g + bg[None, :])
        counts_all = sr.poisson(np.maximum(sr.gamma(3.8, mu / 3.8), 1e-8)).astype(np.int32)

        n_27, strata, he_feats = np.zeros(n_s), np.zeros((n_s, 3)), np.zeros((n_s, 12))
        porosity, hem_od, eosin_od, st_arr = np.zeros(n_s), np.zeros(n_s), np.zeros(n_s), np.zeros((n_s, 3))
        for s in range(n_s):
            patch = synthesize_he_patch(w_true[s], bool(is_plaque[s]), sr, stain=stain)
            cnt_seg, st_seg = segment_patch_nuclei(patch, um_per_px=1.0)
            hf, por_s, hem_s, eos_s, st_s = extract_patch_biophysics(patch)
            n_27[s], strata[s], he_feats[s] = max(float(cnt_seg), 1.0), st_seg, hf
            porosity[s], hem_od[s], eosin_od[s], st_arr[s] = por_s, hem_s, eos_s, st_s

        nb_n = np.array([n_27[[j for j in nn[s] if j < n_s]].mean() for s in range(n_s)])
        n_45 = np.maximum(np.round((45.0 / 27.5) ** 2 * (0.72 * n_27 + 0.28 * nb_n) + sr.normal(0.0, 1.1, n_s)), 1.0)

        dens_z = (w_tot - w_tot.mean()) / (w_tot.std() + 1e-8)
        plip = (
            np.tanh(p_true @ emb_b1) @ emb_b2
            + 0.3 * np.tanh(dens_z)[:, None] * emb_b3[None, :]
            + sr.normal(0.0, 0.40 * batch_scale, size=(1, 512))
            + sr.normal(0.0, 0.60, size=(n_s, 512))
        )

        slides.append(SpatialSlide(
            slide_id=s_id, genotype=geno, coords=coords, counts=counts_all[:n_s],
            regions=regions, is_boundary=is_bound, pig_score=pig,
            n_tilde=area_normalized_count(n_27, n_45), strata=strata, plip_raw=plip, he_feats=he_feats,
            porosity=porosity, hem_od=hem_od, eosin_od=eosin_od, structure_tensor=st_arr,
            off_coords=off_coords, off_counts=counts_all[n_s:],
            gene_names=[f"Gene_{g:03d}" for g in range(n_genes)],
            barcodes=[f"{s_id}_spot_{idx:04d}" for idx in range(n_s)],
            is_plaque=is_plaque, bleed_rate_true=bleed_rate, mix_true=mix_all[:n_s], w_true=w_true, p_true=p_true,
        ))
    return ref_obs, slides
