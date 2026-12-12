"""Beer-Lambert H&E optical-density stain physics, porous-media morphometry, and structure tensors."""

from __future__ import annotations

from dataclasses import dataclass
import cv2
import numpy as np

from morpho_deconv.types import area_normalized_count

# Orthonormalized Ruifrok-Johnston / Macenko brightfield H&E absorbance basis in RGB OD space
_U_HEM = np.array([0.650, 0.704, 0.286], dtype=np.float32)
_U_HEM /= np.linalg.norm(_U_HEM)
_U_EOS = np.array([0.216, 0.801, 0.558], dtype=np.float32)
_U_EOS /= np.linalg.norm(_U_EOS)
_U_RES = np.cross(_U_HEM, _U_EOS)
_U_RES /= np.linalg.norm(_U_RES)
_STAIN_INV_T = np.linalg.inv(np.column_stack([_U_HEM, _U_EOS, _U_RES])).T.astype(np.float32)


def estimate_brightfield_i0(image_rgb: np.ndarray) -> np.ndarray:
    """Estimates brightfield incident glass illumination I0 from the 99th-percentile RGB background."""
    flat = image_rgb.reshape(-1, 3)
    if flat.shape[0] > 65536:
        step = max(1, flat.shape[0] // 65536)
        flat = flat[::step]
    i0 = np.percentile(flat, 99.0, axis=0).astype(np.float32)
    return np.clip(i0, 210.0, 255.0)


def deconvolve_he_beer_lambert(
    rgb: np.ndarray, i0: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unmixes RGB brightfield H&E into Hematoxylin OD (H >= 0), Eosin OD (E >= 0), and interstitial porosity eps in (0, 1].

    Uses Beer-Lambert law OD = -log10(I / I0) projected onto the Ruifrok-Johnston H&E basis,
    mapping macromolecular + chromatin solid absorbance into interstitial free-space porosity:
        eps(x, y) = exp(-(1.35 * H(x, y) + 1.10 * E(x, y))).
    """
    ref_i0 = np.asarray(i0 if i0 is not None else [244.0, 240.0, 244.0], dtype=np.float32)[None, None, :]
    ratio = np.clip(rgb.astype(np.float32), 1.0, 255.0) / np.maximum(ref_i0, 10.0)
    od = -np.log10(np.clip(ratio, 1e-3, 1.0))
    conc = od @ _STAIN_INV_T
    hem = np.maximum(conc[:, :, 0], 0.0)
    eos = np.maximum(conc[:, :, 1], 0.0)
    porosity = np.exp(-(1.35 * hem + 1.10 * eos))
    return hem, eos, porosity


def compute_eosin_structure_tensor(eos: np.ndarray) -> tuple[np.ndarray, float]:
    """Returns 2D Eosin structure tensor [J_xx, J_xy, J_yy] and fiber anisotropy coherence kappa in [0, 1)."""
    gx = cv2.Sobel(eos, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(eos, cv2.CV_32F, 0, 1, ksize=3)
    j_xx = float(np.mean(gx * gx))
    j_xy = float(np.mean(gx * gy))
    j_yy = float(np.mean(gy * gy))
    tr = j_xx + j_yy + 1e-6
    coh = float(np.sqrt(max((j_xx - j_yy) ** 2 + 4.0 * j_xy * j_xy, 0.0)) / tr)
    return np.array([j_xx, j_xy, j_yy], dtype=np.float64), coh


def _nuclear_signal(rgb_patch: np.ndarray, hem_patch: np.ndarray | None = None) -> np.ndarray:
    """Combines Beer-Lambert Hematoxylin chromatin OD with chromatic contrast for uint8 Otsu/watershed."""
    hem = hem_patch if hem_patch is not None else deconvolve_he_beer_lambert(rgb_patch)[0]
    hem_u8 = np.clip(hem * (255.0 / max(float(np.percentile(hem, 99.5)), 0.45)), 0.0, 255.0).astype(np.uint8)
    hsv = cv2.cvtColor(rgb_patch, cv2.COLOR_RGB2HSV)
    chrom = cv2.addWeighted(hsv[:, :, 1], 0.55, 255 - hsv[:, :, 2], 0.45, 0)
    return cv2.addWeighted(hem_u8, 0.65, chrom, 0.35, 0)


def segment_patch_nuclei(
    rgb_patch: np.ndarray, um_per_px: float = 1.0, hem_patch: np.ndarray | None = None
) -> tuple[int, np.ndarray]:
    """Returns (nuclear_count, [neuronal, glial, vascular] fractions) via Hematoxylin-OD morphology."""
    sig = _nuclear_signal(rgb_patch, hem_patch)
    _, binary = cv2.threshold(cv2.GaussianBlur(sig, (3, 3), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    n_lbl, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    fallback = np.array([0.45, 0.45, 0.10], dtype=np.float64)
    if n_lbl <= 1:
        return 0, fallback

    areas = stats[1:, cv2.CC_STAT_AREA] * (um_per_px ** 2)
    keep = (areas >= 20.0) & (areas <= 1500.0)
    if not np.any(keep):
        return 0, fallback

    areas = areas[keep]
    w = np.maximum(stats[1:, cv2.CC_STAT_WIDTH][keep], 1.0)
    h = np.maximum(stats[1:, cv2.CC_STAT_HEIGHT][keep], 1.0)
    aspect = np.maximum(w, h) / np.minimum(w, h)
    ecc = np.sqrt(np.maximum(0.0, 1.0 - 1.0 / (aspect ** 2)))

    vasc = ecc > 0.78
    neur = (~vasc) & (areas >= 80.0)
    counts = np.array([np.sum(neur), np.sum((~vasc) & (~neur)), np.sum(vasc)], dtype=np.float64)
    return int(len(areas)), (counts + 0.15) / (counts.sum() + 0.45)


def extract_patch_biophysics(
    rgb_patch: np.ndarray, i0: np.ndarray | None = None
) -> tuple[np.ndarray, float, float, float, np.ndarray]:
    """Extracts 12-dim Beer-Lambert stain-physics vector + (porosity, hem_od, eosin_od, structure_tensor)."""
    hem, eos, por = deconvolve_he_beer_lambert(rgb_patch, i0=i0)
    st_vec, coh = compute_eosin_structure_tensor(eos)
    sig = _nuclear_signal(rgb_patch, hem)
    _, binary = cv2.threshold(cv2.GaussianBlur(sig, (3, 3), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    h = rgb_patch.shape[0]
    q1, q3 = h // 4, 3 * h // 4
    hem_mean, eos_mean, por_mean = float(hem.mean()), float(eos.mean()), float(por.mean())
    hem_core = float(hem[q1:q3, q1:q3].mean())
    eos_core = float(eos[q1:q3, q1:q3].mean())
    mean_rgb = rgb_patch.reshape(-1, 3).mean(axis=0) / 255.0
    hsv_v_std = float(cv2.cvtColor(rgb_patch, cv2.COLOR_RGB2HSV)[:, :, 2].std() / 255.0)

    he_feats = np.array([
        por_mean,
        float(por.std()),
        hem_mean,
        eos_mean,
        coh,
        float((binary > 0).mean()),
        hem_core - hem_mean,
        eos_core - eos_mean,
        *mean_rgb,
        hsv_v_std,
    ], dtype=np.float64)
    return he_feats, por_mean, hem_mean, eos_mean, st_vec


def patch_color_features(rgb_patch: np.ndarray) -> np.ndarray:
    """12-dim Beer-Lambert optical-density, porosity, fiber coherence, and chromatic feature vector."""
    return extract_patch_biophysics(rgb_patch)[0]


def extract_cpu_texture_embedding(rgb_patch: np.ndarray, i0: np.ndarray | None = None) -> np.ndarray:
    """64-dim Beer-Lambert H&E optical-density, structure-tensor, LAB/HSV, and multi-scale gradient embedding."""
    patch = cv2.resize(rgb_patch, (128, 128), interpolation=cv2.INTER_AREA)
    hem, eos, por = deconvolve_he_beer_lambert(patch, i0=i0)
    rgb = patch.astype(np.float32) / 255.0
    lab = cv2.cvtColor(patch, cv2.COLOR_RGB2LAB).astype(np.float32) / 255.0
    gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0

    stain_stack = np.stack([hem, eos, por], axis=-1)
    feats = []
    for arr in (stain_stack, rgb, lab):
        flat = arr.reshape(-1, 3)
        feats.extend([flat.mean(axis=0), flat.std(axis=0)])  # 3 * 6 = 18

    mask_in = np.zeros((128, 128), dtype=bool)
    mask_in[32:96, 32:96] = True
    for arr in (stain_stack, lab):
        c_in, c_out = arr[mask_in].mean(axis=0), arr[~mask_in].mean(axis=0)
        feats.extend([c_in, c_in - c_out])  # 2 * 6 = 12 (total 30)

    gx, gy = cv2.Sobel(eos, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(eos, cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.sqrt(gx * gx + gy * gy)
    lap = np.abs(cv2.Laplacian(hem, cv2.CV_32F, ksize=3))
    dog = np.abs(hem - cv2.GaussianBlur(hem, (9, 9), 2.0))
    st_vec, coh = compute_eosin_structure_tensor(eos)
    denom = max(float(st_vec[0] + st_vec[2]), 1e-6)
    feats.append(np.array([
        gmag.mean(), gmag.std(), np.percentile(gmag, 90),
        lap.mean(), lap.std(), np.percentile(lap, 90),
        dog.mean(), dog.std(), float(st_vec[0] / denom), float(st_vec[1] / denom), coh, float(por.mean()),
    ], dtype=np.float32))  # +12 = 42

    qs = [10, 25, 50, 75, 90, 95, 98]
    feats.extend([
        np.percentile(hem, qs).astype(np.float32),   # +7 = 49
        np.percentile(eos, qs).astype(np.float32),   # +7 = 56
        np.percentile(gray, [10, 25, 50, 75, 90, 95, 98, 99]).astype(np.float32),  # +8 = 64
    ])
    return np.concatenate(feats).astype(np.float64)


def crop_spot_patch(image_rgb: np.ndarray, x_px: float, y_px: float, half_size_px: float, out_px: int = 128) -> np.ndarray:
    h, w = image_rgb.shape[:2]
    r = max(int(round(half_size_px)), 4)
    cx, cy = int(round(x_px)), int(round(y_px))
    x0, x1, y0, y1 = cx - r, cx + r, cy - r, cy + r
    crop = image_rgb[max(0, y0) : min(h, y1), max(0, x0) : min(w, x1)]
    pads = (max(0, -y0), max(0, y1 - h), max(0, -x0), max(0, x1 - w))
    if any(pads):
        crop = cv2.copyMakeBorder(crop, *pads, cv2.BORDER_REFLECT_101)
    return cv2.resize(crop, (out_px, out_px), interpolation=cv2.INTER_AREA) if crop.shape[:2] != (out_px, out_px) else crop


@dataclass
class SlideVisionFeatures:
    n_tilde: np.ndarray
    strata: np.ndarray
    he_feats: np.ndarray
    plip_raw: np.ndarray
    porosity: np.ndarray
    hem_od: np.ndarray
    eosin_od: np.ndarray
    structure_tensor: np.ndarray


class OpenCVVisionExtractor:
    """Extracts Beer-Lambert stain-physics porosity, structure tensors, nuclear counts, and 64-d textures."""

    def __init__(self, patch_px: int = 128):
        self.patch_px = patch_px

    def extract_slide(
        self, image_rgb: np.ndarray, spot_xy_px: np.ndarray, spot_radius_px: float, um_per_px: float = 1.0
    ) -> SlideVisionFeatures:
        i0 = estimate_brightfield_i0(image_rgb)
        n = spot_xy_px.shape[0]
        n_27, n_45 = np.zeros(n), np.zeros(n)
        strata = np.zeros((n, 3), dtype=np.float64)
        he_feats = np.zeros((n, 12), dtype=np.float64)
        embs = np.zeros((n, 64), dtype=np.float64)
        porosity = np.zeros(n, dtype=np.float64)
        hem_od = np.zeros(n, dtype=np.float64)
        eosin_od = np.zeros(n, dtype=np.float64)
        st_arr = np.zeros((n, 3), dtype=np.float64)

        r27 = max(float(spot_radius_px), 6.0)
        r45 = r27 * (45.0 / 27.5)
        u27, u45 = um_per_px * (2.0 * r27 / self.patch_px), um_per_px * (2.0 * r45 / self.patch_px)

        for i in range(n):
            x_px, y_px = float(spot_xy_px[i, 0]), float(spot_xy_px[i, 1])
            p27 = crop_spot_patch(image_rgb, x_px, y_px, r27, self.patch_px)
            p45 = crop_spot_patch(image_rgb, x_px, y_px, r45, self.patch_px)
            hem27, _, _ = deconvolve_he_beer_lambert(p27, i0=i0)
            c27, st = segment_patch_nuclei(p27, um_per_px=u27, hem_patch=hem27)
            c45, _ = segment_patch_nuclei(p45, um_per_px=u45)
            n_27[i], n_45[i], strata[i] = max(float(c27), 1.0), max(float(c45), 1.0), st
            hf, por_i, hem_i, eos_i, st_i = extract_patch_biophysics(p27, i0=i0)
            he_feats[i] = hf
            porosity[i], hem_od[i], eosin_od[i], st_arr[i] = por_i, hem_i, eos_i, st_i
            embs[i] = extract_cpu_texture_embedding(p27, i0=i0)

        return SlideVisionFeatures(
            n_tilde=area_normalized_count(n_27, n_45),
            strata=strata,
            he_feats=he_feats,
            plip_raw=embs,
            porosity=porosity,
            hem_od=hem_od,
            eosin_od=eosin_od,
            structure_tensor=st_arr,
        )
