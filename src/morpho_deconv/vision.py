"""OpenCV H&E nuclear morphometry and 64-d patch texture extraction."""

from __future__ import annotations

from dataclasses import dataclass
import cv2
import numpy as np

from morpho_deconv.types import area_normalized_count


def _nuclear_signal(rgb_patch: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(rgb_patch, cv2.COLOR_RGB2HSV)
    return cv2.addWeighted(hsv[:, :, 1], 0.6, 255 - hsv[:, :, 2], 0.4, 0)


def segment_patch_nuclei(rgb_patch: np.ndarray, um_per_px: float = 1.0) -> tuple[int, np.ndarray]:
    """Returns (nuclear_count, [neuronal, glial, vascular] fractions) via HSV/Otsu morphology."""
    sig = _nuclear_signal(rgb_patch)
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


def patch_color_features(rgb_patch: np.ndarray) -> np.ndarray:
    """8-dim RGB, V-std, nuclear area fraction, and center-minus-whole RGB contrast."""
    hsv = cv2.cvtColor(rgb_patch, cv2.COLOR_RGB2HSV)
    sig = _nuclear_signal(rgb_patch)
    _, binary = cv2.threshold(cv2.GaussianBlur(sig, (3, 3), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mean_rgb = rgb_patch.reshape(-1, 3).mean(axis=0) / 255.0
    h = rgb_patch.shape[0]
    core = rgb_patch[h // 4 : 3 * h // 4, h // 4 : 3 * h // 4].reshape(-1, 3).mean(axis=0) / 255.0
    return np.array([*mean_rgb, hsv[:, :, 2].std() / 255.0, float((binary > 0).mean()), *(core - mean_rgb)], dtype=np.float64)


def extract_cpu_texture_embedding(rgb_patch: np.ndarray) -> np.ndarray:
    """64-dim RGB/HSV/LAB moments, radial contrast, edge energy, and intensity quantiles."""
    patch = cv2.resize(rgb_patch, (128, 128), interpolation=cv2.INTER_AREA)
    rgb = patch.astype(np.float32) / 255.0
    hsv = cv2.cvtColor(patch, cv2.COLOR_RGB2HSV).astype(np.float32) / 255.0
    lab = cv2.cvtColor(patch, cv2.COLOR_RGB2LAB).astype(np.float32) / 255.0
    gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0

    feats = []
    for arr in (rgb, hsv, lab):
        flat = arr.reshape(-1, 3)
        feats.extend([flat.mean(axis=0), flat.std(axis=0)])

    mask_in = np.zeros((128, 128), dtype=bool)
    mask_in[32:96, 32:96] = True
    for arr in (rgb, lab):
        c_in, c_out = arr[mask_in].mean(axis=0), arr[~mask_in].mean(axis=0)
        feats.extend([c_in, c_in - c_out])

    gx, gy = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.sqrt(gx * gx + gy * gy)
    lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))
    dog = np.abs(gray - cv2.GaussianBlur(gray, (9, 9), 2.0))
    denom = max(float((gx * gx + gy * gy).mean()), 1e-6)
    feats.append(np.array([
        gmag.mean(), gmag.std(), np.percentile(gmag, 90),
        lap.mean(), lap.std(), np.percentile(lap, 90),
        dog.mean(), dog.std(), float((gx * gx).mean() / denom), float((gx * gy).mean() / denom),
    ], dtype=np.float32))

    qs = [10, 25, 50, 75, 90, 95, 98, 99]
    sig = _nuclear_signal(patch).astype(np.float32) / 255.0
    feats.extend([
        np.percentile(sig, qs).astype(np.float32),
        np.percentile(gray, qs).astype(np.float32),
        patch_color_features(patch).astype(np.float32),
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


class OpenCVVisionExtractor:
    """Extracts nuclear counts, 3-stratum fractions, color stats, and 64-d textures from H&E."""

    def __init__(self, patch_px: int = 128):
        self.patch_px = patch_px

    def extract_slide(
        self, image_rgb: np.ndarray, spot_xy_px: np.ndarray, spot_radius_px: float, um_per_px: float = 1.0
    ) -> SlideVisionFeatures:
        n = spot_xy_px.shape[0]
        n_27, n_45 = np.zeros(n), np.zeros(n)
        strata, he_feats, embs = np.zeros((n, 3)), np.zeros((n, 8)), np.zeros((n, 64))
        r27 = max(float(spot_radius_px), 6.0)
        r45 = r27 * (45.0 / 27.5)
        u27, u45 = um_per_px * (2.0 * r27 / self.patch_px), um_per_px * (2.0 * r45 / self.patch_px)

        for i in range(n):
            x_px, y_px = float(spot_xy_px[i, 0]), float(spot_xy_px[i, 1])
            p27 = crop_spot_patch(image_rgb, x_px, y_px, r27, self.patch_px)
            p45 = crop_spot_patch(image_rgb, x_px, y_px, r45, self.patch_px)
            c27, st = segment_patch_nuclei(p27, um_per_px=u27)
            c45, _ = segment_patch_nuclei(p45, um_per_px=u45)
            n_27[i], n_45[i], strata[i] = max(float(c27), 1.0), max(float(c45), 1.0), st
            he_feats[i] = patch_color_features(p27)
            embs[i] = extract_cpu_texture_embedding(p27)

        return SlideVisionFeatures(area_normalized_count(n_27, n_45), strata, he_feats, embs)
