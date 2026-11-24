"""Modular H&E computer-vision extractors (CPU OpenCV default + optional Cellpose/PLIP plugins)."""

from __future__ import annotations

from dataclasses import dataclass
import math
import cv2
import numpy as np

from morpho_deconv.types import area_normalized_count


def _nuclear_signal(rgb_patch: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(rgb_patch, cv2.COLOR_RGB2HSV)
    return cv2.addWeighted(hsv[:, :, 1], 0.6, 255 - hsv[:, :, 2], 0.4, 0)


def segment_patch_nuclei(rgb_patch: np.ndarray, um_per_px: float = 1.0) -> tuple[int, np.ndarray]:
    """Extracts nuclear count and 3-stratum fractions [Neuronal, Glial, Vascular] from H&E."""
    sig = _nuclear_signal(rgb_patch)
    _, binary = cv2.threshold(cv2.GaussianBlur(sig, (3, 3), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    num_labels, _, stats_mat, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if num_labels <= 1:
        return 0, np.array([0.45, 0.45, 0.10], dtype=np.float64)

    areas = stats_mat[1:, cv2.CC_STAT_AREA] * (um_per_px ** 2)
    keep = (areas >= 20.0) & (areas <= 1500.0)
    if not np.any(keep):
        return 0, np.array([0.45, 0.45, 0.10], dtype=np.float64)

    areas = areas[keep]
    w_box = np.maximum(stats_mat[1:, cv2.CC_STAT_WIDTH][keep], 1.0)
    h_box = np.maximum(stats_mat[1:, cv2.CC_STAT_HEIGHT][keep], 1.0)
    aspect = np.maximum(w_box, h_box) / np.minimum(w_box, h_box)
    ecc = np.sqrt(np.maximum(0.0, 1.0 - 1.0 / (aspect ** 2)))

    vasc = ecc > 0.78
    neur = (~vasc) & (areas >= 80.0)
    glia = (~vasc) & (~neur)
    counts = np.array([np.sum(neur), np.sum(glia), np.sum(vasc)], dtype=np.float64)
    return int(len(areas)), (counts + 0.15) / (counts.sum() + 0.45)


def patch_color_features(rgb_patch: np.ndarray) -> np.ndarray:
    """Observable low-level H&E descriptors (8-dim): mean RGB, V-channel texture, nuclear area
    fraction, and center-vs-whole-patch RGB contrast (sensitive to focal eosinophilic pallor)."""
    hsv = cv2.cvtColor(rgb_patch, cv2.COLOR_RGB2HSV)
    sig = _nuclear_signal(rgb_patch)
    _, binary = cv2.threshold(cv2.GaussianBlur(sig, (3, 3), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mean_rgb = rgb_patch.reshape(-1, 3).mean(axis=0) / 255.0
    h = rgb_patch.shape[0]
    c0, c1 = h // 4, 3 * h // 4
    core = rgb_patch[c0:c1, c0:c1].reshape(-1, 3).mean(axis=0) / 255.0
    return np.array([*mean_rgb, hsv[:, :, 2].std() / 255.0, float((binary > 0).mean()), *(core - mean_rgb)], dtype=np.float64)


def extract_cpu_texture_embedding(rgb_patch: np.ndarray) -> np.ndarray:
    """CPU-fast 64-dim H&E morphology/texture embedding for real slides without external weights.

    Combines multi-color-space (RGB, HSV, CIELAB) moments, radial center-vs-ring contrast,
    Sobel/Laplacian spatial frequency energies, and quantile intensity histograms.
    """
    patch = cv2.resize(rgb_patch, (128, 128), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(patch, cv2.COLOR_RGB2HSV).astype(np.float32) / 255.0
    lab = cv2.cvtColor(patch, cv2.COLOR_RGB2LAB).astype(np.float32) / 255.0
    rgb = patch.astype(np.float32) / 255.0
    gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0

    feats: list[np.ndarray] = []
    # 1. Whole-patch RGB, HSV, LAB mean & std (18 dims)
    for arr in (rgb, hsv, lab):
        flat = arr.reshape(-1, 3)
        feats.append(flat.mean(axis=0))
        feats.append(flat.std(axis=0))

    # 2. Radial rings: inner core (32..96) vs outer ring RGB & LAB contrast (12 dims)
    mask_in = np.zeros((128, 128), dtype=bool)
    mask_in[32:96, 32:96] = True
    for arr in (rgb, lab):
        c_in = arr[mask_in].mean(axis=0)
        c_out = arr[~mask_in].mean(axis=0)
        feats.append(c_in)
        feats.append(c_in - c_out)

    # 3. Multi-scale Sobel & Laplacian edge energy (10 dims)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.sqrt(gx * gx + gy * gy)
    lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))
    gray_blur = cv2.GaussianBlur(gray, (9, 9), 2.0)
    dog = np.abs(gray - gray_blur)
    feats.append(np.array([
        gmag.mean(), gmag.std(), np.percentile(gmag, 90),
        lap.mean(), lap.std(), np.percentile(lap, 90),
        dog.mean(), dog.std(),
        float((gx * gx).mean() / max((gx * gx + gy * gy).mean(), 1e-6)),
        float((gx * gy).mean() / max((gx * gx + gy * gy).mean(), 1e-6)),
    ], dtype=np.float32))

    # 4. Hematoxylin/eosin intensity quantiles (16 dims)
    sig = _nuclear_signal(patch).astype(np.float32) / 255.0
    qs = [10, 25, 50, 75, 90, 95, 98, 99]
    feats.append(np.percentile(sig, qs).astype(np.float32))
    feats.append(np.percentile(gray, qs).astype(np.float32))

    # 5. Low-level color features (8 dims) -> total 18 + 12 + 10 + 16 + 8 = 64 dims
    feats.append(patch_color_features(patch).astype(np.float32))
    return np.concatenate(feats).astype(np.float64)


def crop_spot_patch(
    image_rgb: np.ndarray, x_px: float, y_px: float, half_size_px: float, out_px: int = 128
) -> np.ndarray:
    """Extracts a reflect-padded square RGB patch centered at `(x_px, y_px)`."""
    h, w = image_rgb.shape[:2]
    r = max(int(round(half_size_px)), 4)
    cx, cy = int(round(x_px)), int(round(y_px))
    x0, x1 = cx - r, cx + r
    y0, y1 = cy - r, cy + r

    pad_l = max(0, -x0)
    pad_t = max(0, -y0)
    pad_r = max(0, x1 - w)
    pad_b = max(0, y1 - h)

    crop = image_rgb[max(0, y0) : min(h, y1), max(0, x0) : min(w, x1)]
    if pad_l or pad_t or pad_r or pad_b:
        crop = cv2.copyMakeBorder(crop, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_REFLECT_101)
    if crop.shape[0] != out_px or crop.shape[1] != out_px:
        crop = cv2.resize(crop, (out_px, out_px), interpolation=cv2.INTER_AREA)
    return crop


@dataclass
class SlideVisionFeatures:
    n_tilde: np.ndarray
    strata: np.ndarray
    he_feats: np.ndarray
    plip_raw: np.ndarray


class OpenCVVisionExtractor:
    """Default zero-dependency CPU vision backend (HSV/Otsu nuclear morphometry + 64-d texture)."""

    def __init__(self, patch_px: int = 128):
        self.patch_px = patch_px

    def extract_slide(
        self,
        image_rgb: np.ndarray,
        spot_xy_px: np.ndarray,
        spot_radius_px: float,
        um_per_px: float = 1.0,
    ) -> SlideVisionFeatures:
        n = spot_xy_px.shape[0]
        n_27 = np.zeros(n, dtype=np.float64)
        n_45 = np.zeros(n, dtype=np.float64)
        strata = np.zeros((n, 3), dtype=np.float64)
        he_feats = np.zeros((n, 8), dtype=np.float64)
        embs = np.zeros((n, 64), dtype=np.float64)

        r27 = max(float(spot_radius_px), 6.0)
        r45 = r27 * (45.0 / 27.5)
        eff_um_per_px_27 = um_per_px * (2.0 * r27 / self.patch_px)
        eff_um_per_px_45 = um_per_px * (2.0 * r45 / self.patch_px)

        for i in range(n):
            x_px, y_px = float(spot_xy_px[i, 0]), float(spot_xy_px[i, 1])
            p27 = crop_spot_patch(image_rgb, x_px, y_px, r27, out_px=self.patch_px)
            p45 = crop_spot_patch(image_rgb, x_px, y_px, r45, out_px=self.patch_px)
            c27, st = segment_patch_nuclei(p27, um_per_px=eff_um_per_px_27)
            c45, _ = segment_patch_nuclei(p45, um_per_px=eff_um_per_px_45)
            n_27[i] = max(float(c27), 1.0)
            n_45[i] = max(float(c45), 1.0)
            strata[i] = st
            he_feats[i] = patch_color_features(p27)
            embs[i] = extract_cpu_texture_embedding(p27)

        return SlideVisionFeatures(
            n_tilde=area_normalized_count(n_27, n_45),
            strata=strata,
            he_feats=he_feats,
            plip_raw=embs,
        )


class CellposeSegmenter:
    """Optional plugin hook wrapping Cellpose (`pip install -e '.[vision]'`)."""

    def __init__(self, model_type: str = "nuclei", gpu: bool = False):
        try:
            from cellpose import models  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "Cellpose is an optional dependency. Install with: pip install -e '.[vision]'"
            ) from exc
        self._model = models.CellposeModel(gpu=gpu, model_type=model_type)

    def segment_patch(self, rgb_patch: np.ndarray, um_per_px: float = 1.0) -> tuple[int, np.ndarray]:
        masks, _, _ = self._model.eval(rgb_patch, channels=[0, 0])
        ids = np.unique(masks)
        ids = ids[ids > 0]
        if ids.size == 0:
            return 0, np.array([0.45, 0.45, 0.10], dtype=np.float64)
        counts = np.zeros(3, dtype=np.float64)
        for obj_id in ids:
            ys, xs = np.where(masks == obj_id)
            area = float(ys.size) * (um_per_px ** 2)
            w_box = max(float(xs.max() - xs.min() + 1), 1.0)
            h_box = max(float(ys.max() - ys.min() + 1), 1.0)
            aspect = max(w_box, h_box) / min(w_box, h_box)
            ecc = math.sqrt(max(0.0, 1.0 - 1.0 / (aspect ** 2)))
            if ecc > 0.78:
                counts[2] += 1.0
            elif area >= 80.0:
                counts[0] += 1.0
            else:
                counts[1] += 1.0
        return int(ids.size), (counts + 0.15) / (counts.sum() + 0.45)


class PLIPVisionEncoder:
    """Optional plugin hook wrapping HuggingFace PLIP (`vinid/plip`, `pip install -e '.[vision]'`)."""

    def __init__(self, model_id: str = "vinid/plip", device: str = "cpu"):
        try:
            from PIL import Image
            import torch
            from transformers import CLIPModel, CLIPProcessor  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "PLIP requires transformers + torch + pillow. Install with: pip install -e '.[vision]'"
            ) from exc
        self._Image = Image
        self._torch = torch
        self.device = device
        self.processor = CLIPProcessor.from_pretrained(model_id)
        self.model = CLIPModel.from_pretrained(model_id).to(device).eval()

    def encode_patches(self, patches: list[np.ndarray], batch_size: int = 32) -> np.ndarray:
        embs = []
        with self._torch.no_grad():
            for i in range(0, len(patches), batch_size):
                imgs = [self._Image.fromarray(p) for p in patches[i : i + batch_size]]
                inputs = self.processor(images=imgs, return_tensors="pt").to(self.device)
                feats = self.model.get_image_features(**inputs)
                feats = feats / feats.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                embs.append(feats.cpu().numpy().astype(np.float64))
        return np.vstack(embs)
