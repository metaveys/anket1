from __future__ import annotations

from typing import Any, Dict, List, Tuple

import cv2
import numpy as np


def calculate_fill_ratio(binary_patch: np.ndarray, margin_frac: float = 0.15) -> float:
    """Kenarları atarak iç bölge doluluk oranı."""
    if binary_patch.size == 0:
        return 0.0
    h, w = binary_patch.shape[:2]
    mx = int(w * margin_frac)
    my = int(h * margin_frac)
    inner = binary_patch[my : h - my, mx : w - mx] if h > 2 * my and w > 2 * mx else binary_patch
    if inner.size == 0:
        inner = binary_patch
    return float(np.count_nonzero(inner > 127)) / float(inner.size)


def calculate_stroke_density(gray_patch: np.ndarray, margin_frac: float = 0.15) -> float:
    """Canny kenar yoğunluğu — tik/çizgi için ipucu."""
    if gray_patch.size < 9:
        return 0.0
    h, w = gray_patch.shape[:2]
    mx = int(w * margin_frac)
    my = int(h * margin_frac)
    inner = gray_patch[my : h - my, mx : w - mx] if h > 2 * my and w > 2 * mx else gray_patch
    e = cv2.Canny(inner, 50, 150)
    return float(np.count_nonzero(e > 0)) / float(e.size)


def calculate_mark_confidence(
    fill_ratio: float,
    stroke_density: float,
    threshold: float,
    marked: bool,
) -> float:
    """Eski doluluk tabanlı güven (geriye dönük)."""
    if marked:
        headroom = min(1.0, (fill_ratio - threshold) / max(threshold, 0.05))
        stroke_bonus = min(0.35, stroke_density * 2.0)
        return float(min(1.0, 0.45 + 0.45 * headroom + stroke_bonus))
    inv = 1.0 - min(1.0, fill_ratio / max(threshold, 0.05))
    return float(0.5 + 0.5 * inv)


def inner_margin_fraction(width: int, height: int, normal: float = 0.15, small_roi: float = 0.10, small_min: int = 30) -> float:
    """Küçük ROI’de kenar etkisini azaltmak için margin oranı (eski yardımcı)."""
    return small_roi if min(width, height) < small_min else normal


def crop_inner_roi(
    roi: np.ndarray,
    margin_ratio: float = 0.25,
    min_margin: int = 4,
) -> np.ndarray:
    """Dış kenarı tamamen dışla; sadece merkez dikdörtgen analiz için."""
    if roi.size == 0:
        return roi
    h, w = roi.shape[:2]
    margin_x = max(int(w * margin_ratio), min_margin)
    margin_y = max(int(h * margin_ratio), min_margin)
    if w <= margin_x * 2 or h <= margin_y * 2:
        return roi
    return roi[margin_y : h - margin_y, margin_x : w - margin_x]


def _inner_margin_xy(
    w: int,
    h: int,
    margin_ratio: float,
    min_margin: int,
) -> Tuple[int, int]:
    margin_x = max(int(w * margin_ratio), min_margin)
    margin_y = max(int(h * margin_ratio), min_margin)
    if w <= margin_x * 2 or h <= margin_y * 2:
        return 0, 0
    return margin_x, margin_y


def apply_option_shape_pre_mask(gray: np.ndarray, option_shape: str) -> np.ndarray:
    """
    Daire/oval: çok hafif — asıl ayrım core + border_only ile yapılır.
    İsteğe bağlı: dış köşeleri açığa çek (baskı gölgesi).
    """
    s = (option_shape or "square").lower()
    if s not in ("circle", "oval"):
        return gray
    return gray


def _dark_ratio_adaptive(gray_region: np.ndarray, adaptive_block_size: int) -> float:
    if gray_region.size < 9:
        return 0.0
    blur = cv2.GaussianBlur(gray_region, (3, 3), 0)
    bs = adaptive_block_size if adaptive_block_size % 2 == 1 else adaptive_block_size + 1
    bs = max(3, bs)
    ath = cv2.adaptiveThreshold(
        blur,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        bs,
        2,
    )
    return float(np.count_nonzero(ath > 127)) / float(ath.size)


def _non_white_ratio(gray_region: np.ndarray) -> float:
    if gray_region.size < 4:
        return 0.0
    blur = cv2.GaussianBlur(gray_region, (3, 3), 0)
    return float(np.count_nonzero(blur < 245)) / float(blur.size)


def _edge_stroke_ratios(gray_region: np.ndarray) -> Tuple[float, float]:
    if gray_region.size < 9:
        return 0.0, 0.0
    blur = cv2.GaussianBlur(gray_region, (3, 3), 0)
    edges = cv2.Canny(blur, 45, 135)
    edge_d = float(np.count_nonzero(edges > 0)) / float(edges.size)
    k2 = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    grad = cv2.morphologyEx(blur, cv2.MORPH_GRADIENT, k2)
    stroke_d = float(np.count_nonzero(grad > 18)) / float(grad.size)
    return edge_d, stroke_d


def is_border_only_mark(gray: np.ndarray, config: Any) -> Tuple[bool, float, float]:
    """
    Koyu pikseller çoğunlukla dış halkada, merkez temiz mi? (basılı çerçeve / daire çizgisi)
    Döner: (border_only, border_dark_ratio, center_dark_ratio)
    """
    if gray.size < 9:
        return False, 0.0, 0.0
    h, w = gray.shape[:2]
    mx, my = _inner_margin_xy(w, h, float(config.inner_margin_ratio), int(config.min_inner_margin))
    if mx == 0 and my == 0:
        return False, 0.0, 0.0

    center = gray[my : h - my, mx : w - mx]
    if center.size < 4:
        return False, 0.0, 0.0

    bs = int(getattr(config, "adaptive_block_size", 11))

    strips: list[np.ndarray] = []
    if my > 0:
        strips.append(gray[0:my, :])
    if my > 0 and h - my < h:
        strips.append(gray[h - my : h, :])
    if mx > 0:
        strips.append(gray[my : h - my, 0:mx])
    if mx > 0:
        strips.append(gray[my : h - my, w - mx : w])

    border_pixels = 0
    border_dark = 0
    for s in strips:
        if s.size < 9:
            continue
        blur = cv2.GaussianBlur(s, (3, 3), 0)
        bbs = bs if bs % 2 == 1 else bs + 1
        ath = cv2.adaptiveThreshold(
            blur,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            max(3, bbs),
            2,
        )
        border_pixels += ath.size
        border_dark += int(np.count_nonzero(ath > 127))

    border_dark_ratio = float(border_dark) / float(border_pixels) if border_pixels else 0.0
    center_dark_ratio = _dark_ratio_adaptive(center, bs)

    bd_thr = float(getattr(config, "border_dark_threshold", 0.05))
    ct_thr = float(getattr(config, "border_only_center_threshold", 0.015))
    border_only = border_dark_ratio > bd_thr and center_dark_ratio < ct_thr
    return border_only, border_dark_ratio, center_dark_ratio


def crop_center_core(gray: np.ndarray, core_ratio: float = 0.2, min_side: int = 8) -> np.ndarray:
    """Orijinal ROI üzerinde çok merkezi küçük patch (basılı daire/halka genelde burayı boş bırakır)."""
    if gray.size == 0:
        return gray
    h, w = gray.shape[:2]
    cw = max(min_side, int(w * core_ratio))
    ch = max(min_side, int(h * core_ratio))
    x0 = max(0, (w - cw) // 2)
    y0 = max(0, (h - ch) // 2)
    return gray[y0 : y0 + ch, x0 : x0 + cw]


def compute_center_mark_metrics(inner_gray: np.ndarray, adaptive_block_size: int = 11) -> Dict[str, float]:
    """Sadece iç (merkez) ROI üzerinde metrikler — karar buradan."""
    empty = {
        "center_dark_ratio": 0.0,
        "center_non_white_ratio": 0.0,
        "center_edge_density": 0.0,
        "center_stroke_density": 0.0,
        "laplacian_variance": 0.0,
        "center_intensity": 0.0,
    }
    if inner_gray.size < 9:
        return {**empty, **{k: 0.0 for k in ("dark_pixel_ratio", "non_white_ratio", "edge_density", "stroke_density")}}
    blur = cv2.GaussianBlur(inner_gray, (3, 3), 0)
    bs = adaptive_block_size if adaptive_block_size % 2 == 1 else adaptive_block_size + 1
    bs = max(3, bs)
    ath = cv2.adaptiveThreshold(
        blur,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        bs,
        2,
    )
    cd = float(np.count_nonzero(ath > 127)) / float(ath.size)
    cnw = float(np.count_nonzero(blur < 245)) / float(blur.size)
    edges = cv2.Canny(blur, 45, 135)
    ced = float(np.count_nonzero(edges > 0)) / float(edges.size)
    k2 = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    grad = cv2.morphologyEx(blur, cv2.MORPH_GRADIENT, k2)
    csd = float(np.count_nonzero(grad > 18)) / float(grad.size)
    lapv = float(cv2.Laplacian(blur, cv2.CV_64F).var())
    ch, cw = blur.shape[:2]
    ry = max(1, ch // 5)
    rx = max(1, cw // 5)
    cy, cx = ch // 2, cw // 2
    y0, y1 = max(0, cy - ry), min(ch, cy + ry)
    x0, x1 = max(0, cx - rx), min(cw, cx + rx)
    center = blur[y0:y1, x0:x1]
    cint = float((255.0 - float(np.mean(center))) / 255.0) if center.size else 0.0
    out = {
        "center_dark_ratio": cd,
        "center_non_white_ratio": cnw,
        "center_edge_density": ced,
        "center_stroke_density": csd,
        "laplacian_variance": lapv,
        "center_intensity": cint,
        "dark_pixel_ratio": cd,
        "non_white_ratio": cnw,
        "edge_density": ced,
        "stroke_density": csd,
    }
    return out


def compute_core_mark_signal(gray_full: np.ndarray, adaptive_block_size: int, core_ratio: float = 0.2) -> Dict[str, float]:
    """İç margin öncesi, en merkezdeki küçük bölgede gerçekten iz var mı (düzgün dolu alan da yakalanır)."""
    core = crop_center_core(gray_full, core_ratio=core_ratio, min_side=8)
    if core.size < 9:
        return {
            "core_dark_ratio": 0.0,
            "core_non_white_ratio": 0.0,
            "core_edge_density": 0.0,
            "core_stroke_density": 0.0,
        }
    m = compute_center_mark_metrics(core, adaptive_block_size)
    return {
        "core_dark_ratio": m["center_dark_ratio"],
        "core_non_white_ratio": m["center_non_white_ratio"],
        "core_edge_density": m["center_edge_density"],
        "core_stroke_density": m["center_stroke_density"],
    }


def combined_mark_confidence(metrics: Dict[str, float]) -> float:
    """Birleşik güven; yalnızca merkez / iç ROI metrikleri kullanılır."""
    d = metrics.get("center_dark_ratio", metrics.get("dark_pixel_ratio", 0.0))
    nw = metrics.get("center_non_white_ratio", metrics.get("non_white_ratio", 0.0))
    e = metrics.get("center_edge_density", metrics.get("edge_density", 0.0))
    lap = metrics.get("laplacian_variance", 0.0)
    s = metrics.get("center_stroke_density", metrics.get("stroke_density", 0.0))
    c = metrics.get("center_intensity", 0.0)
    return float(
        min(
            1.0,
            d * 10.0
            + nw * 8.0
            + e * 12.0
            + min(lap / 100.0, 1.0) * 0.25
            + s * 10.0
            + c * 3.0,
        )
    )


def dampen_homogeneous_white_noise(inner_gray: np.ndarray, confidence: float) -> float:
    """Tamamen düz açık zemin — yanlış pozitifleri düşür."""
    if inner_gray.size < 4:
        return confidence
    std_g = float(np.std(inner_gray))
    mean_g = float(np.mean(inner_gray))
    if std_g < 5.0 and mean_g > 247.0:
        return confidence * 0.2
    if std_g < 8.0 and mean_g > 252.0:
        return confidence * 0.45
    return confidence


def render_border_region_image(gray: np.ndarray, margin_ratio: float, min_margin: int) -> np.ndarray:
    """Kenar şeritlerinin birleşik görüntüsü (debug)."""
    h, w = gray.shape[:2]
    mx, my = _inner_margin_xy(w, h, margin_ratio, min_margin)
    if mx == 0:
        return np.full((h, w), 255, dtype=np.uint8)
    out = np.full((h, w), 255, dtype=np.uint8)
    if my > 0:
        out[0:my, :] = gray[0:my, :]
    if my > 0:
        out[h - my : h, :] = gray[h - my : h, :]
    if mx > 0:
        out[my : h - my, 0:mx] = gray[my : h - my, 0:mx]
    if mx > 0:
        out[my : h - my, w - mx : w] = gray[my : h - my, w - mx : w]
    return out


def render_center_region_image(gray: np.ndarray, margin_ratio: float, min_margin: int) -> np.ndarray:
    """Merkez bölge kırpılmış (debug)."""
    inner = crop_inner_roi(gray, margin_ratio, min_margin)
    if inner.size == 0:
        return np.zeros((1, 1), dtype=np.uint8)
    return inner


def build_mark_debug_visuals(
    gray_original: np.ndarray,
    gray_for_pipeline: np.ndarray,
    inner_gray: np.ndarray,
    margin_ratio: float,
    min_margin: int,
    core_ratio: float = 0.22,
) -> Dict[str, np.ndarray]:
    """Manuel kontrol: orijinal, şekil sonrası, iç ROI, kenar, iç kırpım, merkez çekirdek."""
    core = crop_center_core(gray_for_pipeline, core_ratio=core_ratio, min_side=8)
    return {
        "debug_original": gray_original.copy(),
        "debug_after_shape": gray_for_pipeline.copy(),
        "debug_inner": inner_gray.copy() if inner_gray.size else np.zeros((1, 1), dtype=np.uint8),
        "debug_border": render_border_region_image(gray_for_pipeline, margin_ratio, min_margin),
        "debug_center": render_center_region_image(gray_for_pipeline, margin_ratio, min_margin),
        "debug_core": core.copy() if core.size else np.zeros((1, 1), dtype=np.uint8),
    }


def strip_debug_arrays(d: Dict[str, Any]) -> Dict[str, Any]:
    """JSON / serileştirme için ndarray kaldır."""
    return {k: v for k, v in d.items() if not isinstance(v, np.ndarray)}


def relative_option_weights(strengths: List[float], eps: float = 1e-9) -> List[float]:
    """Aynı sorudaki seçenekler arasında göreli pay (0–1, toplam ≈ 1)."""
    arr = np.maximum(np.array(strengths, dtype=np.float64), 0.0)
    s = float(arr.sum()) + eps
    return (arr / s).tolist()


def minmax_relative_scores(values: List[float], eps: float = 1e-6) -> List[float]:
    """Listeyi min-max ile 0..1 aralığına normalize eder."""
    if not values:
        return []
    arr = np.array(values, dtype=np.float64)
    mn = float(arr.min())
    mx = float(arr.max())
    den = (mx - mn) + float(eps)
    return ((arr - mn) / den).tolist()


# Geriye dönük isim
def compute_mark_metrics(inner_gray: np.ndarray, adaptive_block_size: int = 11) -> Dict[str, float]:
    return compute_center_mark_metrics(inner_gray, adaptive_block_size)
