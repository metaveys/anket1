"""Boş şablon ROI ile dolu form ROI farkına dayalı işaret tespiti."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np

from app.core.image_processor import normalize_roi_for_subtraction


def align_roi_to_reference(
    reference_roi: np.ndarray,
    filled_roi: np.ndarray,
    max_shift: int = 4,
) -> Tuple[np.ndarray, np.ndarray]:
    """±max_shift piksel kaydırarak en düşük ortalama absdiff hizalamasını seçer."""
    ref = reference_roi
    if ref.ndim > 2:
        ref = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY)
    fil = filled_roi
    if fil.ndim > 2:
        fil = cv2.cvtColor(fil, cv2.COLOR_BGR2GRAY)
    h, w = ref.shape[:2]
    if fil.shape[:2] != (h, w):
        fil = cv2.resize(fil, (w, h), interpolation=cv2.INTER_AREA)
    best_dx, best_dy = 0, 0
    best_score = float("inf")
    for dy in range(-max_shift, max_shift + 1):
        for dx in range(-max_shift, max_shift + 1):
            m = np.float32([[1, 0, float(dx)], [0, 1, float(dy)]])
            warped = cv2.warpAffine(fil, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            score = float(np.mean(cv2.absdiff(ref, warped)))
            if score < best_score:
                best_score = score
                best_dx, best_dy = dx, dy
    m = np.float32([[1, 0, float(best_dx)], [0, 1, float(best_dy)]])
    aligned = cv2.warpAffine(fil, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return ref, aligned


def _match_mean_brightness(ref: np.ndarray, fil: np.ndarray) -> np.ndarray:
    rf = ref.astype(np.float32)
    ff = fil.astype(np.float32)
    mr, mf = float(np.mean(rf)), float(np.mean(ff))
    if mf > 1e-3:
        ff = ff * (mr / mf)
    return np.clip(ff, 0, 255).astype(np.uint8)


def _inner_mask(shape: Tuple[int, int], margin_ratio: float, min_margin: int) -> np.ndarray:
    h, w = shape
    mx = max(int(w * margin_ratio), min_margin)
    my = max(int(h * margin_ratio), min_margin)
    m = np.zeros((h, w), dtype=np.uint8)
    if w <= 2 * mx or h <= 2 * my:
        m[:] = 255
        return m
    m[my : h - my, mx : w - mx] = 255
    return m


def _max_shift_from_config(config: Any, max_shift: Optional[int]) -> int:
    if max_shift is not None:
        return int(max_shift)
    return int(getattr(config, "roi_align_max_shift", 4))


def _diff_to_inner_binary(diff: np.ndarray, margin_ratio: float, min_m: int, config: Any) -> np.ndarray:
    """Normalize + sabit eşik (25): tpl sinyalini deterministik üretir."""
    diff_b = cv2.GaussianBlur(diff, (3, 3), 0)
    _, th = cv2.threshold(diff_b, 25, 255, cv2.THRESH_BINARY)
    k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    th = cv2.dilate(th, k_dil, iterations=1)
    th = cv2.morphologyEx(th, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2)), iterations=1)
    mask = _inner_mask(th.shape[:2], margin_ratio, min_m)
    return cv2.bitwise_and(th, th, mask=mask)


def template_subtraction_with_aligned(
    reference_roi: np.ndarray,
    filled_roi: np.ndarray,
    config: Any,
    max_shift: Optional[int] = None,
    include_debug: bool = False,
) -> Tuple[Dict[str, Any], np.ndarray]:
    """
    (sonuç_sözlüğü, hizalanmış_dolu_roi_gray).
    Unicode yolları dışında; ROI ndarray ile çalışır.
    """
    empty = {
        "marked": False,
        "confidence": 0.0,
        "method": "template_subtraction",
        "diff_pixel_ratio": 0.0,
        "diff_contour_area": 0.0,
        "diff_stroke_density": 0.0,
        "reason": "no_difference_from_blank_template",
        "decision_reason": "no_difference_from_blank_template",
    }
    z = np.zeros((1, 1), dtype=np.uint8)
    if reference_roi is None or filled_roi is None or reference_roi.size < 4 or filled_roi.size < 4:
        return {**empty, "reason": "empty", "decision_reason": "no_difference_from_blank_template"}, z

    ref = normalize_roi_for_subtraction(reference_roi)
    fil = normalize_roi_for_subtraction(filled_roi)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    ref = clahe.apply(cv2.GaussianBlur(ref, (3, 3), 0))
    fil = clahe.apply(cv2.GaussianBlur(fil, (3, 3), 0))
    ms = _max_shift_from_config(config, max_shift)
    ref, fil = align_roi_to_reference(ref, fil, max_shift=ms)
    fil = _match_mean_brightness(ref, fil)

    diff = cv2.absdiff(ref, fil)
    margin_ratio = float(getattr(config, "subtract_inner_margin", 0.15))
    min_m = int(getattr(config, "min_inner_margin", 4))
    inner = _diff_to_inner_binary(diff, margin_ratio, min_m, config)

    mask = _inner_mask(inner.shape[:2], margin_ratio, min_m)
    area_total = float(np.count_nonzero(mask > 0))
    if area_total < 1:
        area_total = float(max(inner.size, 1))
    nz = int(np.count_nonzero(cv2.bitwise_and(inner, mask) > 127))
    diff_pixel_ratio = float(nz) / area_total

    contours, _ = cv2.findContours(inner, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    diff_contour_area = 0.0
    for c in contours:
        a = float(cv2.contourArea(c))
        if a >= 1.5:
            diff_contour_area += a

    edges = cv2.Canny(inner, 35, 100)
    diff_stroke_density = float(np.count_nonzero(edges > 0)) / float(edges.size) if edges.size else 0.0

    thr_p = float(getattr(config, "diff_pixel_ratio_threshold", 0.015))
    thr_a = float(getattr(config, "diff_contour_area_threshold", 8.0))
    thr_s = float(getattr(config, "diff_stroke_density_threshold", 0.01))
    min_conf = float(getattr(config, "min_mark_confidence", 0.12))

    hit = diff_pixel_ratio > thr_p or diff_contour_area > thr_a or diff_stroke_density > thr_s
    conf = float(
        min(
            1.0,
            diff_pixel_ratio * 18.0
            + diff_stroke_density * 14.0
            + min(diff_contour_area / 100.0, 1.0) * 0.35,
        )
    )
    marked = bool(hit and conf >= min_conf)
    decision_reason = "no_difference_from_blank_template"

    if marked:
        core_margin = float(getattr(config, "subtraction_core_margin_ratio", 0.38))
        core_min = float(getattr(config, "subtraction_core_min_diff_ratio", 0.004))
        border_max_dp = float(getattr(config, "subtraction_border_only_max_diff_ratio", 0.048))
        tight_m = _inner_mask(inner.shape[:2], core_margin, max(2, min_m))
        tht = cv2.bitwise_and(inner, inner, mask=tight_m)
        ta = float(np.count_nonzero(tight_m > 0))
        tight_ratio = float(np.count_nonzero(tht > 127)) / max(ta, 1.0)
        if tight_ratio < core_min and diff_pixel_ratio < border_max_dp:
            marked = False
            decision_reason = "only_printed_border_detected"
        else:
            decision_reason = "new_user_mark_detected"
    elif hit:
        decision_reason = "no_difference_from_blank_template"
    else:
        decision_reason = "no_difference_from_blank_template"

    corr = 0.0
    if ref.size > 4:
        c = float(np.corrcoef(ref.flatten(), fil.flatten())[0, 1])
        if np.isfinite(c):
            corr = c
    out: Dict[str, Any] = {
        "marked": marked,
        "confidence": conf,
        "method": "template_subtraction",
        "diff_pixel_ratio": diff_pixel_ratio,
        "diff_contour_area": diff_contour_area,
        "diff_stroke_density": diff_stroke_density,
        "alignment_correlation": float(corr),
        "reason": decision_reason,
        "decision_reason": decision_reason,
    }
    if include_debug:
        out["debug_diff"] = inner
        out["debug_reference_sub"] = ref
        out["debug_filled_aligned"] = fil
        out["debug_difference_roi"] = inner
    return out, fil


def detect_mark_by_template_subtraction(
    reference_roi: np.ndarray,
    filled_roi: np.ndarray,
    config: Any,
    max_shift: Optional[int] = None,
    include_debug: bool = False,
) -> Dict[str, Any]:
    """
    Karar yalnızca boş referans ile dolu ROI farkına dayanır (dolu ROI’nin “koyuluğu” tek başına kullanılmaz).

    decision_reason:
    - new_user_mark_detected: boşa göre anlamlı yeni iz
    - no_difference_from_blank_template: fark yok veya güven eşiğinin altında
    - only_printed_border_detected: fark çoğunlukla dış çerçeve/kenar hizası, merkezde iz yok
    """
    out, _fil = template_subtraction_with_aligned(
        reference_roi, filled_roi, config, max_shift=max_shift, include_debug=include_debug
    )
    return out


def strip_subtraction_debug(d: Dict[str, Any]) -> Dict[str, Any]:
    skip = {"debug_diff", "debug_reference", "debug_reference_sub", "debug_filled_aligned", "debug_difference_roi"}
    return {k: v for k, v in d.items() if k not in skip}
