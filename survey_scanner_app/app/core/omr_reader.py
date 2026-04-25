from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from app.core.confidence_calculator import (
    apply_option_shape_pre_mask,
    build_mark_debug_visuals,
    combined_mark_confidence,
    compute_center_mark_metrics,
    compute_core_mark_signal,
    crop_inner_roi,
    dampen_homogeneous_white_noise,
    is_border_only_mark,
    minmax_relative_scores,
    strip_debug_arrays,
)
from app.core.form_template import FormTemplate
from app.core.image_alignment import align_to_template, template_corners_to_quad
from app.core.image_processor import crop_region, imread_unicode, preprocess_pipeline, preprocess_roi
from app.core.image_quality import validate_image_quality
from app.core.rotation_detector import auto_detect_rotation, fix_exif_orientation
from app.core.template_subtraction import detect_mark_by_template_subtraction, template_subtraction_with_aligned
from app.models.answer import AnswerStatus, CellReading
from app.models.page_template import PageTemplate
from app.models.question import OptionBox, Question
from app.models.survey_result import FormReadingStatus, SurveyResult


@dataclass
class MarkDetectionConfig:
    """Kenar çizgisi yok sayılır; karar yalnızca iç / merkez ROI metriklerinden."""

    inner_margin_ratio: float = 0.25
    min_inner_margin: int = 4
    inner_margin_normal: float = 0.25
    inner_margin_small: float = 0.10
    small_roi_px: int = 30
    center_dark_threshold: float = 0.012
    center_non_white_threshold: float = 0.02
    center_edge_threshold: float = 0.008
    center_stroke_threshold: float = 0.006
    border_dark_threshold: float = 0.05
    border_only_center_threshold: float = 0.015
    min_mark_confidence: float = 0.12
    adaptive_block_size: int = 11
    core_region_ratio: float = 0.22
    core_dark_threshold: float = 0.006
    core_non_white_threshold: float = 0.02
    core_edge_threshold: float = 0.006
    core_stroke_threshold: float = 0.005
    thr_dark: float = 0.012
    thr_non_white: float = 0.02
    thr_edge: float = 0.008
    thr_stroke: float = 0.006
    thr_laplacian: float = 20.0
    thr_center: float = 0.04
    strong_confidence_floor: float = 0.22
    subtract_inner_margin: float = 0.15
    diff_pixel_ratio_threshold: float = 0.015
    diff_contour_area_threshold: float = 8.0
    diff_stroke_density_threshold: float = 0.01
    subtraction_core_margin_ratio: float = 0.38
    subtraction_core_min_diff_ratio: float = 0.004
    subtraction_border_only_max_diff_ratio: float = 0.048
    roi_align_max_shift: int = 4


def mark_config_from_dict(d: Dict[str, Any]) -> MarkDetectionConfig:
    """project.json reading_options içinden MarkDetectionConfig üretir."""
    base = MarkDetectionConfig()
    inner_r = float(
        d.get(
            "inner_margin_ratio",
            d.get("inner_margin_normal", base.inner_margin_ratio),
        )
    )
    return MarkDetectionConfig(
        inner_margin_ratio=inner_r,
        min_inner_margin=int(d.get("min_inner_margin", base.min_inner_margin)),
        inner_margin_normal=float(d.get("inner_margin_normal", inner_r)),
        inner_margin_small=float(d.get("inner_margin_small", base.inner_margin_small)),
        small_roi_px=int(d.get("small_roi_px", base.small_roi_px)),
        center_dark_threshold=float(d.get("center_dark_threshold", d.get("thr_dark", base.center_dark_threshold))),
        center_non_white_threshold=float(
            d.get("center_non_white_threshold", d.get("thr_non_white", base.center_non_white_threshold))
        ),
        center_edge_threshold=float(d.get("center_edge_threshold", d.get("thr_edge", base.center_edge_threshold))),
        center_stroke_threshold=float(
            d.get("center_stroke_threshold", d.get("thr_stroke", base.center_stroke_threshold))
        ),
        border_dark_threshold=float(d.get("border_dark_threshold", base.border_dark_threshold)),
        border_only_center_threshold=float(
            d.get("border_only_center_threshold", base.border_only_center_threshold)
        ),
        min_mark_confidence=float(d.get("min_mark_confidence", d.get("minimum_confidence", base.min_mark_confidence))),
        adaptive_block_size=int(d.get("adaptive_block_size", base.adaptive_block_size)),
        core_region_ratio=float(d.get("core_region_ratio", base.core_region_ratio)),
        core_dark_threshold=float(d.get("core_dark_threshold", base.core_dark_threshold)),
        core_non_white_threshold=float(d.get("core_non_white_threshold", base.core_non_white_threshold)),
        core_edge_threshold=float(d.get("core_edge_threshold", base.core_edge_threshold)),
        core_stroke_threshold=float(d.get("core_stroke_threshold", base.core_stroke_threshold)),
        thr_dark=float(d.get("thr_dark", base.thr_dark)),
        thr_non_white=float(d.get("thr_non_white", base.thr_non_white)),
        thr_edge=float(d.get("thr_edge", base.thr_edge)),
        thr_stroke=float(d.get("thr_stroke", base.thr_stroke)),
        thr_laplacian=float(d.get("thr_laplacian", base.thr_laplacian)),
        thr_center=float(d.get("thr_center", base.thr_center)),
        strong_confidence_floor=float(d.get("strong_confidence_floor", base.strong_confidence_floor)),
        subtract_inner_margin=float(d.get("subtract_inner_margin", base.subtract_inner_margin)),
        diff_pixel_ratio_threshold=float(d.get("diff_pixel_ratio_threshold", base.diff_pixel_ratio_threshold)),
        diff_contour_area_threshold=float(d.get("diff_contour_area_threshold", base.diff_contour_area_threshold)),
        diff_stroke_density_threshold=float(
            d.get("diff_stroke_density_threshold", base.diff_stroke_density_threshold)
        ),
        subtraction_core_margin_ratio=float(
            d.get("subtraction_core_margin_ratio", base.subtraction_core_margin_ratio)
        ),
        subtraction_core_min_diff_ratio=float(
            d.get("subtraction_core_min_diff_ratio", base.subtraction_core_min_diff_ratio)
        ),
        subtraction_border_only_max_diff_ratio=float(
            d.get("subtraction_border_only_max_diff_ratio", base.subtraction_border_only_max_diff_ratio)
        ),
        roi_align_max_shift=int(d.get("roi_align_max_shift", base.roi_align_max_shift)),
    )


@dataclass
class ReadPipelineOptions:
    threshold: float = 0.18
    min_confidence_review: float = 0.8
    blur_warn_below: float = 80.0
    auto_rotate: bool = True
    auto_perspective: bool = True
    manual_corners: Optional[List[Tuple[float, float]]] = None
    mark: MarkDetectionConfig = field(default_factory=MarkDetectionConfig)
    template_root: Optional[Path] = None
    minimum_answer_score: float = 0.04
    clear_gap_threshold: float = 0.06
    multi_gap_threshold: float = 0.02
    score_w_template: float = 0.70
    score_w_inner: float = 0.20
    score_w_relative: float = 0.10
    noise_std_threshold: float = 0.008


def read_pipeline_options_from_dict(
    ro: Dict[str, Any],
    threshold: float,
    template_root: Optional[Path],
    manual_corners: Optional[List[Tuple[float, float]]] = None,
) -> ReadPipelineOptions:
    return ReadPipelineOptions(
        threshold=float(threshold),
        min_confidence_review=float(ro.get("min_confidence_review", 0.8)),
        blur_warn_below=float(ro.get("blur_warn_below", 80.0)),
        auto_rotate=bool(ro.get("auto_rotate", True)),
        auto_perspective=bool(ro.get("auto_perspective", True)),
        manual_corners=manual_corners,
        mark=mark_config_from_dict(ro),
        template_root=template_root,
        minimum_answer_score=float(ro.get("minimum_answer_score", 0.04)),
        clear_gap_threshold=float(ro.get("clear_gap_threshold", 0.06)),
        multi_gap_threshold=float(ro.get("multi_gap_threshold", 0.02)),
        score_w_template=float(ro.get("score_w_template", 0.70)),
        score_w_inner=float(ro.get("score_w_inner", 0.20)),
        score_w_relative=float(ro.get("score_w_relative", 0.10)),
        noise_std_threshold=float(ro.get("noise_std_threshold", 0.008)),
    )


def detect_any_mark(
    roi_gray: np.ndarray,
    config: MarkDetectionConfig,
    option_shape: str = "square",
    include_debug_visuals: bool = False,
) -> Dict[str, Any]:
    """
    Sadece kutunun içindeki kullanıcı işaretini algılar; basılı çerçeve / daire çizgisi işaret sayılmaz.
    """
    if roi_gray is None or roi_gray.size < 4:
        return _empty_option_dict(0, reason="empty")

    gray0 = roi_gray if len(roi_gray.shape) == 2 else cv2.cvtColor(roi_gray, cv2.COLOR_BGR2GRAY)
    gray = preprocess_roi(gray0)
    gray_focus = apply_option_shape_pre_mask(gray, option_shape)

    border_only, border_dark_ratio, pre_center_dark = is_border_only_mark(gray_focus, config)
    if border_only:
        out = _empty_option_dict(0, reason="border_only")
        out["method"] = "inner_roi"
        out["decision_reason"] = "only_printed_border_detected"
        out["border_dark_ratio"] = float(border_dark_ratio)
        out["pre_center_dark_ratio"] = float(pre_center_dark)
        if include_debug_visuals:
            inner_try = crop_inner_roi(gray_focus, config.inner_margin_ratio, config.min_inner_margin)
            dbg = build_mark_debug_visuals(
                gray0,
                gray_focus,
                inner_try,
                config.inner_margin_ratio,
                config.min_inner_margin,
                core_ratio=float(getattr(config, "core_region_ratio", 0.22)),
            )
            out.update(dbg)
        return out

    inner = crop_inner_roi(gray_focus, config.inner_margin_ratio, config.min_inner_margin)
    if inner.size < 9:
        inner = gray_focus

    metrics = compute_center_mark_metrics(inner, config.adaptive_block_size)
    conf = combined_mark_confidence(metrics)
    conf = dampen_homogeneous_white_noise(inner, conf)

    center_hit = (
        metrics["center_dark_ratio"] > config.center_dark_threshold
        or metrics["center_non_white_ratio"] > config.center_non_white_threshold
        or metrics["center_edge_density"] > config.center_edge_threshold
        or metrics["center_stroke_density"] > config.center_stroke_threshold
    )

    core_sig = compute_core_mark_signal(
        gray_focus,
        config.adaptive_block_size,
        core_ratio=float(getattr(config, "core_region_ratio", 0.22)),
    )
    core_hit = (
        core_sig["core_dark_ratio"] > config.core_dark_threshold
        or core_sig["core_non_white_ratio"] > config.core_non_white_threshold
        or core_sig["core_edge_density"] > config.core_edge_threshold
        or core_sig["core_stroke_density"] > config.core_stroke_threshold
    )

    marked = bool(center_hit and core_hit and conf >= config.min_mark_confidence)
    if marked:
        reason = "user_mark"
    elif center_hit and not core_hit:
        reason = "no_core_signal"
    elif center_hit and conf < config.min_mark_confidence:
        reason = "low_confidence"
    else:
        reason = "empty"

    if marked:
        decision_reason_inner = "inner_roi_heuristic_mark"
    else:
        decision_reason_inner = "inner_roi_heuristic_no_mark"

    out: Dict[str, Any] = {
        "value": 0,
        "marked": marked,
        "confidence": float(conf),
        "reason": reason,
        "border_dark_ratio": float(border_dark_ratio),
        "pre_center_dark_ratio": float(pre_center_dark),
        "center_dark_ratio": metrics["center_dark_ratio"],
        "center_non_white_ratio": metrics["center_non_white_ratio"],
        "center_edge_density": metrics["center_edge_density"],
        "center_stroke_density": metrics["center_stroke_density"],
        "laplacian_variance": metrics["laplacian_variance"],
        "center_intensity": metrics["center_intensity"],
        "dark_pixel_ratio": metrics["dark_pixel_ratio"],
        "non_white_ratio": metrics["non_white_ratio"],
        "edge_density": metrics["edge_density"],
        "stroke_density": metrics["stroke_density"],
        "trigger_any": bool(center_hit),
        "core_dark_ratio": float(core_sig["core_dark_ratio"]),
        "core_non_white_ratio": float(core_sig["core_non_white_ratio"]),
        "core_edge_density": float(core_sig["core_edge_density"]),
        "core_stroke_density": float(core_sig["core_stroke_density"]),
        "method": "inner_roi",
        "decision_reason": decision_reason_inner,
    }

    if include_debug_visuals:
        out.update(
            build_mark_debug_visuals(
                gray0,
                gray_focus,
                inner,
                config.inner_margin_ratio,
                config.min_inner_margin,
                core_ratio=float(getattr(config, "core_region_ratio", 0.22)),
            )
        )

    return out


def _empty_option_dict(val: int, reason: str = "empty") -> Dict[str, Any]:
    return {
        "value": val,
        "marked": False,
        "confidence": 0.0,
        "reason": reason,
        "border_dark_ratio": 0.0,
        "pre_center_dark_ratio": 0.0,
        "center_dark_ratio": 0.0,
        "center_non_white_ratio": 0.0,
        "center_edge_density": 0.0,
        "center_stroke_density": 0.0,
        "laplacian_variance": 0.0,
        "center_intensity": 0.0,
        "dark_pixel_ratio": 0.0,
        "non_white_ratio": 0.0,
        "edge_density": 0.0,
        "stroke_density": 0.0,
        "trigger_any": False,
        "core_dark_ratio": 0.0,
        "core_non_white_ratio": 0.0,
        "core_edge_density": 0.0,
        "core_stroke_density": 0.0,
        "method": "",
        "decision_reason": "no_difference_from_blank_template",
    }


def _template_score_01(raw: Dict[str, Any]) -> float:
    dp = float(raw.get("diff_pixel_ratio", 0.0))
    ds = float(raw.get("diff_stroke_density", 0.0))
    da = float(raw.get("diff_contour_area", 0.0))
    return float(min(1.0, dp * 14.0 + ds * 12.0 + min(da / 95.0, 1.0) * 0.38))


def _inner_score_01(d: Dict[str, Any]) -> float:
    c = float(d.get("confidence", 0.0))
    trig = 0.035 if d.get("trigger_any") else 0.0
    c = float(max(0.0, min(0.6, c)))
    return float(min(0.6, c * 0.92 + trig))


def _shrink_roi_center(roi: np.ndarray, ratio: float = 0.6) -> np.ndarray:
    if roi is None or roi.size < 4:
        return roi
    h, w = roi.shape[:2]
    dx = int(w * (1.0 - ratio) / 2.0)
    dy = int(h * (1.0 - ratio) / 2.0)
    x0 = max(0, dx)
    y0 = max(0, dy)
    x1 = max(x0 + 1, w - dx)
    y1 = max(y0 + 1, h - dy)
    return roi[y0:y1, x0:x1]


def _rects_intersect(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> bool:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    return not (ax + aw <= bx or bx + bw <= ax or ay + ah <= by or by + bh <= ay)


def _option_crop_ratios(options: List[OptionBox], default_ratio: float = 0.8) -> Dict[int, float]:
    ratios: Dict[int, float] = {int(o.value): float(default_ratio) for o in options}
    rects = {int(o.value): (int(o.x), int(o.y), int(o.w), int(o.h)) for o in options}
    vals = [int(o.value) for o in options]
    for i in range(len(vals)):
        for j in range(i + 1, len(vals)):
            vi, vj = vals[i], vals[j]
            if _rects_intersect(rects[vi], rects[vj]):
                ratios[vi] = min(ratios[vi], 0.7)
                ratios[vj] = min(ratios[vj], 0.7)
    return ratios


def _snap_options_to_grid(options: List[OptionBox]) -> Dict[int, Tuple[int, int, int, int]]:
    """
    ROI'leri soru içinde ortak bir x-grid'e hizala.
    Template çizimi küçük kaymışsa komşu kutuya taşmayı azaltır.
    """
    if not options:
        return {}
    s = sorted(options, key=lambda o: (o.x, o.value))
    widths = [max(1, int(o.w)) for o in s]
    heights = [max(1, int(o.h)) for o in s]
    w_med = int(np.median(np.array(widths, dtype=np.float64)))
    h_med = int(np.median(np.array(heights, dtype=np.float64)))
    xs = [int(o.x) for o in s]
    ys = [int(o.y) for o in s]
    y_med = int(np.median(np.array(ys, dtype=np.float64)))
    if len(xs) > 1:
        diffs = [max(1, xs[i + 1] - xs[i]) for i in range(len(xs) - 1)]
        spacing = int(np.median(np.array(diffs, dtype=np.float64)))
    else:
        spacing = w_med + 4
    base_x = xs[0]
    out: Dict[int, Tuple[int, int, int, int]] = {}
    for i, o in enumerate(s):
        xg = int(base_x + i * spacing)
        out[int(o.value)] = (xg, y_med, w_med, h_med)
    return out


def decide_answer(scores: List[float], option_ids: List[int], opts: ReadPipelineOptions) -> Dict[str, Any]:
    """
    Göreceli karar motoru.

    Temel fikir:
      1. Tüm skorlar çok düşükse → EMPTY
      2. Tüm skorlar birbirine yakınsa → en iyi adayı seç ama suspicious yap
      3. En iyi ile ikincisi arasında net boşluk varsa → OK
      4. İki seçenek eşit yüksekse → MULTI
    """
    arr = np.array(scores, dtype=np.float64)
    if arr.size == 0:
        return {"answer": None, "status": "empty", "reason": "no_options",
                "best_idx": 0, "best_score": 0.0, "second_score": 0.0,
                "score_gap": 0.0, "score_std": 0.0}

    best_idx = int(np.argmax(arr))
    best_score = float(arr[best_idx])
    score_std = float(np.std(arr))

    sorted_desc = np.sort(arr)[::-1]
    second_score = float(sorted_desc[1]) if arr.size > 1 else 0.0
    score_gap = float(best_score - second_score)

    # Eşik değerleri: opts'dan al, yoksa uygun varsayılan
    # Bu değerler iç ROI ve ensemble modlar için çalışır
    min_answer = max(0.03, float(getattr(opts, "minimum_answer_score", 0.06)))
    noise_thr = max(0.005, float(getattr(opts, "noise_std_threshold", 0.008)))
    # multi_gap_threshold: iki seçenek bu kadar yakınsa multi kabul et
    multi_gap = max(0.01, float(getattr(opts, "multi_gap_threshold", 0.02)))
    # clear_gap: bu kadar üstünse net kabul et
    clear_gap = max(0.03, float(getattr(opts, "clear_gap_threshold", 0.05)))

    answer: Optional[int] = option_ids[best_idx] if best_idx < len(option_ids) else None
    status = "ok"
    reason = "clear_best"

    if best_score < min_answer:
        # Tüm skorlar çok düşük — muhtemelen boş kağıt
        status = "empty"
        reason = "all_scores_below_min"
        answer = None
    elif score_std < noise_thr and best_score < min_answer * 3:
        # Düşük + hepsi eşit → boş
        status = "empty"
        reason = "all_scores_equal_and_low"
        answer = None
    elif second_score >= min_answer and score_gap <= multi_gap:
        # İki güçlü aday çok yakın → çoklu işaret
        status = "multi_marked"
        reason = f"gap={score_gap:.3f}_le_{multi_gap}"
        answer = None
    elif score_gap < clear_gap:
        # Bir aday öne çıkıyor ama fark net değil → şüpheli ama en iyiyi seç
        status = "suspicious"
        reason = f"gap={score_gap:.3f}_lt_clear_{clear_gap}"
        # Cevap yine de en yüksek; sadece görsel sarı
    else:
        status = "ok"
        reason = f"gap={score_gap:.3f}_ge_clear_{clear_gap}"

    return {
        "answer": answer,
        "status": status,
        "best_idx": best_idx,
        "best_score": best_score,
        "second_score": second_score,
        "score_gap": score_gap,
        "score_std": score_std,
        "reason": reason,
    }


def _detail_from_template_subtraction(val: int, raw: Dict[str, Any]) -> Dict[str, Any]:
    d = dict(raw)
    d["value"] = val
    dp = float(raw.get("diff_pixel_ratio", 0.0))
    ds = float(raw.get("diff_stroke_density", 0.0))
    da = float(raw.get("diff_contour_area", 0.0))
    d["dark_pixel_ratio"] = dp
    d["center_dark_ratio"] = dp
    d["edge_density"] = ds
    d["stroke_density"] = ds
    d["center_stroke_density"] = ds
    d["center_edge_density"] = ds
    d["center_non_white_ratio"] = min(1.0, dp * 3.0)
    d["non_white_ratio"] = d["center_non_white_ratio"]
    d["laplacian_variance"] = da
    d["center_intensity"] = 0.0
    d["trigger_any"] = bool(raw.get("marked"))
    d["border_dark_ratio"] = 0.0
    d["pre_center_dark_ratio"] = 0.0
    d["core_dark_ratio"] = dp * 0.6
    d["core_non_white_ratio"] = dp * 0.6
    d["core_edge_density"] = ds * 0.5
    d["core_stroke_density"] = ds
    d["reference_missing"] = False
    d["decision_reason"] = str(raw.get("decision_reason", raw.get("reason", "no_difference_from_blank_template")))
    return strip_debug_arrays(d)


def _read_option_group_mark(
    gray_full: np.ndarray,
    options: List[OptionBox],
    cfg: MarkDetectionConfig,
    option_shape: str,
    template_root: Optional[Path],
    template_warnings: List[str],
    opts: ReadPipelineOptions,
) -> Tuple[Optional[int], AnswerStatus, List[float], List[Dict[str, Any]], Dict[str, Any]]:
    """Şablon farkı + iç ROI + göreli skor birleşimi; soru bazlı tek karar."""
    details: List[Dict[str, Any]] = []
    confs: List[float] = []
    option_values = [o.value for o in sorted(options, key=lambda x: x.value)]
    sorted_opts = sorted(options, key=lambda x: x.value)
    # crop_ratios sadece gerçek ROI kesişimlerinde devreye girer
    crop_ratios = _option_crop_ratios(sorted_opts, default_ratio=0.85)
    warned_missing_ref = False
    has_any_ref = False  # en az bir referans ROI var mı?
    td_scores: List[float] = []
    im_scores: List[float] = []
    raw_confs: List[float] = []      # ham inner confidence (dampensiz)
    interior_darkness: List[float] = []  # ham iç karartma (cross-box için)
    interior_patches_store: List[Optional[np.ndarray]] = []  # normalize edilmiş iç patch'ler

    for o in sorted_opts:
        val = o.value
        # Orijinal koordinatlarla tam patch — inner ROI için tam alan şart
        patch_full = crop_region(gray_full, o.x, o.y, o.w, o.h)

        if patch_full.size < 2:
            d = _empty_option_dict(val)
            d["value"] = val
            raw_sub: Dict[str, Any] = {
                "diff_pixel_ratio": 0.0, "diff_contour_area": 0.0,
                "diff_stroke_density": 0.0, "marked": False,
                "confidence": 0.0, "decision_reason": "empty_patch",
            }
            td_scores.append(0.0)
            im_scores.append(0.0)
            raw_confs.append(0.0)
            d["template_diff_score"] = 0.0
            d["inner_mark_score"] = 0.0
            d["original_bbox"] = [int(o.x), int(o.y), int(o.w), int(o.h)]
            details.append(d)
            continue

        ref_gray: Optional[np.ndarray] = None
        if template_root and o.reference_roi_path:
            rp = template_root / o.reference_roi_path
            if rp.is_file():
                ref_gray = imread_unicode(rp, cv2.IMREAD_GRAYSCALE)

        if ref_gray is not None and ref_gray.size > 0:
            has_any_ref = True
            # Template subtraction için hafif kırpma (border noise önleme)
            tpl_shrink = float(crop_ratios.get(int(val), 0.85))
            patch_for_tpl = _shrink_roi_center(patch_full, ratio=tpl_shrink)
            raw_sub, aligned = template_subtraction_with_aligned(
                ref_gray, patch_for_tpl, cfg, include_debug=False
            )
            # Inner analizi: hizalanmış veya tam patch (hangisi daha büyükse)
            inner_src = aligned if (aligned is not None and aligned.size >= 4) else patch_full
        else:
            if o.reference_roi_path and template_root and not warned_missing_ref:
                template_warnings.append(
                    "Boş referans görseli yok. Daha doğru okuma için şablonu boş form üzerinden yeniden kaydedin."
                )
                warned_missing_ref = True
            raw_sub = {
                "marked": False, "confidence": 0.0,
                "diff_pixel_ratio": 0.0, "diff_contour_area": 0.0,
                "diff_stroke_density": 0.0, "decision_reason": "no_reference_template",
            }
            # Referans yoksa tam patch kullan — kenardaki işaretler kaçmasın
            inner_src = patch_full

        # Inner mark analizi
        h_inner, w_inner = inner_src.shape[:2]
        _MIN_H, _MIN_W = 10, 14
        if h_inner < _MIN_H or w_inner < _MIN_W:
            # Çok ince ROI → baskılı çerçeve → güvenilmez
            inner_d = _empty_option_dict(val)
            inner_d["decision_reason"] = f"roi_too_small_{w_inner}x{h_inner}_likely_border"
            raw_conf = 0.0
            interior_darkness.append(0.0)
            interior_patches_store.append(None)
        else:
            # CLAHE: mavi/açık mürekkep işaretlerini gri tonlamada öne çıkar
            if inner_src.ndim == 2:
                _clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4))
                inner_enhanced = _clahe.apply(inner_src)
            else:
                inner_enhanced = inner_src
            inner_d = detect_any_mark(inner_enhanced, cfg, option_shape=option_shape, include_debug_visuals=False)
            inner_d = strip_debug_arrays(inner_d)
            inner_d["value"] = val
            raw_conf = float(inner_d.get("confidence", 0.0))

            # İç alan: HAM gri değerler (CLAHE öncesi inner_src) — kutular arası
            # karşılaştırma için mutlak ışık değerleri korunmalı
            interior_raw = _shrink_roi_center(
                inner_src if inner_src.ndim == 2 else cv2.cvtColor(inner_src, cv2.COLOR_BGR2GRAY),
                ratio=0.65,
            )
            if interior_raw.size >= 4:
                # Mavi/koyu mürekkep gri tonlamada 0-210 arası → geniş eşik
                dark_mask = (interior_raw < 210).astype(np.uint8)
                darkness = float(np.mean(dark_mask))
                interior_darkness.append(darkness)
                # Cross-box karşılaştırması için ham float patch
                interior_patches_store.append(interior_raw.astype(np.float32))
            else:
                interior_darkness.append(0.0)
                interior_patches_store.append(None)

        if ref_gray is not None and ref_gray.size > 0:
            d = _detail_from_template_subtraction(val, raw_sub)
            d["inner_parallel"] = {
                "marked": inner_d.get("marked"),
                "confidence": raw_conf,
                "decision_reason": str(inner_d.get("decision_reason", "")),
            }
        else:
            d = inner_d
            d["method"] = "inner_roi_fallback"
            d["reference_missing"] = True
            d["decision_reason"] = (
                "inner_roi_heuristic_marked" if d.get("marked")
                else inner_d.get("decision_reason", "inner_roi_heuristic_no_mark")
            )
            d["value"] = val

        td = _template_score_01(raw_sub)
        im = float(min(raw_conf, 0.5))
        td_scores.append(td)
        im_scores.append(im)
        raw_confs.append(raw_conf)
        d["template_diff_score"] = float(td)
        d["inner_mark_score"] = float(im)
        d["original_bbox"] = [int(o.x), int(o.y), int(o.w), int(o.h)]
        d["inner_patch_size"] = [int(inner_src.shape[1]), int(inner_src.shape[0])]
        details.append(d)

    n = len(details)

    # --- SKOR MODUNU BELİRLE ---
    all_tpl_zero = all(float(t) < 0.01 for t in td_scores) if td_scores else True

    if not has_any_ref:
        # -----------------------------------------------------------
        # Referans ROI yok → Cross-box piksel karşılaştırması
        # Baskılı form elemanları TÜM kutularda aynı → ortalama = "boş şablon"
        # Her kutunun fazlası (average - box) = kullanıcı işareti
        # -----------------------------------------------------------
        _NW, _NH = 48, 16  # normalize boyut

        # Tüm geçerli patch'leri ortak boyuta getir
        valid_patches: List[np.ndarray] = []
        for p in interior_patches_store:
            if p is not None and p.size >= 4:
                r = cv2.resize(p, (_NW, _NH), interpolation=cv2.INTER_AREA)
                valid_patches.append(r)
            else:
                valid_patches.append(np.full((_NH, _NW), 255.0, dtype=np.float32))

        if len(valid_patches) > 1:
            avg_patch = np.mean(np.stack(valid_patches, axis=0), axis=0)
            cross_excess: List[float] = []
            for vp in valid_patches:
                # avg > vp → bu kutu ortalamadan daha karanlık (daha fazla mürekkep)
                # Değerler 0-255 → 255'e bölerek 0-1 normalize et
                diff = avg_patch - vp
                excess = float(np.mean(np.maximum(0.0, diff))) / 255.0
                cross_excess.append(excess)
        else:
            cross_excess = interior_darkness[:]

        # Cross-box sinyalini göreli hale getir
        cross_rel = minmax_relative_scores(cross_excess)

        # raw_conf saturasyon önlemi: tüm kutular 1.0 olabilir, önem %20
        scores = [
            0.20 * min(raw_confs[i], 0.5) + 0.80 * cross_rel[i]
            for i in range(n)
        ]
        rel_weights = cross_rel
        mode = "inner_only"
    elif has_any_ref and all_tpl_zero:
        # Referans var ama subtraction 0 döndü → cross-box inner fallback
        _NW2, _NH2 = 48, 16
        valid_patches2: List[np.ndarray] = []
        for p in interior_patches_store:
            if p is not None and p.size >= 4:
                r = cv2.resize(p, (_NW2, _NH2), interpolation=cv2.INTER_AREA)
                valid_patches2.append(r)
            else:
                valid_patches2.append(np.full((_NH2, _NW2), 255.0, dtype=np.float32))
        if len(valid_patches2) > 1:
            avg2 = np.mean(np.stack(valid_patches2, axis=0), axis=0)
            cross2 = [float(np.mean(np.maximum(0.0, avg2 - vp))) / 255.0 for vp in valid_patches2]
        else:
            cross2 = interior_darkness[:]
        cross_rel2 = minmax_relative_scores(cross2)
        rel_weights = cross_rel2
        scores = [
            0.20 * min(raw_confs[i], 0.5) + 0.80 * cross_rel2[i]
            for i in range(n)
        ]
        mode = "alignment_error_inner_fallback"
    else:
        # Normal mod: tpl ağırlıklı
        wt, wi, wr = 0.70, 0.20, 0.10
        strength_pre = [wt * td_scores[i] + wi * im_scores[i] for i in range(n)]
        rel_weights = minmax_relative_scores(strength_pre) if n else []
        scores = [
            wt * td_scores[i] + wi * im_scores[i]
            + wr * rel_weights[i]
            + (0.04 if td_scores[i] > 0.02 else 0.0)
            for i in range(n)
        ]
        mode = "ensemble"

    # cross_excess listesini güvenli al (inner_only veya alignment_error dalında tanımlanmış olabilir)
    _cross_excess_final: List[float] = []
    try:
        _cross_excess_final = list(cross_excess)  # type: ignore[name-defined]
    except NameError:
        try:
            _cross_excess_final = list(cross2)  # type: ignore[name-defined]
        except NameError:
            _cross_excess_final = [0.0] * n

    for i, d in enumerate(details):
        d["relative_score"] = float(rel_weights[i]) if i < len(rel_weights) else 0.0
        d["ensemble_score"] = float(scores[i]) if i < len(scores) else 0.0
        d["cross_excess"] = float(_cross_excess_final[i]) if i < len(_cross_excess_final) else 0.0
        d["method"] = f"question_{mode}"
        confs.append(float(scores[i]))

    if not scores:
        qd: Dict[str, Any] = {
            "answer": None, "status": "empty",
            "confidence": 0.0, "reason": "no_options",
        }
        return None, AnswerStatus.EMPTY, confs, details, qd

    # --- KARAR ---
    if has_any_ref and all_tpl_zero:
        # Hizalama sorunu: referans var ama tpl sinyali yok
        # inner'a göre tahmin et ama suspicious olarak işaretle
        decision = decide_answer(scores, option_values, opts)
        if decision["status"] in ("ok", "suspicious"):
            decision["reason"] = "alignment_error_inner_fallback_" + decision["reason"]
            decision["status"] = "suspicious"
    else:
        decision = decide_answer(scores, option_values, opts)

    decision["mode"] = mode
    best_i = int(decision["best_idx"])
    second_i = int(np.argsort(np.array(scores))[-2]) if len(scores) > 1 else None
    best = float(decision["best_score"])
    second = float(decision["second_score"])
    gap = float(decision["score_gap"])
    score_std = float(decision["score_std"])
    best_val = option_values[best_i] if best_i < len(option_values) else None
    second_val = option_values[second_i] if second_i is not None and second_i < len(option_values) else None
    value = decision["answer"]
    reason = str(decision["reason"])
    status_key = str(decision["status"])
    if status_key == "ok":
        status = AnswerStatus.OK
    elif status_key == "multi_marked":
        status = AnswerStatus.MULTI
    elif status_key in ("suspicious", "noisy", "alignment_error"):
        status = AnswerStatus.SUSPICIOUS
    else:
        status = AnswerStatus.EMPTY
    confidence = float(min(1.0, max(0.0, best)))

    for i, d in enumerate(details):
        d["marked"] = bool(value is not None and option_values[i] == value and status != AnswerStatus.EMPTY)
        d["confidence"] = float(scores[i])

    qd = {
        "answer": value,
        "status": status.value,
        "confidence": float(confidence),
        "mode": mode,
        "best_option": best_val,
        "best_score": best,
        "second_option": second_val,
        "second_score": second,
        "score_gap": gap,
        "score_std": score_std,
        "reason": reason,
        "has_any_ref": has_any_ref,
        "scores": [float(s) for s in scores],
        "option_scores": [
            {
                "value": option_values[i],
                "total_score": float(scores[i]),
                "template_diff_score": float(td_scores[i]),
                "inner_mark_score": float(im_scores[i]),
                "raw_inner_conf": float(raw_confs[i]),
                "interior_darkness": float(interior_darkness[i]) if i < len(interior_darkness) else 0.0,
                "cross_excess": float(_cross_excess_final[i]) if i < len(_cross_excess_final) else 0.0,
                "relative_score": float(rel_weights[i]) if i < len(rel_weights) else 0.0,
            }
            for i in range(n)
        ],
    }
    return value, status, confs, details, qd


def _cell_from_mark_read(
    value: Optional[int],
    status: AnswerStatus,
    confs: List[float],
    details: List[Dict[str, Any]],
    question_decision: Dict[str, Any],
) -> CellReading:
    def _fill_proxy(d: Dict[str, Any]) -> float:
        if d.get("method") == "template_subtraction":
            return float(d.get("diff_pixel_ratio", 0.0))
        return float(d.get("center_dark_ratio", d.get("dark_pixel_ratio", 0.0)))

    def _stroke_proxy(d: Dict[str, Any]) -> float:
        if d.get("method") == "template_subtraction":
            return float(d.get("diff_stroke_density", 0.0))
        return float(d.get("center_stroke_density", d.get("stroke_density", 0.0)))

    fills = [_fill_proxy(d) for d in details]
    strokes = [_stroke_proxy(d) for d in details]
    conf_q = float(question_decision.get("confidence", 0.0)) if question_decision else 0.0
    if conf_q <= 0.0:
        if status == AnswerStatus.OK and value is not None:
            idx = next((i for i, d in enumerate(details) if d.get("value") == value), None)
            if idx is not None:
                conf_q = float(details[idx].get("confidence", 0.0))
        elif status == AnswerStatus.MULTI and value is not None:
            conf_q = max((float(d.get("confidence", 0.0)) for d in details if d.get("marked")), default=0.0)
            conf_q *= 0.65
        elif status == AnswerStatus.SUSPICIOUS:
            conf_q = max(confs) * 0.5 if confs else 0.0
        else:
            conf_q = 1.0 - min(1.0, max(confs) * 2.0) if confs else 1.0

    return CellReading(
        value=value,
        fill_ratios=fills,
        status=status,
        confidence_score=float(max(0.0, min(1.0, conf_q))),
        stroke_densities=strokes,
        option_mark_metrics=[strip_debug_arrays(dict(d)) for d in details],
        question_decision=dict(question_decision) if question_decision else None,
    )


def read_question(
    gray: np.ndarray,
    q: Question,
    opts: ReadPipelineOptions,
    template_warnings: Optional[List[str]] = None,
) -> CellReading:
    nt = q.normalized_type()
    if nt in ("numeric_manual", "text_manual"):
        return CellReading(
            value=None,
            fill_ratios=[],
            status=AnswerStatus.EMPTY,
            confidence_score=1.0,
            option_mark_metrics=[],
            question_decision=None,
        )
    opts_list = sorted(q.options, key=lambda o: o.value)
    if not opts_list:
        return CellReading(
            value=None,
            fill_ratios=[],
            status=AnswerStatus.EMPTY,
            confidence_score=1.0,
            option_mark_metrics=[],
            question_decision=None,
        )
    shape = getattr(q, "option_shape", "square") or "square"
    twarn = template_warnings if template_warnings is not None else []
    val, st, confs, details, qd = _read_option_group_mark(
        gray,
        opts_list,
        opts.mark,
        shape,
        opts.template_root,
        twarn,
        opts,
    )
    return _cell_from_mark_read(val, st, confs, details, qd)


def load_bgr(path: str) -> np.ndarray:
    img = imread_unicode(path, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Görsel okunamadı: {path}")
    return img


def prepare_aligned_bgr(
    image_bgr: np.ndarray,
    page: PageTemplate,
    opts: ReadPipelineOptions,
) -> Tuple[np.ndarray, dict]:
    meta: dict = {}
    bgr = fix_exif_orientation(image_bgr)
    asp = page.page_width / float(page.page_height) if page.page_height else 1.0
    bgr, ang = auto_detect_rotation(bgr, asp, enabled=opts.auto_rotate)
    meta["rotation_applied"] = ang

    dst_quad = None
    if opts.auto_perspective and page.reference_corners and len(page.reference_corners) == 4:
        dst_quad = template_corners_to_quad(page.reference_corners)

    bgr_aligned, used = align_to_template(
        bgr,
        page.page_width,
        page.page_height,
        dst_quad_template=dst_quad,
        manual_corners=opts.manual_corners,
        try_auto=opts.auto_perspective,
    )
    meta["perspective_auto"] = used is not None
    return bgr_aligned, meta


def read_survey_image(
    image_bgr: np.ndarray,
    template: FormTemplate,
    threshold: float,
    participant_id: int,
    file_name: str,
    image_path: str,
) -> SurveyResult:
    if not template.pages:
        raise ValueError("Şablonda sayfa yok.")
    page = template.pages[0]
    opts = ReadPipelineOptions(threshold=threshold)
    return read_survey_page(
        image_bgr,
        page,
        opts,
        participant_id,
        file_name,
        image_path,
        page_index=page.page_index,
        duplicate_warning=False,
    )


def read_survey_page(
    image_bgr: np.ndarray,
    page: PageTemplate,
    opts: ReadPipelineOptions,
    participant_id: int,
    file_name: str,
    image_path: str,
    page_index: int = 1,
    duplicate_warning: bool = False,
) -> SurveyResult:
    iq = validate_image_quality(image_bgr, blur_warn_below=opts.blur_warn_below)
    bgr, align_meta = prepare_aligned_bgr(image_bgr, page, opts)
    gray = preprocess_pipeline(
        bgr,
        (page.page_width, page.page_height),
        skip_deskew=bool(align_meta.get("perspective_auto")),
    )
    readings: dict = {}
    confidences: List[float] = []
    template_warnings: List[str] = []
    for q in page.questions:
        cell = read_question(gray, q, opts, template_warnings)
        readings[q.variable_name] = cell
        if q.normalized_type() not in ("numeric_manual", "text_manual"):
            confidences.append(cell.confidence_score)

    avg_conf = float(sum(confidences) / len(confidences)) if confidences else 1.0
    wq = list(iq.warnings)
    wq.extend(template_warnings)
    iq_dict = {**iq.to_dict(), "warnings": wq}
    res = SurveyResult(
        participant_id=participant_id,
        file_name=file_name,
        image_path=image_path,
        readings=readings,
        form_status=FormReadingStatus.OK,
        page_index=page_index,
        image_quality={**iq_dict, **align_meta},
        average_confidence=avg_conf,
        duplicate_warning=duplicate_warning,
        confidence_review_threshold=opts.min_confidence_review,
    )
    res._recompute_form_status()
    return res
