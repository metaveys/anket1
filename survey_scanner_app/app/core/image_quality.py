from __future__ import annotations

from typing import List, Tuple

import cv2
import numpy as np

from app.models.image_quality_result import ImageQualityResult


def calculate_blur_score(bgr: np.ndarray) -> float:
    """Laplacian varyansı — yüksek = daha keskin."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if len(bgr.shape) == 3 else bgr
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def calculate_brightness_score(bgr: np.ndarray) -> float:
    """Ortalama parlaklık 0–255."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if len(bgr.shape) == 3 else bgr
    return float(np.mean(gray))


def calculate_contrast_score(bgr: np.ndarray) -> float:
    """Gri ton standart sapması — düşük = düz/bulanık görünüm."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if len(bgr.shape) == 3 else bgr
    return float(np.std(gray.astype(np.float64)))


def validate_image_quality(
    bgr: np.ndarray,
    min_short_edge: int = 600,
    blur_warn_below: float = 80.0,
    brightness_low: float = 45.0,
    brightness_high: float = 220.0,
    contrast_warn_below: float = 18.0,
) -> ImageQualityResult:
    """Kalite skorları ve Türkçe uyarı metinleri."""
    h, w = bgr.shape[:2]
    min_dim = min(h, w)
    blur = calculate_blur_score(bgr)
    bright = calculate_brightness_score(bgr)
    contrast = calculate_contrast_score(bgr)
    warnings: List[str] = []
    if blur < blur_warn_below:
        warnings.append("Bu fotoğraf bulanık görünüyor; sonuçlar hatalı olabilir.")
    if bright < brightness_low:
        warnings.append("Fotoğraf çok karanlık görünüyor.")
    if bright > brightness_high:
        warnings.append("Fotoğraf çok parlak/aşırı pozlanmış olabilir.")
    if contrast < contrast_warn_below:
        warnings.append("Kontrast düşük; işaret ayrımı zorlaşabilir.")
    if min_dim < min_short_edge:
        warnings.append(f"Çözünürlük düşük (kısa kenar {min_dim}px). En az {min_short_edge}px önerilir.")
    return ImageQualityResult(
        blur_score=blur,
        brightness=bright,
        contrast=contrast,
        min_dimension=min_dim,
        warnings=warnings,
    )
