from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple, Union

import cv2
import numpy as np

PathLike = Union[str, Path]


def imread_unicode(path: PathLike, flags: int = cv2.IMREAD_COLOR) -> Optional[np.ndarray]:
    """Windows'ta Unicode/Türkçe dosya yollarında cv2.imread güvenilir değil; imdecode kullan."""
    p = Path(path)
    if not p.is_file():
        return None
    buf = np.fromfile(str(p), dtype=np.uint8)
    if buf.size == 0:
        return None
    return cv2.imdecode(buf, flags)


def _simple_deskew(gray: np.ndarray) -> np.ndarray:
    """İkili görüntüden basit açı tahmini ile hafif döndürme (gelişmiş perspektif yok)."""
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    coords = np.column_stack(np.where(binary > 0))
    if coords.size < 100:
        return gray
    angle = cv2.minAreaRect(coords)[-1]
    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle
    if abs(angle) < 0.25:
        return gray
    h, w = gray.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(gray, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def preprocess_pipeline(
    bgr: np.ndarray,
    page_size: Tuple[int, int],
    skip_deskew: bool = False,
    skip_resize: bool = False,
) -> np.ndarray:
    """
    Gri, gürültü azaltma, kontrast, isteğe bağlı deskew ve yeniden ölçekleme.
    Perspektif düzeltme sonrası skip_resize=True ile doğrudan gri ön işleme.
    """
    if bgr is None or bgr.size == 0:
        raise ValueError("Görüntü boş veya okunamadı.")
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if len(bgr.shape) == 3 else bgr
    gray = cv2.bilateralFilter(gray, d=5, sigmaColor=75, sigmaSpace=75)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    if not skip_deskew:
        gray = _simple_deskew(gray)
    if skip_resize:
        return gray
    tw, th = page_size
    return cv2.resize(gray, (tw, th), interpolation=cv2.INTER_AREA)


def binarize_for_fill(gray: np.ndarray) -> np.ndarray:
    """İşaret tespiti için ikili görüntü (siyah = dolu)."""
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    _, binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return binary


def normalize_roi_for_subtraction(roi: np.ndarray) -> np.ndarray:
    """CLAHE + ortalama ölçekleme; absdiff öncesi ışık farkını azaltır."""
    if roi is None or roi.size == 0:
        return roi
    g = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if len(roi.shape) == 3 else roi.copy()
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    eq = clahe.apply(g)
    f = eq.astype(np.float32)
    mu = float(np.mean(f))
    if mu > 1e-3:
        f = f * (128.0 / mu)
    return np.clip(f, 0, 255).astype(np.uint8)


def preprocess_roi(roi: np.ndarray) -> np.ndarray:
    """Tek ROI için gri + hafif blur (kenar/çerçeve analizinden önce)."""
    if roi is None or roi.size == 0:
        return roi
    g = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if len(roi.shape) == 3 else roi
    return cv2.GaussianBlur(g, (3, 3), 0)


def crop_region(gray: np.ndarray, x: int, y: int, w: int, h: int) -> np.ndarray:
    h_img, w_img = gray.shape[:2]
    x0 = max(0, x)
    y0 = max(0, y)
    x1 = min(w_img, x + w)
    y1 = min(h_img, y + h)
    if x1 <= x0 or y1 <= y0:
        return np.zeros((1, 1), dtype=np.uint8)
    return gray[y0:y1, x0:x1]


def dark_pixel_ratio(binary_patch: np.ndarray) -> float:
    """binary_patch: 255 = işaret (THRESH_BINARY_INV sonrası)."""
    if binary_patch.size == 0:
        return 0.0
    dark = float(np.count_nonzero(binary_patch > 127))
    return dark / float(binary_patch.size)
