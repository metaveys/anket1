from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np

from app.core.image_quality import calculate_blur_score


def fix_exif_orientation(bgr: np.ndarray) -> np.ndarray:
    """EXIF Orientation varsa düzelt."""
    try:
        from PIL import Image, ImageOps

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        pil = ImageOps.exif_transpose(Image.fromarray(rgb))
        arr = np.array(pil.convert("RGB"))
        return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    except Exception:
        return bgr


def rotate_image(bgr: np.ndarray, angle: int) -> np.ndarray:
    """angle: 0, 90, 180, 270 (saat yönü)."""
    if angle == 0:
        return bgr
    if angle == 90:
        return cv2.rotate(bgr, cv2.ROTATE_90_CLOCKWISE)
    if angle == 180:
        return cv2.rotate(bgr, cv2.ROTATE_180)
    if angle == 270:
        return cv2.rotate(bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return bgr


def auto_detect_rotation(
    bgr: np.ndarray,
    template_aspect: float,
    enabled: bool = True,
) -> Tuple[np.ndarray, int]:
    """
    Şablon en/boy oranına göre 0/90/180/270 dene; keskinlik + oran uyumu.
    template_aspect = page_width / page_height
    """
    if not enabled:
        return bgr, 0
    h, w = bgr.shape[:2]
    best = bgr
    best_angle = 0
    best_score = -1.0
    for ang in (0, 90, 180, 270):
        rot = rotate_image(bgr, ang)
        rh, rw = rot.shape[:2]
        asp = rw / float(rh) if rh else 1.0
        aspect_penalty = abs(asp - template_aspect)
        sharp = calculate_blur_score(rot)
        score = sharp / (1.0 + aspect_penalty * 50.0)
        if score > best_score:
            best_score = score
            best = rot
            best_angle = ang
    return best, best_angle
