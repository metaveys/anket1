from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np


def _order_corners(pts: np.ndarray) -> np.ndarray:
    """pts: (4,2) — sıra: sol üst, sağ üst, sağ alt, sol alt (perspektif hedefi ile uyumlu)."""
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1).flatten()
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def detect_document_corners(gray: np.ndarray) -> Optional[np.ndarray]:
    """
    Basit belge köşesi: en büyük konturun yaklaşık dört köşesi.
    Dönüş: (4,2) float32 veya None.
    """
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, th = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if np.mean(th) > 127:
        th = 255 - th
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    cnt = max(cnts, key=cv2.contourArea)
    peri = cv2.arcLength(cnt, True)
    approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
    if len(approx) != 4:
        hull = cv2.convexHull(cnt)
        approx = cv2.approxPolyDP(hull, 0.02 * cv2.arcLength(hull, True), True)
    if len(approx) < 4:
        return None
    if len(approx) > 4:
        rect = cv2.minAreaRect(cnt)
        box = cv2.boxPoints(rect)
        pts = box.astype(np.float32)
    else:
        pts = approx.reshape(4, 2).astype(np.float32)
    return _order_corners(pts)


def apply_perspective_transform(
    image_bgr: np.ndarray,
    corners_src: np.ndarray,
    target_width: int,
    target_height: int,
) -> np.ndarray:
    """corners_src: (4,2) TL,TR,BR,BL kaynak piksel."""
    dst = np.array(
        [[0, 0], [target_width - 1, 0], [target_width - 1, target_height - 1], [0, target_height - 1]],
        dtype=np.float32,
    )
    m = cv2.getPerspectiveTransform(corners_src.astype(np.float32), dst)
    return cv2.warpPerspective(image_bgr, m, (target_width, target_height), flags=cv2.INTER_LINEAR)


def align_to_template(
    image_bgr: np.ndarray,
    target_width: int,
    target_height: int,
    dst_quad_template: Optional[Sequence[Tuple[float, float]]] = None,
    manual_corners: Optional[Sequence[Tuple[float, float]]] = None,
    try_auto: bool = True,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Perspektif düzeltme. dst_quad_template: boş formda kağıdın TL,TR,BR,BL köşeleri (şablon px).
    manual_corners: fotoğrafta aynı sıra ile köşeler; verilmezse otomatik tespit.
    """
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]

    src: Optional[np.ndarray] = None
    if manual_corners is not None and len(manual_corners) == 4:
        src = np.array(manual_corners, dtype=np.float32)
    elif try_auto:
        c = detect_document_corners(gray)
        if c is not None and cv2.contourArea(c.astype(np.float32)) > (w * h * 0.15):
            src = c

    if src is not None and dst_quad_template is not None and len(dst_quad_template) == 4:
        dst = np.array(dst_quad_template, dtype=np.float32)
        m = cv2.getPerspectiveTransform(src, dst)
        warped = cv2.warpPerspective(image_bgr, m, (target_width, target_height), flags=cv2.INTER_LINEAR)
        return warped, src

    if src is not None:
        warped = apply_perspective_transform(image_bgr, src, target_width, target_height)
        return warped, src

    scaled = cv2.resize(image_bgr, (target_width, target_height), interpolation=cv2.INTER_AREA)
    return scaled, None


def template_corners_to_quad(corners: List[dict]) -> List[Tuple[float, float]]:
    """JSON köşelerini sırayla (TL,TR,BR,BL) tuple listesine çevirir."""
    return [(float(c["x"]), float(c["y"])) for c in corners]
