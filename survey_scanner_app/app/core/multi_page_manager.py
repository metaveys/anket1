from __future__ import annotations

import re
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

from app.models.page_template import PageTemplate
from app.models.survey_result import SurveyResult


_RE_PART_PAGE = re.compile(
    r"(?:katilimci|katılımcı|participant|p|id)[_\s-]*(\d+).*?(?:sayfa|page|s)[_\s-]*(\d+)",
    re.IGNORECASE,
)
_RE_PAGE = re.compile(r"(?:sayfa|page|_s)[_\s-]*(\d+)", re.IGNORECASE)
_RE_NUM = re.compile(r"(\d{2,4})")


def parse_participant_and_page(filename: str) -> Tuple[Optional[int], Optional[int]]:
    """Dosya adından katılımcı ve sayfa numarası çıkarmaya çalışır."""
    m = _RE_PART_PAGE.search(filename)
    if m:
        return int(m.group(1)), int(m.group(2))
    m2 = _RE_PAGE.search(filename)
    page = int(m2.group(1)) if m2 else None
    nums = _RE_NUM.findall(filename)
    pid = int(nums[0]) if nums else None
    return pid, page


def guess_page_index(
    image_width: int,
    image_height: int,
    pages: List[PageTemplate],
) -> int:
    """En yakın en-boy oranına göre sayfa indeksi (1 tabanlı)."""
    if not pages:
        return 1
    asp = image_width / float(image_height) if image_height else 1.0
    best_i = 1
    best_d = 1e9
    for p in pages:
        pa = p.page_width / float(p.page_height) if p.page_height else 1.0
        d = abs(asp - pa)
        if d < best_d:
            best_d = d
            best_i = p.page_index
    return best_i


def group_results_by_participant(results: List[SurveyResult]) -> Dict[int, List[SurveyResult]]:
    g: Dict[int, List[SurveyResult]] = defaultdict(list)
    for r in results:
        g[r.participant_id].append(r)
    for lst in g.values():
        lst.sort(key=lambda x: (x.page_index, x.file_name))
    return dict(g)


def merge_readings_for_participant(page_results: List[SurveyResult]) -> Dict[str, object]:
    """Tek katılımcı için tüm sayfaların cevaplarını tek sözlükte birleştirir (değişken adı benzersiz olmalı)."""
    out: Dict[str, object] = {}
    for r in sorted(page_results, key=lambda x: x.page_index):
        for k, cell in r.readings.items():
            out[k] = cell.value
    return out
