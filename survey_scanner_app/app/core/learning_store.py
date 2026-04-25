"""Proje bazında elle düzeltme örnekleri ve eşik önerileri (learning_samples.json)."""

from __future__ import annotations

import json
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

LEARNING_FILE = "learning_samples.json"


def _load(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        return {"samples": [], "suggested_thresholds": {}}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {"samples": [], "suggested_thresholds": {}}


def append_learning_sample(root_dir: Path, sample: Dict[str, Any]) -> None:
    path = root_dir / LEARNING_FILE
    data = _load(path)
    samples: List[Dict[str, Any]] = list(data.get("samples", []))
    entry = {**sample, "ts": datetime.now(timezone.utc).isoformat()}
    samples.append(entry)
    data["samples"] = samples[-500:]
    data["suggested_thresholds"] = _suggest_from_samples(samples)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _suggest_from_samples(samples: List[Dict[str, Any]]) -> Dict[str, float]:
    """Son düzeltmelerden basit eşik önerileri (heuristic)."""
    out: Dict[str, float] = {}
    best_scores: List[float] = []
    gaps: List[float] = []
    for s in samples:
        qd = s.get("question_decision") or {}
        bs = qd.get("best_score")
        sg = qd.get("score_gap")
        if isinstance(bs, (int, float)):
            best_scores.append(float(bs))
        if isinstance(sg, (int, float)):
            gaps.append(float(sg))
    if best_scores:
        med = float(statistics.median(best_scores))
        out["minimum_answer_score_suggested"] = round(max(0.08, min(0.28, med * 0.75 - 0.02)), 3)
    if gaps:
        med_g = float(statistics.median(gaps))
        out["clear_gap_threshold_suggested"] = round(max(0.05, min(0.14, med_g * 0.9)), 3)
        out["multi_gap_threshold_suggested"] = round(max(0.03, min(0.09, med_g * 0.45)), 3)
    return out


def load_learning_file(root_dir: Path) -> Dict[str, Any]:
    return _load(root_dir / LEARNING_FILE)
