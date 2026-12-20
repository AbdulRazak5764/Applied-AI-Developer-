"""Shared utility helpers for hashing, normalization, JSON/JSONL I/O, and metrics."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from pathlib import Path
from typing import Any, Iterable


def read_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def normalize_nfkc(text: str) -> str:
    """Normalize ligatures/presentation forms while preserving negation, amounts, dates."""
    return unicodedata.normalize("NFKC", text)


def normalize_ws(text: str) -> str:
    """Collapse whitespace runs and apply NFKC for normalized comparisons."""
    return re.sub(r"\s+", " ", normalize_nfkc(text)).strip()


def levenshtein_distance(a: str, b: str) -> int:
    """Exact character-level Levenshtein edit distance (O(min(len(a),len(b))) memory)."""
    if len(a) < len(b):
        a, b = b, a
    if len(b) == 0:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr[j] = min(
                prev[j] + 1,        # deletion
                curr[j - 1] + 1,    # insertion
                prev[j - 1] + cost, # substitution
            )
        prev = curr
    return prev[-1]


def compute_cer(prediction: str, reference: str, normalize: bool = False) -> dict[str, Any]:
    """Compute Character Error Rate = edit_distance(pred, ref) / len(ref)."""
    pred = normalize_ws(prediction) if normalize else prediction
    ref = normalize_ws(reference) if normalize else reference
    dist = levenshtein_distance(pred, ref)
    ref_len = max(len(ref), 1)
    return {
        "edit_distance": dist,
        "reference_chars": len(ref),
        "prediction_chars": len(pred),
        "cer": dist / ref_len,
        "normalized": normalize,
    }


def char_overlap_ratio(
    cand_start: int,
    cand_end: int,
    ref_start: int,
    ref_end: int,
) -> float:
    """Fraction of the reference span covered by the candidate span."""
    ref_len = max(ref_end - ref_start, 0)
    if ref_len == 0:
        return 0.0
    inter = max(0, min(cand_end, ref_end) - max(cand_start, ref_start))
    return inter / ref_len


def tokenize_legal(text: str) -> list[str]:
    """Simple, reproducible legal tokenizer preserving section numbers & invoice codes."""
    text = normalize_nfkc(text).lower()
    return re.findall(r"[a-z0-9]+(?:[-/][a-z0-9]+)*", text)


def safe_div(num: float, den: float) -> float:
    return num / den if den else 0.0
