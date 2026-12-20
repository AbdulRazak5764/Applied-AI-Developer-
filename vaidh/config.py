"""Central configuration and paths for Vaidh."""

from __future__ import annotations

import json
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
REPORTS_DIR = ROOT_DIR / "reports"

# Ensure output directories exist
for _d in (
    ARTIFACTS_DIR,
    ARTIFACTS_DIR / "task1",
    ARTIFACTS_DIR / "task2",
    ARTIFACTS_DIR / "task3",
    ARTIFACTS_DIR / "task4",
    ARTIFACTS_DIR / "task5",
    REPORTS_DIR,
):
    _d.mkdir(parents=True, exist_ok=True)

# Key dataset paths
CORPUS_PATH = DATA_DIR / "clean_corpus" / "documents.jsonl"
SPLITS_PATH = DATA_DIR / "clean_corpus" / "splits.jsonl"
REQUIRED_INPUTS_PATH = DATA_DIR / "required_inputs.json"
DOCUMENT_MANIFEST_PATH = DATA_DIR / "document_manifest.json"
SCENARIO_CHECKS_PATH = DATA_DIR / "scenario_checks.json"

QUERIES_PATH = DATA_DIR / "evaluation" / "retrieval_queries.jsonl"
REF_PASSAGES_PATH = DATA_DIR / "evaluation" / "retrieval_reference_passages.jsonl"

OCR_GT_PATH = DATA_DIR / "references" / "ocr_ground_truth.jsonl"
REVIEW_EXAMPLE_PATH = DATA_DIR / "references" / "review_example.json"
CLAIM_CHECKS_PATH = DATA_DIR / "references" / "claim_checks.jsonl"

MEETINGS_DIR = DATA_DIR / "meetings"
MEETING_MANIFEST_PATH = MEETINGS_DIR / "meeting_manifest.jsonl"
MEETING_SCHEMA_PATH = MEETINGS_DIR / "label_schema.json"
MEETING_TRAIN_PATH = MEETINGS_DIR / "train.jsonl"
MEETING_DEV_PATH = MEETINGS_DIR / "dev.jsonl"
MEETING_EVAL_PATH = MEETINGS_DIR / "public_eval.jsonl"
CLIENT_A_MEETING_PATH = MEETINGS_DIR / "client_a_meeting.txt"

MATTER_A_DIR = DATA_DIR / "matters" / "matter-a"
MATTER_B_DIR = DATA_DIR / "matters" / "matter-b"
RAW_PDFS_DIR = DATA_DIR / "raw_pdfs"

# Tesseract binary on Windows (fallback to PATH)
_TESS_CANDIDATES = [
    Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe"),
    Path(r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"),
]
TESSERACT_CMD = next((str(p) for p in _TESS_CANDIDATES if p.exists()), "tesseract")


def load_label_schema() -> tuple[list[str], dict[str, int], dict[int, str]]:
    """Load the fixed 12-label semantic role schema."""
    with open(MEETING_SCHEMA_PATH, "r", encoding="utf-8") as f:
        schema = json.load(f)
    labels = sorted(schema["labels"], key=lambda x: x["id"])
    names = [x["name"] for x in labels]
    label2id = {x["name"]: x["id"] for x in labels}
    id2label = {x["id"]: x["name"] for x in labels}
    return names, label2id, id2label


ROLE_NAMES, ROLE_TO_ID, ID_TO_ROLE = load_label_schema()
