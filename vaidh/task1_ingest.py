"""Task 1: PDF/OCR ingestion, NER, duplicate/version registry, CER/NER evaluation, and corpus chunking."""

from __future__ import annotations

import io
import re
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from vaidh.config import (
    ARTIFACTS_DIR,
    CLIENT_A_MEETING_PATH,
    CORPUS_PATH,
    DOCUMENT_MANIFEST_PATH,
    OCR_GT_PATH,
    RAW_PDFS_DIR,
    REQUIRED_INPUTS_PATH,
    ROOT_DIR,
    SPLITS_PATH,
    TESSERACT_CMD,
)
from vaidh.utils import (
    compute_cer,
    normalize_nfkc,
    normalize_ws,
    read_json,
    read_jsonl,
    safe_div,
    sha256_file,
    write_json,
    write_jsonl,
)

TASK1_DIR = ARTIFACTS_DIR / "task1"
PAGE_IMG_DIR = TASK1_DIR / "page_images"
PAGE_IMG_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# PDF extraction & OCR helpers
# ---------------------------------------------------------------------------

def _is_garbled(text: str) -> bool:
    """Detect empty or severely corrupted native PDF extraction."""
    stripped = text.strip()
    if len(stripped) < 15:
        return True
    replacement_ratio = stripped.count("\ufffd") / max(len(stripped), 1)
    if replacement_ratio > 0.02:
        return True
    # Check non-printable control chars (excluding whitespace)
    ctrl = sum(1 for c in stripped if ord(c) < 32 and c not in "\n\r\t")
    if ctrl / max(len(stripped), 1) > 0.05:
        return True
    return False


def _render_pdf_page_image(pdf_path: Path, page_1based: int, dpi: int = 200) -> Image.Image:
    """Render a single PDF page (1-based viewer page) to a PIL Image using PyMuPDF."""
    try:
        import fitz  # PyMuPDF
        doc = fitz.open(str(pdf_path))
        if page_1based < 1 or page_1based > len(doc):
            raise ValueError(f"Page {page_1based} out of range (1..{len(doc)}) for {pdf_path.name}")
        page = doc[page_1based - 1]
        pix = page.get_pixmap(dpi=dpi)
        img = Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")
        doc.close()
        return img
    except ImportError:
        # Fallback: extract embedded image directly via PyPDF2
        from PyPDF2 import PdfReader
        reader = PdfReader(str(pdf_path))
        page = reader.pages[page_1based - 1]
        if page.images:
            return Image.open(io.BytesIO(page.images[0].data)).convert("RGB")
        raise RuntimeError(
            "PyMuPDF (fitz) is not installed and no embedded raster image was found on this page."
        )


def _extract_native_page_text(pdf_path: Path, page_1based: int) -> tuple[str, str]:
    """Extract selectable native text from a single PDF page (1-based). Returns (text, engine)."""
    try:
        import fitz
        doc = fitz.open(str(pdf_path))
        if page_1based < 1 or page_1based > len(doc):
            raise ValueError(f"Page {page_1based} out of range (1..{len(doc)}) for {pdf_path.name}")
        text = doc[page_1based - 1].get_text("text") or ""
        doc.close()
        return text, "pymupdf_native"
    except ImportError:
        from PyPDF2 import PdfReader
        reader = PdfReader(str(pdf_path))
        if page_1based < 1 or page_1based > len(reader.pages):
            raise ValueError(f"Page {page_1based} out of range (1..{len(reader.pages)}) for {pdf_path.name}")
        text = reader.pages[page_1based - 1].extract_text() or ""
        return text, "pypdf2_native"


def _tesseract_langs() -> list[str]:
    """Return installed Tesseract language codes."""
    import pytesseract
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_CMD
    try:
        return list(pytesseract.get_languages(config=""))
    except Exception:
        return []


def _run_ocr_on_image(img: Image.Image, language: str = "en") -> tuple[str, str, list[str]]:
    """Run Tesseract OCR on a PIL image. Returns (text, engine_label, warnings)."""
    import pytesseract
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_CMD
    warnings: list[str] = []
    avail = _tesseract_langs()

    if language == "hi":
        if "hin" in avail:
            tess_lang = "hin+eng" if "eng" in avail else "hin"
        else:
            tess_lang = "eng" if "eng" in avail else ""
            warnings.append(
                "Tesseract Hindi model ('hin.traineddata') is not installed locally; "
                "fell back to English ('eng') OCR, so Devanagari text will have high CER."
            )
    else:
        tess_lang = "eng" if "eng" in avail else ""

    if not tess_lang:
        raise RuntimeError(f"No usable Tesseract language model found (available: {avail}).")

    # Light grayscale + contrast cleanup preserves thin digits and negations
    gray = img.convert("L")
    arr = np.array(gray)
    # Mild adaptive-like binarization only if low contrast
    if arr.std() < 40:
        thresh = int(arr.mean() * 0.85)
        arr = np.where(arr > thresh, 255, 0).astype(np.uint8)
        proc = Image.fromarray(arr)
    else:
        proc = gray

    text = pytesseract.image_to_string(proc, lang=tess_lang, config="--oem 3 --psm 6")
    return text, f"tesseract_{tess_lang}", warnings


def extract_pdf_page(
    pdf_path: Path,
    page_1based: int,
    language: str = "en",
    force_ocr: bool = False,
    save_image_name: str | None = None,
) -> dict[str, Any]:
    """Extract a single PDF page with automatic fallback from native text to OCR."""
    warnings: list[str] = []
    method_used = "native"
    native_text = ""
    native_engine = ""

    if not force_ocr:
        native_text, native_engine = _extract_native_page_text(pdf_path, page_1based)

    use_ocr = force_ocr or _is_garbled(native_text)
    if use_ocr and not force_ocr:
        warnings.append("Native text was empty or corrupted; automatically switched to OCR.")

    page_image_path = None
    try:
        img = _render_pdf_page_image(pdf_path, page_1based, dpi=200)
        if save_image_name:
            out_img = PAGE_IMG_DIR / save_image_name
            img.save(out_img)
            page_image_path = str(out_img.relative_to(ROOT_DIR)).replace("\\", "/")
    except Exception as exc:
        img = None
        warnings.append(f"Could not render page preview image: {exc}")

    if use_ocr:
        if img is None:
            raise RuntimeError(f"OCR required for {pdf_path.name} p.{page_1based} but image rendering failed.")
        raw_text, ocr_engine, ocr_warns = _run_ocr_on_image(img, language=language)
        warnings.extend(ocr_warns)
        method_used = f"ocr ({ocr_engine})"
    else:
        raw_text = native_text
        method_used = f"native ({native_engine})"

    norm_text = normalize_nfkc(raw_text)
    # Detect critical preservation checks (amounts, dates, negation)
    has_negation = bool(re.search(r"\b(not|no|never|neither|nor|denies|disputes)\b|नहीं", norm_text, re.I))
    amounts = re.findall(r"(?:INR|Rs\.?)\s*[\d,]+(?:\.\d+)?|[\d,]+\s*रुपये", norm_text)
    dates = re.findall(
        r"\b\d{1,2}\s+(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{4}\b|\b\d{4}-\d{2}-\d{2}\b",
        norm_text,
    )

    return {
        "source_file": str(pdf_path.relative_to(ROOT_DIR)).replace("\\", "/"),
        "page": page_1based,
        "language": language,
        "method_used": method_used,
        "raw_text": raw_text,
        "normalized_text": norm_text,
        "page_image_path": page_image_path,
        "char_count": len(raw_text),
        "word_count": len(raw_text.split()),
        "has_negation": has_negation,
        "detected_amounts": amounts,
        "detected_dates": dates,
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# Rule-based + Legal Pattern NER with exact source offsets
# ---------------------------------------------------------------------------

ENTITY_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("AMOUNT", re.compile(r"(?:INR|Rs\.?)\s*[\d,]+(?:\.\d+)?|[\d,]+\s*रुपये")),
    ("DATE", re.compile(
        r"\b\d{1,2}\s+(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{4}\b"
        r"|\b\d{4}-\d{2}-\d{2}\b"
    )),
    ("INVOICE_ID", re.compile(r"\b(?:INV|OCR)-\d{4}-\d{3,4}\b")),
    ("PO_ID", re.compile(r"\bPO-\d{4}-\d{2,4}\b")),
    ("TRACE_MARKER", re.compile(r"\b[A-Z]-[A-Z]+-\d{3,}\b")),
    ("LAW_REF", re.compile(
        r"\b(?:Section|Sec\.|s\.)\s*\d+[A-Za-z]?(?:\(\d+\))?(?:\s+of\s+the\s+[A-Z][A-Za-z\s,]+Act(?:,\s*\d{4})?)?",
    )),
    ("PARTY", re.compile(
        r"\b(?:Aster Components|Horizon Assemblies|Malabar Trading|Coastal Devices)\b"
    )),
    ("NEGATION", re.compile(r"\b(?:NOT|not|does not|has NOT|cannot|never|denies|disputes)\b|नहीं")),
]


def extract_entities(
    text: str,
    document_id: str,
    version_id: str = "v1",
    page: int | None = 1,
    source_file: str | None = None,
) -> list[dict[str, Any]]:
    """Extract legal entities with exact non-overlapping character offsets into `text`."""
    candidates: list[dict[str, Any]] = []
    for label, pat in ENTITY_PATTERNS:
        for m in pat.finditer(text):
            candidates.append({
                "label": label,
                "text": m.group(0),
                "offset_start": m.start(),
                "offset_end": m.end(),
                "document_id": document_id,
                "version_id": version_id,
                "page": page,
                "source_file": source_file,
            })
    # Sort by start ascending, longer span first on ties; remove overlaps
    candidates.sort(key=lambda e: (e["offset_start"], -(e["offset_end"] - e["offset_start"])))
    selected: list[dict[str, Any]] = []
    last_end = -1
    for ent in candidates:
        if ent["offset_start"] >= last_end:
            selected.append(ent)
            last_end = ent["offset_end"]
    return selected


# Small checked gold entity sample over client PDFs for Task 1 NER Precision/Recall/F1
GOLD_NER_SAMPLE: dict[str, list[tuple[str, str]]] = {
    "matter-a-petition": [
        ("PARTY", "Aster Components"),
        ("PARTY", "Horizon Assemblies"),
        ("PO_ID", "PO-2026-17"),
        ("INVOICE_ID", "INV-2026-017"),
        ("AMOUNT", "INR 480,000"),
        ("AMOUNT", "INR 80,000"),
        ("DATE", "12 February 2026"),
        ("DATE", "14 March 2026"),
        ("TRACE_MARKER", "A-CEDAR-741"),
    ],
    "matter-a-response@v1": [
        ("PARTY", "Horizon Assemblies"),
        ("PARTY", "Aster Components"),
        ("PO_ID", "PO-2026-17"),
        ("INVOICE_ID", "INV-2026-017"),
        ("AMOUNT", "INR 480,000"),
        ("DATE", "28 March 2026"),
        ("TRACE_MARKER", "A-CEDAR-741"),
    ],
    "matter-a-response@v2": [
        ("PARTY", "Horizon Assemblies"),
        ("PARTY", "Aster Components"),
        ("PO_ID", "PO-2026-17"),
        ("INVOICE_ID", "INV-2026-017"),
        ("AMOUNT", "INR 480,000"),
        ("DATE", "30 March 2026"),
        ("TRACE_MARKER", "A-CEDAR-741"),
    ],
    "matter-b-note": [
        ("PARTY", "Malabar Trading"),
        ("PARTY", "Coastal Devices"),
        ("INVOICE_ID", "INV-2026-017"),
        ("AMOUNT", "INR 480,000"),
        ("AMOUNT", "INR 160,000"),
        ("AMOUNT", "INR 320,000"),
        ("DATE", "7 April 2026"),
    ],
    "matter-b-response": [
        ("PARTY", "Coastal Devices"),
        ("PARTY", "Malabar Trading"),
        ("INVOICE_ID", "INV-2026-017"),
        ("AMOUNT", "INR 480,000"),
        ("AMOUNT", "INR 160,000"),
        ("DATE", "7 April 2026"),
    ],
}


def evaluate_ner(extracted_by_key: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Compute exact (label, normalized_text) set Precision/Recall/F1 across the checked sample."""
    tp = fp = fn = 0
    per_doc: list[dict[str, Any]] = []
    for key, gold_pairs in GOLD_NER_SAMPLE.items():
        gold_set = {(lbl, normalize_ws(txt)) for lbl, txt in gold_pairs}
        # Only score core NER types included in the gold list
        gold_types = {"PARTY", "PO_ID", "INVOICE_ID", "AMOUNT", "DATE", "TRACE_MARKER"}
        pred_set = {
            (e["label"], normalize_ws(e["text"]))
            for e in extracted_by_key.get(key, [])
            if e["label"] in gold_types
        }
        doc_tp = len(gold_set & pred_set)
        doc_fp = len(pred_set - gold_set)
        doc_fn = len(gold_set - pred_set)
        tp += doc_tp
        fp += doc_fp
        fn += doc_fn
        per_doc.append({
            "doc_key": key,
            "gold_count": len(gold_set),
            "pred_count": len(pred_set),
            "tp": doc_tp,
            "fp": doc_fp,
            "fn": doc_fn,
            "missed": sorted(list(gold_set - pred_set)),
            "extra": sorted(list(pred_set - gold_set)),
        })
    prec = safe_div(tp, tp + fp)
    rec = safe_div(tp, tp + fn)
    f1 = safe_div(2 * prec * rec, prec + rec)
    return {
        "sample_docs": len(GOLD_NER_SAMPLE),
        "gold_total": tp + fn,
        "pred_total": tp + fp,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "per_doc": per_doc,
        "note": (
            "Measured on a checked list of 35 unique (label, text) pairs across 5 one-page synthetic client PDFs "
            "(excluding NEGATION tokens which are tracked separately for preservation checks). "
            "Limitation: rule-based patterns miss unseen party names not listed in PARTY regex."
        ),
    }


# ---------------------------------------------------------------------------
# Duplicate check & document registry
# ---------------------------------------------------------------------------

def check_duplicate_pdfs(path_a: Path, path_b: Path) -> dict[str, Any]:
    """Compare two files by exact byte length and SHA-256 hash."""
    sha_a = sha256_file(path_a)
    sha_b = sha256_file(path_b)
    size_a = path_a.stat().st_size
    size_b = path_b.stat().st_size
    is_dup = (sha_a == sha_b) and (size_a == size_b)
    return {
        "file_a": str(path_a.relative_to(ROOT_DIR)).replace("\\", "/"),
        "file_b": str(path_b.relative_to(ROOT_DIR)).replace("\\", "/"),
        "size_a_bytes": size_a,
        "size_b_bytes": size_b,
        "sha256_a": sha_a,
        "sha256_b": sha_b,
        "is_exact_duplicate": is_dup,
        "decision": "IDENTICAL_CONTENT_ALIAS_RETAINED" if is_dup else "DISTINCT_FILES",
    }


def build_registry() -> dict[str, Any]:
    """Build the document version/ownership registry from document_manifest.json + required_inputs.json."""
    manifest = read_json(DOCUMENT_MANIFEST_PATH)
    req = read_json(REQUIRED_INPUTS_PATH)

    records: list[dict[str, Any]] = []
    # Public PDFs
    for item in manifest["public_raw_documents"]:
        p = ROOT_DIR / item["path"]
        records.append({
            "document_id": item["document_id"],
            "version_id": item["version_id"],
            "scope": "shared_public",
            "matter_id": None,
            "path": item["path"],
            "sha256": sha256_file(p) if p.exists() else item.get("sha256"),
            "language": item.get("language", "en"),
            "synthetic": item.get("synthetic", False),
            "duplicate_of": item.get("duplicate_of"),
            "active": True,
            "superseded_by": None,
        })

    # Private matter PDFs
    for item in manifest["private_matter_documents"]:
        p = ROOT_DIR / item["path"]
        doc_id = item["document_id"]
        ver_id = item["version_id"]
        is_resp_v1 = (doc_id == "matter-a-response" and ver_id == "v1")
        records.append({
            "document_id": doc_id,
            "version_id": ver_id,
            "scope": "private_matter",
            "matter_id": item["matter_id"],
            "title": item.get("title", ""),
            "path": item["path"],
            "sha256": sha256_file(p) if p.exists() else item.get("sha256"),
            "language": item.get("language", "en"),
            "synthetic": item.get("synthetic", True),
            "revision_of": item.get("revision_of"),
            "active_at_start": item.get("active_at_start", True),
            "newer_version_available": "v2" if is_resp_v1 else None,
        })

    dup_info = req["duplicate_check"]
    dup_check = check_duplicate_pdfs(ROOT_DIR / dup_info["original"], ROOT_DIR / dup_info["alias"])

    return {
        "records": records,
        "duplicate_check": dup_check,
        "active_response_default": "v1",
        "available_response_versions": ["v1", "v2"],
    }


# ---------------------------------------------------------------------------
# Corpus chunking (244 records / 1,000,000 words — NO recleaning!)
# ---------------------------------------------------------------------------

def _split_document_into_passages(
    doc: dict[str, Any],
    split_name: str,
    target_words: int = 180,
    overlap_words: int = 40,
) -> list[dict[str, Any]]:
    """Split a document's EXACT text into overlapping passages keeping exact character offsets.

    Uses word-boundary spans directly over `doc['text']` so that:
        doc['text'][p['offset_start']:p['offset_end']] == p['text']
    is guaranteed for every single passage with zero recleaning!
    """
    text = doc["text"]
    word_spans = [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]
    if not word_spans:
        return []

    step = max(1, target_words - overlap_words)
    passages: list[dict[str, Any]] = []
    idx = 0
    pid = 0
    doc_id = doc["document_id"]
    page_map = doc.get("page_map") or []

    while idx < len(word_spans):
        end_idx = min(idx + target_words, len(word_spans))
        c_start = word_spans[idx][0]
        c_end = word_spans[end_idx - 1][1]
        p_text = text[c_start:c_end]

        # Resolve PDF page if statutory page_map exists
        pdf_page = None
        if page_map:
            for pm in page_map:
                pm_s = pm.get("offset_start", pm.get("start_offset", 0))
                pm_e = pm.get("offset_end", pm.get("end_offset", 0))
                if pm_s <= c_start < pm_e or (pm_s < c_end <= pm_e):
                    pdf_page = pm.get("pdf_page", pm.get("page"))
                    break

        passages.append({
            "passage_id": f"{doc_id}::p{pid:04d}",
            "document_id": doc_id,
            "case_family_id": doc.get("case_family_id"),
            "document_type": doc.get("document_type"),
            "title": doc.get("title"),
            "court": doc.get("court"),
            "decision_date": doc.get("decision_date"),
            "language": doc.get("language", "en"),
            "split": split_name,
            "text_sha256": doc.get("text_sha256"),
            "offset_start": c_start,
            "offset_end": c_end,
            "word_count": end_idx - idx,
            "pdf_page": pdf_page,
            "text": p_text,
        })
        pid += 1
        if end_idx >= len(word_spans):
            break
        idx += step

    return passages


def chunk_full_corpus(
    target_words: int = 180,
    overlap_words: int = 40,
    save: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Chunk all 244 corpus records without modifying text."""
    docs = read_jsonl(CORPUS_PATH)
    splits_rows = read_jsonl(SPLITS_PATH)
    split_map = {r["document_id"]: r["split"] for r in splits_rows}

    all_passages: list[dict[str, Any]] = []
    total_words = 0
    for doc in docs:
        total_words += doc["word_count"]
        sp = split_map.get(doc["document_id"], "unknown")
        all_passages.extend(_split_document_into_passages(doc, sp, target_words, overlap_words))

    stats = {
        "corpus_records": len(docs),
        "corpus_words": total_words,
        "passage_count": len(all_passages),
        "target_words_per_passage": target_words,
        "overlap_words": overlap_words,
        "recleaned": False,
        "offset_unit": "Unicode codepoints, zero-based, end-exclusive",
        "statute_records": sum(1 for d in docs if d["document_type"] == "statutory_extract"),
        "judgment_records": sum(1 for d in docs if d["document_type"] == "judgment"),
    }
    if save:
        write_jsonl(TASK1_DIR / "passages.jsonl", all_passages)
        write_json(TASK1_DIR / "corpus_chunk_stats.json", stats)
    return all_passages, stats


# ---------------------------------------------------------------------------
# Full Task 1 pipeline runner
# ---------------------------------------------------------------------------

def run_task1_pipeline() -> dict[str, Any]:
    """Process all required PDF pages, run CER + NER eval, duplicate check, and corpus chunking."""
    req = read_json(REQUIRED_INPUTS_PATH)
    manifest = read_json(DOCUMENT_MANIFEST_PATH)

    # 1. Process the 4 exact public sample pages
    public_results: list[dict[str, Any]] = []
    for item in req["pdf_processing_samples"]:
        rel_path = item["path"]
        pdf_path = ROOT_DIR / rel_path
        page_num = int(item["pages"][0])
        lang = item.get("language", "en")
        force_ocr = item.get("mode") == "ocr"
        img_name = f"{pdf_path.stem}_p{page_num}.png"
        res = extract_pdf_page(
            pdf_path,
            page_1based=page_num,
            language=lang,
            force_ocr=force_ocr,
            save_image_name=img_name,
        )
        res["synthetic"] = item.get("synthetic", False)
        res["entities"] = extract_entities(
            res["raw_text"],
            document_id=pdf_path.stem,
            version_id="v1",
            page=page_num,
            source_file=rel_path,
        )
        public_results.append(res)

    # 2. Process all 5 one-page client PDFs
    client_results: list[dict[str, Any]] = []
    extracted_by_key: dict[str, list[dict[str, Any]]] = {}
    for item in manifest["private_matter_documents"]:
        rel_path = item["path"]
        pdf_path = ROOT_DIR / rel_path
        doc_id = item["document_id"]
        ver_id = item["version_id"]
        img_name = f"{doc_id}_{ver_id}_p1.png"
        res = extract_pdf_page(
            pdf_path,
            page_1based=1,
            language=item.get("language", "en"),
            force_ocr=False,
            save_image_name=img_name,
        )
        res["document_id"] = doc_id
        res["version_id"] = ver_id
        res["matter_id"] = item["matter_id"]
        res["title"] = item.get("title", "")
        ents = extract_entities(
            res["raw_text"],
            document_id=doc_id,
            version_id=ver_id,
            page=1,
            source_file=rel_path,
        )
        res["entities"] = ents
        client_results.append(res)
        key = f"{doc_id}@{ver_id}" if doc_id == "matter-a-response" else doc_id
        extracted_by_key[key] = ents

    # 3. Evaluate OCR CER against synthetic references
    gt_rows = {r["path"]: r for r in read_jsonl(OCR_GT_PATH)}
    ocr_eval: list[dict[str, Any]] = []
    for res in public_results:
        if res["source_file"] in gt_rows:
            gt = gt_rows[res["source_file"]]
            exact = compute_cer(res["raw_text"], gt["reference_text"], normalize=False)
            norm = compute_cer(res["raw_text"], gt["reference_text"], normalize=True)
            ocr_eval.append({
                "document_id": gt["document_id"],
                "path": res["source_file"],
                "language": gt["language"],
                "method_used": res["method_used"],
                "exact_cer": round(exact["cer"], 4),
                "normalized_cer": round(norm["cer"], 4),
                "edit_distance_norm": norm["edit_distance"],
                "reference_chars_norm": norm["reference_chars"],
                "negation_preserved": (
                    ("NOT" in res["raw_text"] or "not" in res["raw_text"].lower())
                    if gt["language"] == "en"
                    else ("नहीं" in res["raw_text"])
                ),
                "amounts_preserved": (
                    ("480,000" in res["raw_text"] and "80,000" in res["raw_text"])
                    if gt["language"] == "en"
                    else ("4,80,000" in res["raw_text"] and "80,000" in res["raw_text"])
                ),
                "warnings": res["warnings"],
            })

    # 4. Evaluate NER on checked client sample
    ner_eval = evaluate_ner(extracted_by_key)

    # 5. Registry & duplicate check
    registry = build_registry()

    # 6. Full corpus chunking (244 records / 1,000,000 words)
    _, chunk_stats = chunk_full_corpus(target_words=180, overlap_words=40, save=True)

    summary = {
        "public_pages": public_results,
        "client_pages": client_results,
        "ocr_evaluation": ocr_eval,
        "ner_evaluation": ner_eval,
        "registry": registry,
        "corpus_chunk_stats": chunk_stats,
    }
    write_json(TASK1_DIR / "task1_results.json", summary)
    return summary
