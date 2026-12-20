# Vaidh — Applied AI Legal Assistant

**Exploration Lab, IIT Kanpur · Applied AI Developer Assignment (Individual Submission)**

Vaidh is a local, CPU-only Streamlit application that helps lawyers ingest PDFs/scans, search a **1,000,000-word Indian legal corpus (244 records)** with Sparse/Dense/Hybrid + GraphRAG + trained Reranking, dynamically compare conflicting payment accounts, verify citations against exact source passages (with strict client isolation), and understand legal meetings using a fine-tuned contextual semantic role classifier.

> **Every result opens its source** (document ID, page or turn ID, exact character offsets, and version status).

---

## Quick Start (Fresh Copy)

### Requirements
- **Software:** Python 3.10+ (tested on Python 3.13.3 on Windows), Tesseract OCR (`eng` installed at `C:\Program Files\Tesseract-OCR\tesseract.exe` or on `PATH`).
- **Hardware:** CPU-only (no GPU, no paid APIs, no login required). Tested on Windows laptop CPU.
- **Data placement:** Place the supplied `data/` folder inside the project root (`Applied_AI_Student_Pack/data/`).

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Full Reproducible Pipeline (optional — precomputed artifacts are included!)
```bash
# Task 1: PDF/OCR extraction, CER, NER eval, duplicate check, corpus chunking (244 docs / 1M words)
python scripts/run_task1.py

# Task 2: Build full-corpus Sparse/Dense/Hybrid indexes, eval Q01–Q10, 12-record GraphRAG
python scripts/run_task2.py

# Task 3: Build 83 checked train/val relevance pairs (zero leakage), train & ablate rerankers
python scripts/build_task3_dataset.py
python scripts/train_task3_reranker.py

# Task 4 Part 1: Dynamic payment comparison & C01–C09 claim checks
python scripts/run_task4_claims.py

# Task 4 Part 2: Fine-tune compact pretrained BERT-Tiny (google/bert_uncased_L-2_H-128_A-2) + Client A minutes
python scripts/train_task4_meeting.py

# Task 5: Before/after latency & RAM benchmark, client isolation, revision & failure checks
python scripts/run_task5_benchmarks.py

# Reports: Generate Technical Report PDF (<=2 pages), handwritten answers guide & demo script
python scripts/generate_reports.py
```

### 3. Launch the Streamlit UI
```bash
streamlit run app.py
```

### 4. Reset Demo State
Delete generated files under `artifacts/` and re-run the scripts above (data under `data/` is never modified).

---

## Key Measured Results

| Task | Metric | Result |
|---|---|---|
| **Task 1** | OCR CER (`controlled_ocr_en_scan.pdf` p.1) | **0.0000 normalized** (0.0157 exact; `NOT` & amounts preserved) |
| **Task 1** | OCR CER (`controlled_ocr_hi_scan.pdf` p.1) | 0.7524 (limitation: local Tesseract lacks `hin.traineddata`) |
| **Task 1** | NER Eval (5 client PDFs, 36 gold entities) | P=0.7955, R=0.9722, **F1=0.8750** |
| **Task 1** | Hindi Duplicate Check | `IDENTICAL_CONTENT_ALIAS_RETAINED` (exact SHA-256 match) |
| **Task 1** | Corpus Chunking (no recleaning) | **244 records, 1,000,000 words → 7,193 passages** |
| **Task 2** | Sparse BM25 (Q01–Q10) | Doc R@5=**1.0000**, MRR@5=**0.8750**; Pas R@5=0.7500, MRR@5=0.5283 |
| **Task 2** | Dense 256-d LSA (Q01–Q10) | Doc R@5=0.9000, MRR@5=0.7333; Pas R@5=0.4000, MRR@5=0.3500 |
| **Task 2** | Hybrid RRF k=60 (Q01–Q10) | Doc R@5=**1.0000**, MRR@5=**0.8750**; Pas R@5=0.6000, MRR@5=0.4750 |
| **Task 2** | GraphRAG (12 records, Q01/Q04/Q09) | OFF Pas MRR@5=0.7500 → ON Pas MRR@5=0.6667 (honest negative result) |
| **Task 3** | Dataset (strict train split, zero leakage) | **83 checked pairs**, 18 questions, 18 families (4 val families) |
| **Task 3** | Reranker Ablation (Q01–Q10, 20-cand pool) | Hybrid Pas MRR@5 **0.4750** → Pointwise BCE **0.5750 (+0.100)** / Pairwise **0.5700** |
| **Task 4** | Claim Checks (C01–C09) | **9/9 (100% Accuracy, 0.0% FAR, 3/3 supported accepted)** |
| **Task 4** | Meeting Role Model (`bert_uncased_L-2_H-128_A-2`) | Initial macro-F1 **0.0139** → Fine-tuned **0.6664 (+0.6525)** (acc 0.6617) |
| **Task 5** | Latency (10 queries, full 1M words, 3 repeats) | **9,929.7 ms → 1,469.8 ms (6.76× faster, 85.2% reduction)** |
| **Task 5** | Client B Isolation & Revision Check | **Passed** (zero `A-CEDAR-741` or Client A meeting leak; v1 preserved) |

---

## Project Structure
```
app.py                          # Main Streamlit UI covering Tasks 1–5
requirements.txt                # Python dependencies
vaidh/
  config.py                     # Paths, constants, 12-label schema
  utils.py                      # SHA-256, NFKC, CER, overlap, tokenization
  task1_ingest.py               # Native/OCR extraction, CER, NER, chunking
  task2_search.py               # BM25, 256-d LSA Dense, RRF Hybrid, GraphRAG
  task3_rerank.py               # Pointwise BCE vs Pairwise RankNet reranker
  task4_review.py               # Dynamic payment comparison, claims, minutes
  task5_dependability.py        # Isolation, latency/RAM benchmark, failures
scripts/                        # Reproducible CLI runners & packaging scripts
artifacts/                      # Saved indexes, checkpoints, logs, predictions
reports/                        # technical_report.pdf, handwritten guide, demo script
```

---

## Disclosures

### Reused Libraries & Pretrained Models
- **UI & Data:** Streamlit, Pandas, NumPy, SciPy, NetworkX, psutil, ReportLab
- **PDF & OCR:** PyMuPDF (`fitz`), PyPDF2, pytesseract + Tesseract OCR v5.5 (`eng`), Pillow
- **ML & NLP:** scikit-learn (`TfidfVectorizer`, `TruncatedSVD`, `LogisticRegression`), PyTorch, Hugging Face Transformers (`google/bert_uncased_L-2_H-128_A-2`, `bert-base-uncased` fast tokenizer)

### Significant AI Assistance Disclosure
Significant coding assistance was provided by an AI coding assistant (Antigravity) for modular architecture, implementation, debugging, documentation, and report generation. All scripts were executed locally against the supplied dataset, and all reported metrics come directly from saved local logs and predictions.

### Known Limitations & Unfinished Work
1. **Hindi OCR (`hin.traineddata`):** Not installed locally in Tesseract, so `controlled_ocr_hi_scan.pdf` fell back to English OCR (high CER). Installing `hin.traineddata` enables proper Devanagari OCR.
2. **Dense Encoder:** Uses local 256-d TF-IDF+SVD (LSA) rather than a large neural bi-encoder to guarantee fast offline CPU execution.
3. **GraphRAG Fusion:** Inserting 1–2 hop graph neighbors right after rank 1 lowered MRR@5 on Q01/Q04/Q09 because Hybrid was already saturated (Doc R@5=1.0000).
4. **Rule-based Claim Checker:** Achieves 9/9 on C01–C09 but may fall back to `needs_review` on subtle paraphrased claims outside regex patterns.
5. **Submission-side manual items:** Recording the 3–4 min demo video (`reports/demo_video_script.md`) and handwriting/scanning the 10 answers (`reports/handwritten_answers_guide.md`) must be completed by the applicant before submitting the Google Form.
