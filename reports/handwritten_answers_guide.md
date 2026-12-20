# Reference Sheet for Your 10 Handwritten Answers (Page 12)

> **Important:** Copy these concisely in your OWN handwriting (2–4 lines each), scan all 10 numbered answers into a single PDF, and upload to Google Drive for the submission form. Every number and citation below comes directly from your actual runs.

---

### 1. PDF/OCR Extraction & Meaning Preservation
- Processed `data/raw_pdfs/controlled_ocr_en_scan.pdf` page 1 (`tesseract_eng`, `norm_CER = 0.0000`, `exact_CER = 0.0157`).
- Source phrase: `"The invoice has NOT been fully paid."` → extracted with `"NOT"`, `"INR 480,000"`, and `"INR 80,000"` preserved.
- Code: `extract_pdf_page()` + `normalize_nfkc()` in `vaidh/task1_ingest.py`; output logged in `artifacts/task1/task1_results.json`.

### 2. Duplicate Check & Preserved Old Source Link
- Compared `statute_contract_source_hi.pdf` vs `statute_contract_source_hi_duplicate.pdf` via SHA-256 (`99f550c80981edcd...`) & byte size (`1844543` bytes) → `IDENTICAL_CONTENT_ALIAS_RETAINED`.
- Code: `check_duplicate_pdfs()` in `vaidh/task1_ingest.py`; `artifacts/task1/task1_results.json`.
- After selecting `response_v2.pdf`, old citation `matter-a-response` `version_id="v1"` still opens the original `"28 March 2026"` sentence and flags `newer_version_available="v2"`.

### 3. Sparse vs Dense vs Hybrid on Q01 + Coverage
- For `Q01`: Sparse #1 = `sc-2438a5933b0f5db1`, Dense #1 = `sc-796c056cd27c4167`, Hybrid #1 = `sc-796c056cd27c4167`.
- Full index coverage: **244 records / 1,000,000 words / 7,193 passages** (`artifacts/task2/index_stats.json`).
- Code: `LegalSearchEngine.search()` in `vaidh/task2_search.py` (BM25 + 256-d LSA + RRF k=60).

### 4. GraphRAG Path & OFF vs ON Average Scores
- Path examined: `sc-796c056cd27c4167 -> CONTRACT_ACT::SEC_74 -> sc-7e4e483983b04ca5` (`MENTIONS_SECTION`) from 12-record graph (`artifacts/task2/knowledge_graph.json`).
- 3-case averages (`Q01, Q04, Q09`): OFF Doc R@5=`1.0000`, MRR@5=`0.8333`, Pas MRR@5=`0.7500` vs ON Doc R@5=`1.0000`, MRR@5=`0.7500`, Pas MRR@5=`0.6667`.
- Scores dropped slightly because Hybrid was already saturated (R@5=1.0000); inserting graph neighbors after rank 1 pushed down the exact reference passage on Q04 (`vaidh/task2_search.py`).

### 5. Hard-Negative Training Row & Leakage Guard
- Row `R002` (`T01`, doc `sc-053834f2b5372087`, offsets `9503:9947`): label `0` (`hard_negative`).
- Reason: Hard negative: shares generic legal terms (agreement) from another case but does not address the queried issue.
- Leakage guard: `scripts/build_task3_dataset.py` asserts `split_by_doc[doc_id] == 'train'` and excludes all `retrieval_reference_passages.jsonl` IDs/snippets (`artifacts/task3/dataset_audit.json`).

### 6. Task 3 Ablation Runs & Recall@5 / MRR@5
- Two runs changing only objective: `pointwise_bce` vs `pairwise_ranknet` (same 10 features, 83 pairs, frozen after val MRR@5=0.7083 selection).
- Public Q01–Q10: Hybrid Doc R@5=`1.0000` MRR@5=`0.8750` Pas MRR@5=`0.4750`; Pointwise Doc R@5=`1.0000` MRR@5=`0.9000` Pas MRR@5=`0.5750`; Pairwise MRR@5=`0.8833` Pas MRR@5=`0.5700`.
- Code: `fit_pointwise_reranker()` & `fit_pairwise_reranker()` in `vaidh/task3_rerank.py`; log `artifacts/task3/task3_results.json`.

### 7. Fixed 28 March Claim Decisions & Petition Missing Date
- Fixed claim `"The reply says that INR 480,000 was paid on 28 March 2026."`: with `v1` (`C03`) → `supported` (`matched_party_assertion`); with `v2` (`C04`) → `unsupported` (`date_mismatch`).
- Petition's missing payment date is stored as `value=None, status="missing"` (never borrowed from invoice/due/reply dates) in `extract_payment_fields_from_text()` (`vaidh/task4_review.py`, `artifacts/task4/comparison_v2.json`).

### 8. Fine-Tuned Meeting Role Model & Minutes Handling
- Initial macro-F1 = `0.0139` → Fine-tuned macro-F1 = `0.6664` (+0.6525, best epoch 6).
- Context (`Prev | Next` turns in `scripts/train_task4_meeting.py`) distinguishes firm decisions (`M04`) from tentative suggestions (`M10` demand letter proposal kept under Open Questions).
- `generate_client_a_minutes()` (`vaidh/task4_review.py`) keeps missing assignee/deadline as `"not stated"` (`M09` no-dues copy request) and marks `M11` as deferred (`artifacts/task4/client_a_minutes.json`).

### 9. Revision Update & Client B Isolation
- After selecting `response_v2.pdf`, Client A current reply date is `2026-03-30`, while old `v1` citation still opens `2026-03-28`.
- Switching to Client B returns Malabar Trading vs Coastal Devices (`INR 160,000 paid on 7 April 2026`); `A-CEDAR-741` leak=`False`, meeting leak=`False`.
- Enforced by `get_client_scoped_resources()` (`vaidh/task5_dependability.py`) and cross-matter block in `check_claim_against_evidence()` (`artifacts/task5/task5_results.json`).

### 10. Optimisation Benchmark (Before/After)
- Tested replacing naive per-query linear rescan with pre-indexed BM25 postings + vectorized 256-d LSA (`run_latency_ram_benchmark()` in `vaidh/task5_dependability.py`).
- 3 repeats of Q01–Q10 (full 1M words, no query cache): BEFORE mean=`9929.7` ms (RAM `349.8` MiB) → AFTER mean=`1469.8` ms (RAM `350.0` MiB), **6.76× faster** (85.2% reduction).
- Kept change because quality stayed at Doc Recall@5=`1.0000` with negligible RAM change (`artifacts/task5/task5_results.json`).
