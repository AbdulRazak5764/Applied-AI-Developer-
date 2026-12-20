# Demo Video Script (3–4 Minutes)

Start the app first:
```powershell
streamlit run app.py
```

1. **0:00–0:35 · Overview & Task 1 (Ingestion, OCR, NER)**
   - Show Overview metrics (244 docs / 1M words).
   - Open **Task 1 → PDF & OCR Inspector**: view `controlled_ocr_en_scan.pdf` side-by-side image vs text (CER=0.0000, `"NOT"` and `"INR 80,000"` preserved).
   - Briefly show **OCR CER & NER Scores** (explain Hindi `hin.traineddata` limitation) and **Duplicate Check** (`IDENTICAL_CONTENT_ALIAS_RETAINED`).

2. **0:35–1:25 · Task 2 (Search & GraphRAG) & Task 3 (Reranker)**
   - Open **Task 2 → Interactive Q&A**: select *Use Client A petition (auto-derived Q10)*, run **Hybrid**, show cited answer + source offsets.
   - Toggle **Apply Task 3 Reranker** to show `Hybrid + Reranker` (`pointwise_bce`, Passage MRR@5 improved 0.475 → 0.575).
   - Open **GraphRAG tab**: show the 12-record graph, examined path, and honest negative result (MRR@5 drop on saturated queries).

3. **1:25–2:30 · Task 4 (Comparison, Claim Checks & Client A Minutes)**
   - Open **Task 4 → Payment Account Comparison**: show petition (`INR 80,000`, date `missing`) vs `response_v1` (`INR 480,000`, `28 March 2026`). Open source sentence expanders.
   - Switch sidebar reply version to **`v2`** → show date updates to `30 March 2026`, petition date stays `missing`, and counterfactual `C03` (`supported`) vs `C04` (`unsupported`).
   - Show **Claim Checker (C01–C09)**: 9/9 accuracy, 0% FAR, `C07` blocked without leaking Client B.
   - Show **Client A Meeting Roles & Minutes**: initial vs fine-tuned macro-F1, `not stated` assignees/deadlines, tentative demand letter kept separate.

4. **2:30–3:30 · Task 5 (Client Separation, Speed Benchmark & Failure Handling)**
   - Switch sidebar to **Client B (`matter-b`)**: confirm Client A's PDFs, `A-CEDAR-741`, transcript, and minutes are completely hidden.
   - Open **Task 5 → Dependability & Checks**: show **6.76× speedup** (9,930 ms → 1,470 ms for 10 queries) and trigger **Simulated Failure** (`unreadable_pdf`) showing structured error trace.
   - Close with quick mention of limitations & README reproduction commands.
