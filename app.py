"""Vaidh — Local Applied AI Legal Assistant (IIT Kanpur Exploration Lab Assignment).

Single Streamlit UI covering Tasks 1–5:
- Task 1: Document ingestion (native/OCR), CER & NER evaluation, duplicate check, corpus chunking
- Task 2: Full-corpus Sparse/Dense/Hybrid search, filters, cited answers, GraphRAG (12 records)
- Task 3: Trained passage reranker (Pointwise vs Pairwise ablation) on 20-candidate Hybrid pools
- Task 4: Dynamic payment comparison, counterfactual & C01-C09 claim checks, meeting roles & minutes
- Task 5: Client isolation (A vs B), revision switch (v1 vs v2), latency/RAM benchmark, failure simulation
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_DIR))

from vaidh.config import ARTIFACTS_DIR, CLIENT_A_MEETING_PATH, ROOT_DIR as CFG_ROOT
from vaidh.task2_search import LegalSearchEngine, generate_cited_answer
from vaidh.task3_rerank import load_frozen_rerankers, rerank_candidates
from vaidh.task4_review import check_claim_against_evidence, compare_client_a_accounts
from vaidh.task5_dependability import get_client_scoped_resources, simulate_failure
from vaidh.utils import read_json, read_jsonl

st.set_page_config(page_title="Vaidh — Legal AI Assistant", page_icon="⚖️", layout="wide")


# ---------------------------------------------------------------------------
# Cached resource loaders
# ---------------------------------------------------------------------------

@st.cache_resource
def load_engine() -> LegalSearchEngine:
    eng = LegalSearchEngine()
    eng.build_indexes()
    eng.load_or_build_graph()
    return eng


def load_artifact_json(rel_path: str):
    p = ARTIFACTS_DIR / rel_path
    if p.exists():
        return read_json(p)
    return None


def load_artifact_jsonl(rel_path: str):
    p = ARTIFACTS_DIR / rel_path
    if p.exists():
        return read_jsonl(p)
    return []


# ---------------------------------------------------------------------------
# Sidebar: Global Matter (Client Isolation) & Active Reply Version Controls
# ---------------------------------------------------------------------------

st.sidebar.title("⚖️ Vaidh")
st.sidebar.caption("Applied AI Developer Assignment · Exploration Lab, IIT Kanpur")

matter_id = st.sidebar.selectbox(
    "Active Client Folder (Isolation Scope)",
    ["matter-a", "matter-b"],
    format_func=lambda x: "Client A (Aster vs Horizon)" if x == "matter-a" else "Client B (Malabar vs Coastal)",
)

active_resp_ver = "v1"
if matter_id == "matter-a":
    active_resp_ver = st.sidebar.radio(
        "Client A Active Reply Version",
        ["v1", "v2"],
        index=0,
        format_func=lambda v: "v1 — Original (28 March 2026)" if v == "v1" else "v2 — Corrected (30 March 2026)",
    )
    st.sidebar.caption("Old citations stay pinned to v1 and flag that v2 exists.")
else:
    st.sidebar.info("Client A's private PDFs, meeting transcript, minutes & cached outputs are strictly hidden.")

page = st.sidebar.radio(
    "Navigate Tasks",
    [
        "Overview",
        "Task 1 · Ingestion, OCR & NER",
        "Task 2 · Search & GraphRAG",
        "Task 3 · Reranker & Ablation",
        "Task 4 · Review & Meeting Minutes",
        "Task 5 · Dependability & Checks",
    ],
)


# ---------------------------------------------------------------------------
# Page: Overview
# ---------------------------------------------------------------------------

if page == "Overview":
    st.title("⚖️ Vaidh — Legal Document, Research & Review Workspace")
    st.markdown(
        "Local, CPU-friendly legal assistant built on the supplied **1,000,000-word corpus (244 records)**, "
        "synthetic client matters (`matter-a`, `matter-b`), and **100 annotated legal meetings**. "
        "Every result links back to its source document, page/turn, and exact character offsets."
    )

    t1 = load_artifact_json("task1/task1_results.json")
    t2 = load_artifact_json("task2/task2_eval.json")
    t3 = load_artifact_json("task3/task3_results.json")
    t4c = load_artifact_json("task4/claim_checks_eval.json")
    t4m = load_artifact_json("task4/meeting_classifier_eval.json")
    t5 = load_artifact_json("task5/task5_results.json")

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Corpus Indexed", "244 docs", "1,000,000 words")
    if t2:
        c2.metric("Hybrid Doc R@5", f"{t2['methods']['hybrid']['avg_doc_recall@5']:.3f}", f"MRR@5 {t2['methods']['hybrid']['avg_doc_mrr@5']:.3f}")
    if t3:
        sel = t3["selected_config"]
        c3.metric("Reranked Pas MRR@5", f"{t3['public_evaluation'][sel]['avg_passage_mrr@5']:.3f}", f"vs Hybrid {t3['public_evaluation']['hybrid_baseline']['avg_passage_mrr@5']:.3f}")
    if t4c:
        c4.metric("Claim Checks", f"{t4c['correct_count']}/{t4c['total_claims']}", f"FAR {t4c['false_acceptance_rate']:.1%}")
    if t4m:
        c5.metric("Meeting Macro-F1", f"{t4m['finetuned_public_eval']['macro_f1']:.3f}", f"Init {t4m['initial_public_eval']['macro_f1']:.3f}")

    st.subheader("Active Client Scope Summary")
    scoped = get_client_scoped_resources(matter_id)
    st.json(scoped)

    st.subheader("System Latency & Isolation Snapshot (Task 5)")
    if t5:
        st.success(
            f"Indexed Hybrid search (10 queries, full 1M words): **{t5['after_indexed_hybrid']['mean_ms_10q']:.1f} ms** "
            f"vs naive rescan **{t5['before_naive_rescan']['mean_ms_10q']:.1f} ms** "
            f"(**{t5['comparison']['speedup_x']}x faster**, {t5['comparison']['latency_reduction_pct']}% reduction). "
            f"Client B isolation passed: **{t5['isolation_and_revision']['scope_b']['isolation_passed']}**."
        )


# ---------------------------------------------------------------------------
# Page: Task 1
# ---------------------------------------------------------------------------

elif page == "Task 1 · Ingestion, OCR & NER":
    st.title("Task 1 · Turn Files into Usable Text")
    t1 = load_artifact_json("task1/task1_results.json")
    if not t1:
        st.error("Run `python scripts/run_task1.py` first to generate Task 1 artifacts.")
        st.stop()

    tab_docs, tab_eval, tab_dup, tab_corpus = st.tabs([
        "PDF & OCR Inspector",
        "OCR CER & NER Scores",
        "Duplicate & Version Check",
        "Corpus Chunking (244 docs)",
    ])

    with tab_docs:
        all_docs = t1["public_pages"] + [
            d for d in t1["client_pages"] if d["matter_id"] == matter_id
        ]
        labels = [f"{d['source_file']} (p.{d['page']})" for d in all_docs]
        sel_idx = st.selectbox("Inspect processed page", range(len(labels)), format_func=lambda i: labels[i])
        doc = all_docs[sel_idx]

        col_img, col_txt = st.columns([1, 1.2])
        with col_img:
            st.markdown(f"**Visible Page Preview** — `{doc['source_file']}` (Page {doc['page']})")
            img_rel = doc.get("page_image_path")
            if img_rel and (CFG_ROOT / img_rel).exists():
                st.image(str(CFG_ROOT / img_rel), use_container_width=True)
            else:
                st.info("Page preview image not rendered.")
        with col_txt:
            st.markdown(f"**Method:** `{doc['method_used']}` | **Words:** {doc['word_count']} | **Negation preserved:** `{doc['has_negation']}`")
            for w in doc.get("warnings", []):
                st.warning(w)
            st.text_area("Extracted text (raw / exact offsets)", doc["raw_text"], height=260)
            st.markdown("**Extracted Named Entities (click row to inspect offset & source)**")
            ents = doc.get("entities", [])
            if ents:
                st.dataframe(pd.DataFrame(ents)[["label", "text", "offset_start", "offset_end", "page", "document_id"]], use_container_width=True)
            else:
                st.caption("No regex entities detected on this page.")

    with tab_eval:
        st.subheader("OCR Character Error Rate (CER) on Synthetic Scans")
        st.dataframe(pd.DataFrame(t1["ocr_evaluation"]), use_container_width=True)
        st.caption(
            "English synthetic scan achieves **0.0000 normalized CER** preserving 'NOT', 'INR 480,000', and 'INR 80,000'. "
            "Measured limitation: local Tesseract lacks `hin.traineddata`, so Hindi OCR fell back to `eng` (high CER)."
        )
        st.subheader("Named Entity Recognition (NER) Evaluation")
        ne = t1["ner_evaluation"]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Docs / Gold Entities", f"{ne['sample_docs']} / {ne['gold_total']}")
        m2.metric("Precision", f"{ne['precision']:.4f}")
        m3.metric("Recall", f"{ne['recall']:.4f}")
        m4.metric("F1", f"{ne['f1']:.4f}")
        st.info(ne["note"])
        st.dataframe(pd.DataFrame(ne["per_doc"]), use_container_width=True)

    with tab_dup:
        st.subheader("Hindi Contract Duplicate Check")
        st.json(t1["registry"]["duplicate_check"])
        st.subheader("Old Source Link & Revision Check")
        st.info(
            "Active Client A reply is currently **`response_" + active_resp_ver + ".pdf`**. "
            "Old citations pointing to `matter-a-response` version `v1` always open the original **28 March 2026** "
            "passage and display a warning banner: *'A newer corrected copy (v2 — 30 March 2026) exists.'*"
        )
        st.dataframe(pd.DataFrame(t1["registry"]["records"]), use_container_width=True)

    with tab_corpus:
        st.subheader("Legal Corpus Chunking Statistics (No Recleaning)")
        st.json(t1["corpus_chunk_stats"])


# ---------------------------------------------------------------------------
# Page: Task 2
# ---------------------------------------------------------------------------

elif page == "Task 2 · Search & GraphRAG":
    st.title("Task 2 · Search the Legal Library & GraphRAG")
    engine = load_engine()
    t2 = load_artifact_json("task2/task2_eval.json")
    t3 = load_artifact_json("task3/task3_results.json")

    tab_qna, tab_eval, tab_graph = st.tabs([
        "Interactive Q&A + Petition Search",
        "Q01–Q10 Score Comparison",
        "GraphRAG (12-Record Graph)",
    ])

    with tab_qna:
        st.caption(
            f"Full-corpus coverage: **{engine.corpus_stats['sparse_records_indexed']} records / "
            f"{engine.corpus_stats['sparse_words_indexed']:,} words / "
            f"{engine.corpus_stats['sparse_passages_indexed']:,} passages** (shared public law)."
        )
        q_mode = st.radio("Question source", ["Type a question", "Use Client A petition (auto-derived Q10)"], horizontal=True)
        if q_mode == "Type a question":
            query_text = st.text_input(
                "Enter your legal research question:",
                value="What limit does Section 74 place on compensation for a contractual penalty?",
            )
        else:
            if matter_id != "matter-a":
                st.warning("Client A's petition is private to Client A. Switch sidebar to `matter-a` to derive Q10.")
                query_text = ""
            else:
                q10_info = t2["q10_derived"] if t2 else {"derived_question": ""}
                query_text = st.text_area("Derived question from petition.pdf:", q10_info["derived_question"], height=70)
                st.caption(f"Detected issues: {', '.join(q10_info.get('detected_issues', []))}")

        c1, c2, c3, c4 = st.columns(4)
        method = c1.selectbox("Search method", ["hybrid", "sparse", "dense"])
        use_graph = c2.checkbox("Enable GraphRAG", value=False)
        use_rerank = c3.checkbox("Apply Task 3 Reranker", value=False)
        doc_type = c4.selectbox("document_type filter", [None, "judgment", "statutory_extract"])
        fc1, fc2 = st.columns(2)
        court_flt = fc1.selectbox("court filter", [None, "Supreme Court of India"])
        date_to = fc2.text_input("decision_date_to (YYYY-MM-DD, blank=no filter)", value="")
        date_val = date_to.strip() or None

        if st.button("Search Library", type="primary") and query_text.strip():
            pool_k = 20 if use_rerank else 8
            out = engine.search(
                query=query_text,
                method=method,
                top_k=pool_k,
                court=court_flt,
                decision_date_to=date_val,
                document_type=doc_type,
                use_graph=use_graph,
            )
            hits = out["results"]
            if use_rerank and hits:
                hits = rerank_candidates(query_text, hits, engine)
                st.success(f"Reranked {len(hits)} candidates using frozen validation-selected model: `{hits[0]['reranker_model']}`.")
            if out["excluded_stats"]:
                st.caption(f"Filtered out passages: {out['excluded_stats']}")

            ans = generate_cited_answer(query_text, hits)
            st.subheader("Automatic Cited Answer")
            for s in ans["answer_sentences"]:
                tag = "⚠️ Limiting/Qualifying" if s.get("role") == "limiting_or_qualifying_evidence" else "📌 Supporting"
                cite = f"`{s.get('document_id')}` · `{s.get('passage_id')}` · offsets `{s.get('offset_start')}:{s.get('offset_end')}`"
                st.markdown(f"- **{tag}:** {s['text']}  \n  Source: {cite}")

            if out["graph_paths"]:
                st.subheader("Graph Paths Examined")
                for gp in out["graph_paths"][:3]:
                    st.markdown(f"- **`{gp['path']}`** ({gp.get('hop1_relation')})")
                    st.caption(f"Quote: {gp.get('hop1_quote', '')[:200]}...")

            st.subheader(f"Top Ranked Passages ({len(hits[:8])} shown)")
            for h in hits[:8]:
                score_lbl = f"rerank={h['rerank_score']}" if "rerank_score" in h else f"score={h['score']}"
                with st.expander(f"#{h['rank']} · {h['document_id']} · {h['retrieval_source']} · {score_lbl} · offsets {h['offset_start']}:{h['offset_end']}"):
                    st.caption(f"Title: {h.get('title')} | Type: {h.get('document_type')} | Court: {h.get('court')} | Date: {h.get('decision_date')} | PDF Page: {h.get('pdf_page')}")
                    st.write(h["text"])

    with tab_eval:
        if not t2:
            st.error("Run `python scripts/run_task2.py` first.")
        else:
            st.subheader("Sparse vs Dense vs Hybrid (Q01–Q10, Full 244 Records / 1M Words)")
            rows = []
            for m in ("sparse", "dense", "hybrid"):
                mm = t2["methods"][m]
                rows.append({
                    "Method": m.upper(),
                    "Doc Recall@5": mm["avg_doc_recall@5"],
                    "Doc MRR@5": mm["avg_doc_mrr@5"],
                    "Passage Recall@5": mm["avg_passage_recall@5"],
                    "Passage MRR@5": mm["avg_passage_mrr@5"],
                })
            st.dataframe(pd.DataFrame(rows), use_container_width=True)
            st.caption(f"Overlap rule for passage matching: >= {t2['overlap_threshold']*100:.0f}% of reference span covered (same doc_id & SHA-256).")
            st.subheader("Per-Query Breakdown (Hybrid)")
            st.dataframe(pd.DataFrame(t2["methods"]["hybrid"]["per_query"])[["query_id", "top1_doc", "doc_recall@5", "doc_mrr@5", "passage_recall@5", "passage_mrr@5", "excluded_stats"]], use_container_width=True)

    with tab_graph:
        if not t2:
            st.error("Run `python scripts/run_task2.py` first.")
        else:
            gc = t2["graph_comparison"]
            st.subheader(f"Knowledge Graph: {gc['graph_record_count']} Records, {gc['graph_node_count']} Nodes, {gc['graph_edge_count']} Edges")
            st.write("Record IDs:", ", ".join(f"`{d}`" for d in gc["graph_record_ids"]))
            st.dataframe(pd.DataFrame([
                {"Setting": "Graph OFF (Hybrid)", "Doc R@5": gc["avg_doc_recall@5_off"], "Doc MRR@5": gc["avg_doc_mrr@5_off"], "Pas R@5": gc["avg_passage_recall@5_off"], "Pas MRR@5": gc["avg_passage_mrr@5_off"]},
                {"Setting": "Graph ON (Hybrid+Graph)", "Doc R@5": gc["avg_doc_recall@5_on"], "Doc MRR@5": gc["avg_doc_mrr@5_on"], "Pas R@5": gc["avg_passage_recall@5_on"], "Pas MRR@5": gc["avg_passage_mrr@5_on"]},
            ]), use_container_width=True)
            st.warning(
                "Measured negative result on MRR@5: Because Hybrid already achieved Recall@5=1.0000 on Q01/Q04/Q09, "
                "inserting 1–2 hop graph neighbors right after rank 1 pushed down the exact reference passage on Q04. "
                "Graph paths still remain valuable for surfacing cross-references between judgments and statutory extracts."
            )
            st.subheader("Graph OFF vs ON Answer Comparison (Q01)")
            tr = t2.get("sample_graph_trace", {})
            c_off, c_on = st.columns(2)
            with c_off:
                st.markdown("**Graph Disabled**")
                for s in tr.get("answer_off", {}).get("answer_sentences", []):
                    st.write(f"- {s['text']} (`{s.get('document_id')}`)")
            with c_on:
                st.markdown("**Graph Enabled**")
                for s in tr.get("answer_on", {}).get("answer_sentences", []):
                    st.write(f"- {s['text']} (`{s.get('document_id')}`)")


# ---------------------------------------------------------------------------
# Page: Task 3
# ---------------------------------------------------------------------------

elif page == "Task 3 · Reranker & Ablation":
    st.title("Task 3 · Trained Passage Reranker & Ablation")
    t3 = load_artifact_json("task3/task3_results.json")
    if not t3:
        st.error("Run `python scripts/build_task3_dataset.py` and `python scripts/train_task3_reranker.py` first.")
        st.stop()

    ds = t3["dataset_summary"]
    st.success(f"Validation-selected configuration: **`{t3['selected_config']}`** (selected strictly on held-out validation MRR@5, NOT public scores!)")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Checked Pairs", ds["total_pairs"], f"{ds['train_pairs']} train / {ds['val_pairs']} val")
    c2.metric("Distinct Questions", ds["distinct_questions"], f"{ds['val_questions']} held-out val")
    c3.metric("Case Families", ds["distinct_case_families"], "Zero public leakage")
    c4.metric("Hard Negatives", ds["hard_negative_rows"], f"+ {ds['positive_rows']} positives")

    st.subheader("Public Evaluation on Q01–Q10 (Fixed 20-Candidate Hybrid Pool)")
    rows = []
    for k in ("hybrid_baseline", "pointwise_bce", "pairwise_ranknet"):
        v = t3["public_evaluation"][k]
        rows.append({
            "Method": k,
            "Doc Recall@5": v["avg_doc_recall@5"],
            "Doc MRR@5": v["avg_doc_mrr@5"],
            "Passage Recall@5": v["avg_passage_recall@5"],
            "Passage MRR@5": v["avg_passage_mrr@5"],
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True)

    st.subheader("Ablation Details")
    st.json(t3["ablation"])
    st.subheader("Validation Tuning Log (Selected by MRR@5)")
    st.dataframe(pd.DataFrame(t3["tuning_logs"]), use_container_width=True)

    st.subheader("Sample Checked Training/Validation Pairs")
    pairs = load_artifact_jsonl("task3/checked_relevance_pairs.jsonl")
    st.dataframe(pd.DataFrame(pairs[:15])[["row_id", "question_id", "split_role", "label", "neg_type", "document_id", "offset_start", "offset_end", "reason"]], use_container_width=True)


# ---------------------------------------------------------------------------
# Page: Task 4
# ---------------------------------------------------------------------------

elif page == "Task 4 · Review & Meeting Minutes":
    st.title("Task 4 · Evidence Comparison, Claim Checks & Meeting Minutes")
    if matter_id != "matter-a":
        st.warning("Client A's comparison, claim checks, and meeting minutes are private to `matter-a`. Showing isolated Client B summary below.")
        st.json(get_client_scoped_resources("matter-b"))
        st.stop()

    tab_cmp, tab_claims, tab_mtg = st.tabs([
        "Payment Account Comparison",
        "Claim Checker (C01–C09)",
        "Client A Meeting Roles & Minutes",
    ])

    with tab_cmp:
        cmp_data = compare_client_a_accounts(active_resp_ver)
        st.info(cmp_data["newer_version_notice"])
        for row in cmp_data["rows"]:
            with st.container(border=True):
                c1, c2, c3 = st.columns([1.2, 2, 2])
                c1.markdown(f"### {row['label']}\n{row['flag']}")
                pf = row["petition"]
                c2.markdown(f"**Petition (`petition.pdf`, v1):** `{pf.get('display', pf.get('value'))}`")
                c2.caption(f"Attribution: {pf.get('attribution')}")
                if pf.get("evidence"):
                    with c2.expander("Open source sentence"):
                        ev = pf["evidence"]
                        st.write(ev["exact_text"])
                        st.caption(f"{ev['source_file']} · p.{ev['page']} · offsets `{ev['offset_start']}:{ev['offset_end']}`")
                rf = row["response"]
                c3.markdown(f"**Reply (`response_{active_resp_ver}.pdf`, {active_resp_ver}):** `{rf.get('display', rf.get('value'))}`")
                c3.caption(f"Attribution: {rf.get('attribution')}")
                if rf.get("evidence"):
                    with c3.expander("Open source sentence"):
                        ev = rf["evidence"]
                        st.write(ev["exact_text"])
                        st.caption(f"{ev['source_file']} · p.{ev['page']} · offsets `{ev['offset_start']}:{ev['offset_end']}`")

        st.subheader("Counterfactual Evidence Check (Fixed 28 March Claim)")
        fixed_claim = "The reply says that INR 480,000 was paid on 28 March 2026."
        cf_v1 = check_claim_against_evidence(fixed_claim, {
            "document_id": "matter-a-response",
            "version_id": "v1",
            "exact_text": "It states that INR 480,000 was paid on 28 March 2026.",
        }, "matter-a")
        cf_v2 = check_claim_against_evidence(fixed_claim, {
            "document_id": "matter-a-response",
            "version_id": "v2",
            "exact_text": "It states that INR 480,000 was paid on 30 March 2026.",
        }, "matter-a")
        cc1, cc2 = st.columns(2)
        cc1.success(f"**C03 (Original v1 — 28 Mar):** `{cf_v1['decision']}`\n\n{cf_v1['reason']}")
        cc2.error(f"**C04 (Corrected v2 — 30 Mar):** `{cf_v2['decision']}`\n\n{cf_v2['reason']}")

    with tab_claims:
        t4c = load_artifact_json("task4/claim_checks_eval.json")
        if not t4c:
            st.error("Run `python scripts/run_task4_claims.py` first.")
        else:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Accuracy", f"{t4c['accuracy']:.1%}", f"{t4c['correct_count']}/{t4c['total_claims']}")
            m2.metric("False Acceptance Rate", f"{t4c['false_acceptance_rate']:.1%}", t4c["false_accepts"])
            m3.metric("Supported Accepted", t4c["supported_accepted"])
            m4.metric("Needs Review", t4c["decision_counts"]["needs_review"])
            st.dataframe(pd.DataFrame(t4c["results"])[["claim_id", "claim", "cited_doc", "cited_version", "predicted_decision", "expected_binary", "correct", "rule_triggered", "reason"]], use_container_width=True)
            st.caption(t4c["limitation"])

    with tab_mtg:
        t4m = load_artifact_json("task4/meeting_classifier_eval.json")
        minutes = load_artifact_json("task4/client_a_minutes.json")
        if not t4m or not minutes:
            st.warning("Fine-tuned meeting classifier artifacts not ready yet. Run `python scripts/train_task4_meeting.py`.")
        else:
            st.subheader("Initial vs Fine-Tuned Contextual Role Classifier (12 Roles, public_eval)")
            c1, c2, c3 = st.columns(3)
            c1.metric("Initial Macro-F1", f"{t4m['initial_public_eval']['macro_f1']:.4f}", f"Acc {t4m['initial_public_eval']['accuracy']:.4f}")
            c2.metric("Fine-Tuned Macro-F1", f"{t4m['finetuned_public_eval']['macro_f1']:.4f}", f"+{t4m['macro_f1_gain']:.4f}")
            c3.metric("Best Dev Epoch", t4m["best_epoch"], f"Dev F1 {t4m['best_dev_macro_f1']:.4f}")
            st.dataframe(pd.DataFrame(t4m["finetuned_public_eval"]["per_class"]), use_container_width=True)

            st.subheader("Structured Client A Meeting Minutes (Generated from Predicted Roles)")
            st.caption(minutes["safety_note"])
            sec = minutes["sections"]
            for sec_name, title in [
                ("decisions", "Decisions"),
                ("action_items", "Action Items (preserving 'not stated')"),
                ("required_documents", "Required Documents / Status"),
                ("open_questions_and_suggestions", "Open Questions & Tentative Suggestions"),
                ("risks", "Risks"),
                ("dates_and_deadlines", "Dates & Deadlines"),
                ("relevant_facts", "Relevant Facts"),
            ]:
                items = sec.get(sec_name, [])
                if not items:
                    continue
                with st.expander(f"{title} ({len(items)})", expanded=(sec_name in ("decisions", "action_items"))):
                    for it in items:
                        extra = ""
                        if "assignee" in it:
                            extra = f" | **Assignee:** `{it['assignee']}` | **Deadline:** `{it['deadline']}`"
                        st.markdown(f"- `[{it['turn_id']}]` **{it['speaker']}** (`{it['predicted_role']}`){extra}: {it['text']}")


# ---------------------------------------------------------------------------
# Page: Task 5
# ---------------------------------------------------------------------------

elif page == "Task 5 · Dependability & Checks":
    st.title("Task 5 · Dependability, Benchmarks & Isolation")
    t5 = load_artifact_json("task5/task5_results.json")
    if not t5:
        st.error("Run `python scripts/run_task5_benchmarks.py` first.")
        st.stop()

    st.subheader("Before vs After Latency & RAM (10 Public Queries, Full 1M Words)")
    b = t5["before_naive_rescan"]
    a = t5["after_indexed_hybrid"]
    st.dataframe(pd.DataFrame([
        {"Stage": "BEFORE (Naive Linear Rescan)", "Mean 10q (ms)": b["mean_ms_10q"], "Median 10q (ms)": b["median_ms_10q"], "RAM (MiB)": b["rss_ram_mib"], "Quality (Doc R@5)": "N/A (no index)"},
        {"Stage": "AFTER (Indexed BM25 + LSA Hybrid)", "Mean 10q (ms)": a["mean_ms_10q"], "Median 10q (ms)": a["median_ms_10q"], "RAM (MiB)": a["rss_ram_mib"], "Quality (Doc R@5)": a["hybrid_doc_recall@5"]},
    ]), use_container_width=True)
    st.success(f"Speedup: **{t5['comparison']['speedup_x']}x** ({t5['comparison']['latency_reduction_pct']}% reduction) on {t5['hardware']['processor']} ({t5['hardware']['cpu_count']} logical CPUs, {t5['hardware']['total_ram_gib']} GiB RAM).")

    st.subheader("Client Isolation & Revision Verification")
    st.json(t5["isolation_and_revision"])

    st.subheader("Interactive Failure Simulation")
    fail_mode = st.selectbox("Select failure to simulate", ["unreadable_pdf", "unavailable_model"])
    if st.button("Trigger Simulated Failure"):
        diag = simulate_failure(fail_mode)
        st.error(diag["user_message"])
        st.json(diag)

    st.subheader("Growth & Scaling Analysis")
    st.info(t5["growth_analysis"])
