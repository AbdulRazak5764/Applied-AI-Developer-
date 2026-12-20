"""Task 3: Passage relevance reranker (Pointwise vs Pairwise ablation) with validation MRR@5 selection."""

from __future__ import annotations

import pickle
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from vaidh.config import ARTIFACTS_DIR, QUERIES_PATH, REF_PASSAGES_PATH
from vaidh.task2_search import LegalSearchEngine, score_retrieval_at_k
from vaidh.utils import read_json, read_jsonl, safe_div, tokenize_legal, write_json

TASK3_DIR = ARTIFACTS_DIR / "task3"
TASK3_DIR.mkdir(parents=True, exist_ok=True)
DATASET_PATH = TASK3_DIR / "checked_relevance_pairs.jsonl"
MODELS_PATH = TASK3_DIR / "frozen_rerankers.pkl"

FEATURE_NAMES = [
    "dense_cosine",
    "unigram_recall",
    "unigram_precision",
    "unigram_jaccard",
    "bigram_overlap",
    "idf_weighted_overlap",
    "exact_3gram_hit",
    "legal_section_match",
    "negation_alignment",
    "length_ratio_norm",
]


def _extract_sections(text: str) -> set[str]:
    return set(re.findall(r"(?:section|sec\.|s\.|article|order)\s*(\d+[a-z]?)", text.lower()))


def compute_pair_features(
    query: str,
    passage_text: str,
    engine: LegalSearchEngine,
    dense_sim_override: float | None = None,
) -> np.ndarray:
    """Compute 10 domain-grounded numerical features for a (query, passage) pair."""
    q_toks = tokenize_legal(query)
    p_toks = tokenize_legal(passage_text)
    stop = {"the", "a", "an", "of", "in", "to", "for", "is", "are", "on", "and", "or", "it", "be", "by", "with", "that", "as", "at", "from"}
    q_content = [t for t in q_toks if t not in stop] or q_toks
    p_content = [t for t in p_toks if t not in stop] or p_toks

    q_set = set(q_content)
    p_set = set(p_content)
    inter = q_set & p_set

    uni_rec = safe_div(len(inter), len(q_set))
    uni_prec = safe_div(len(inter), len(p_set))
    uni_jacc = safe_div(len(inter), len(q_set | p_set))

    q_bi = set(zip(q_toks, q_toks[1:]))
    p_bi = set(zip(p_toks, p_toks[1:]))
    bi_ov = safe_div(len(q_bi & p_bi), max(len(q_bi), 1))

    # Exact 3-gram match
    q_tri = set(zip(q_toks, q_toks[1:], q_toks[2:]))
    p_tri = set(zip(p_toks, p_toks[1:], p_toks[2:]))
    tri_hit = 1.0 if (q_tri & p_tri) else 0.0

    # BM25 IDF-weighted overlap
    idf_map = engine.bm25.idf if engine.bm25 else {}
    q_idf_sum = sum(idf_map.get(t, 1.0) for t in q_set)
    hit_idf_sum = sum(idf_map.get(t, 1.0) for t in inter)
    idf_ov = safe_div(hit_idf_sum, max(q_idf_sum, 1e-6))

    # Dense LSA cosine similarity
    if dense_sim_override is not None:
        dense_cos = float(dense_sim_override)
    else:
        assert engine.tfidf is not None and engine.svd is not None
        from sklearn.preprocessing import normalize as l2_normalize
        qv = l2_normalize(engine.svd.transform(engine.tfidf.transform([query])).astype(np.float32))[0]
        pv = l2_normalize(engine.svd.transform(engine.tfidf.transform([passage_text])).astype(np.float32))[0]
        dense_cos = float(np.dot(qv, pv))

    # Legal section number match (e.g., Section 74, Section 56)
    q_sec = _extract_sections(query)
    p_sec = _extract_sections(passage_text)
    if q_sec:
        sec_match = 1.0 if (q_sec & p_sec) else -0.5
    else:
        sec_match = 0.0

    # Negation cue alignment
    neg_q = bool(re.search(r"\b(not|no|never|without|cannot|barred|refus)\b", query.lower()))
    neg_p = bool(re.search(r"\b(not|no|never|without|cannot|barred|refus)\b", passage_text.lower()))
    neg_align = 1.0 if (neg_q == neg_p) else 0.0

    # Normalized passage length
    len_norm = min(len(p_toks) / 200.0, 1.5)

    return np.array(
        [
            dense_cos,
            uni_rec,
            uni_prec,
            uni_jacc,
            bi_ov,
            idf_ov,
            tri_hit,
            sec_match,
            neg_align,
            len_norm,
        ],
        dtype=np.float32,
    )


def _question_mrr_at_5(scores: np.ndarray, labels: np.ndarray) -> float:
    order = np.argsort(-scores)[:5]
    for rank, idx in enumerate(order, start=1):
        if int(labels[idx]) == 1:
            return 1.0 / rank
    return 0.0


def fit_pointwise_reranker(X: np.ndarray, y: np.ndarray, c_val: float = 1.0) -> tuple[StandardScaler, LogisticRegression]:
    """Pointwise binary cross-entropy logistic reranker."""
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    clf = LogisticRegression(C=c_val, max_iter=1000, random_state=42)
    clf.fit(Xs, y)
    return scaler, clf


def fit_pairwise_reranker(
    X: np.ndarray,
    y: np.ndarray,
    qids: list[str],
    c_val: float = 1.0,
) -> tuple[StandardScaler, LogisticRegression]:
    """Pairwise RankNet-style logistic reranker trained on (x_pos - x_neg) differences per question."""
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    by_q: dict[str, list[int]] = defaultdict(list)
    for i, q in enumerate(qids):
        by_q[q].append(i)

    X_diff: list[np.ndarray] = []
    y_diff: list[int] = []
    for q, idxs in by_q.items():
        pos = [i for i in idxs if int(y[i]) == 1]
        neg = [i for i in idxs if int(y[i]) == 0]
        for ip in pos:
            for jn in neg:
                X_diff.append(Xs[ip] - Xs[jn])
                y_diff.append(1)
                # Symmetric negative pair to preserve balanced classes and zero-intercept behavior
                X_diff.append(Xs[jn] - Xs[ip])
                y_diff.append(0)

    clf = LogisticRegression(C=c_val, fit_intercept=False, max_iter=1000, random_state=42)
    clf.fit(np.array(X_diff, dtype=np.float32), np.array(y_diff, dtype=np.int32))
    return scaler, clf


def score_reranker(scaler: StandardScaler, clf: LogisticRegression, X: np.ndarray) -> np.ndarray:
    """Return continuous numeric ranking score for each row of X."""
    Xs = scaler.transform(X)
    return clf.decision_function(Xs).astype(np.float32)


def load_frozen_rerankers() -> dict[str, Any]:
    with open(MODELS_PATH, "rb") as f:
        return pickle.load(f)


def rerank_candidates(
    query: str,
    candidates: list[dict[str, Any]],
    engine: LegalSearchEngine,
    model_key: str | None = None,
) -> list[dict[str, Any]]:
    """Rerank a Hybrid candidate pool (up to 20 passages) using the frozen reranker."""
    if not candidates:
        return []
    bundle = load_frozen_rerankers()
    key = model_key or bundle["selected_config"]
    model_info = bundle["models"][key]
    scaler = model_info["scaler"]
    clf = model_info["clf"]

    X = np.vstack([
        compute_pair_features(
            query,
            c["text"],
            engine,
            dense_sim_override=c.get("dense_score"),
        )
        for c in candidates
    ])
    scores = score_reranker(scaler, clf, X)

    reranked = []
    for c, sc in zip(candidates, scores):
        item = dict(c)
        item["rerank_score"] = round(float(sc), 4)
        item["reranker_model"] = key
        reranked.append(item)
    reranked.sort(key=lambda x: -x["rerank_score"])
    for r_idx, item in enumerate(reranked, start=1):
        item["rank"] = r_idx
    return reranked


def train_and_evaluate_rerankers(engine: LegalSearchEngine | None = None) -> dict[str, Any]:
    """Full Task 3 workflow: val MRR@5 tuning, ablation, retrain & freeze, eval on Q01-Q10 pools."""
    if engine is None:
        engine = LegalSearchEngine()
    engine.build_indexes()

    rows = read_jsonl(DATASET_PATH)
    X_all = np.vstack([compute_pair_features(r["question"], r["passage"], engine) for r in rows])
    y_all = np.array([int(r["label"]) for r in rows], dtype=np.int32)
    qids_all = [r["question_id"] for r in rows]
    roles_all = [r["split_role"] for r in rows]

    tr_idx = [i for i, role in enumerate(roles_all) if role == "train"]
    va_idx = [i for i, role in enumerate(roles_all) if role == "val"]

    X_tr, y_tr, q_tr = X_all[tr_idx], y_all[tr_idx], [qids_all[i] for i in tr_idx]
    X_va, y_va, q_va = X_all[va_idx], y_all[va_idx], [qids_all[i] for i in va_idx]

    val_q_groups: dict[str, list[int]] = defaultdict(list)
    for local_i, q in enumerate(q_va):
        val_q_groups[q].append(local_i)

    # Hyperparameter selection on validation MRR@5 ONLY (never on public eval!)
    c_grid = [0.05, 0.25, 1.0, 4.0]
    tuning_logs: list[dict[str, Any]] = []
    best_by_cfg: dict[str, dict[str, Any]] = {}

    for cfg_name in ("pointwise_bce", "pairwise_ranknet"):
        best_mrr = -1.0
        best_c = 1.0
        best_acc = 0.0
        for c_val in c_grid:
            if cfg_name == "pointwise_bce":
                sc, clf = fit_pointwise_reranker(X_tr, y_tr, c_val=c_val)
            else:
                sc, clf = fit_pairwise_reranker(X_tr, y_tr, q_tr, c_val=c_val)
            va_scores = score_reranker(sc, clf, X_va)
            mrrs = [
                _question_mrr_at_5(va_scores[idxs], y_va[idxs])
                for idxs in val_q_groups.values()
            ]
            mean_mrr = float(np.mean(mrrs))
            va_acc = float(np.mean((va_scores > 0.0).astype(int) == y_va))
            tuning_logs.append({
                "config": cfg_name,
                "C": c_val,
                "val_mrr@5": round(mean_mrr, 4),
                "val_acc": round(va_acc, 4),
                "val_questions": len(val_q_groups),
            })
            if mean_mrr > best_mrr or (abs(mean_mrr - best_mrr) < 1e-9 and va_acc > best_acc):
                best_mrr = mean_mrr
                best_c = c_val
                best_acc = va_acc
        best_by_cfg[cfg_name] = {
            "best_C": best_c,
            "val_mrr@5": round(best_mrr, 4),
            "val_acc": round(best_acc, 4),
        }

    # Select preferred configuration strictly by validation MRR@5
    selected_config = max(
        best_by_cfg.keys(),
        key=lambda k: (best_by_cfg[k]["val_mrr@5"], best_by_cfg[k]["val_acc"]),
    )

    # Retrain BOTH configurations on ALL checked pairs (train + val) with chosen settings and freeze
    pw_scaler, pw_clf = fit_pointwise_reranker(X_all, y_all, c_val=best_by_cfg["pointwise_bce"]["best_C"])
    rk_scaler, rk_clf = fit_pairwise_reranker(X_all, y_all, qids_all, c_val=best_by_cfg["pairwise_ranknet"]["best_C"])

    bundle = {
        "feature_names": FEATURE_NAMES,
        "selected_config": selected_config,
        "selection_metric": "validation_MRR@5",
        "best_by_config": best_by_cfg,
        "models": {
            "pointwise_bce": {
                "scaler": pw_scaler,
                "clf": pw_clf,
                "C": best_by_cfg["pointwise_bce"]["best_C"],
                "weights": dict(zip(FEATURE_NAMES, [round(float(w), 4) for w in pw_clf.coef_[0]])),
                "objective": "Pointwise Binary Cross-Entropy (Logistic Regression)",
            },
            "pairwise_ranknet": {
                "scaler": rk_scaler,
                "clf": rk_clf,
                "C": best_by_cfg["pairwise_ranknet"]["best_C"],
                "weights": dict(zip(FEATURE_NAMES, [round(float(w), 4) for w in rk_clf.coef_[0]])),
                "objective": "Pairwise Difference Logistic (RankNet-style, Burges et al. 2005)",
            },
        },
    }
    with open(MODELS_PATH, "wb") as f:
        pickle.dump(bundle, f, protocol=pickle.HIGHEST_PROTOCOL)

    # Public evaluation on Task 2's 10 queries using ONE fixed 20-candidate Hybrid pool per query
    queries = read_jsonl(QUERIES_PATH)
    refs_by_qid = {r["query_id"]: r["relevant_passages"] for r in read_jsonl(REF_PASSAGES_PATH)}
    task2_eval_path = ARTIFACTS_DIR / "task2" / "task2_eval.json"
    q10_text = read_json(task2_eval_path)["q10_derived"]["derived_question"]

    eval_methods = ["hybrid_baseline", "pointwise_bce", "pairwise_ranknet"]
    per_method_rows: dict[str, list[dict[str, Any]]] = {m: [] for m in eval_methods}
    sample_pools: dict[str, list[dict[str, Any]]] = {}

    for q in queries:
        qid = q["query_id"]
        q_text = q10_text if qid == "Q10" else q["question"]
        hyb_out = engine.search(
            query=q_text,
            method="hybrid",
            top_k=20,
            court=q.get("court"),
            decision_date_to=q.get("decision_date_to"),
            document_type=q.get("document_type"),
            use_graph=False,
        )
        pool = hyb_out["results"]
        refs = refs_by_qid[qid]

        # Baseline Hybrid top-5 from the SAME pool
        sc_hyb = score_retrieval_at_k(pool, refs, k=5)
        per_method_rows["hybrid_baseline"].append({
            "query_id": qid,
            "pool_size": len(pool),
            "top5_docs": sc_hyb["top5_docs"],
            **sc_hyb,
        })

        # Pointwise reranker
        pw_ranked = rerank_candidates(q_text, pool, engine, model_key="pointwise_bce")
        sc_pw = score_retrieval_at_k(pw_ranked, refs, k=5)
        per_method_rows["pointwise_bce"].append({
            "query_id": qid,
            "pool_size": len(pool),
            "top5_docs": sc_pw["top5_docs"],
            "top1_rerank_score": pw_ranked[0]["rerank_score"] if pw_ranked else None,
            **sc_pw,
        })

        # Pairwise reranker
        rk_ranked = rerank_candidates(q_text, pool, engine, model_key="pairwise_ranknet")
        sc_rk = score_retrieval_at_k(rk_ranked, refs, k=5)
        per_method_rows["pairwise_ranknet"].append({
            "query_id": qid,
            "pool_size": len(pool),
            "top5_docs": sc_rk["top5_docs"],
            "top1_rerank_score": rk_ranked[0]["rerank_score"] if rk_ranked else None,
            **sc_rk,
        })

        if qid in ("Q01", "Q04", "Q09", "Q10"):
            sample_pools[qid] = [
                {
                    "rank_hybrid": i + 1,
                    "passage_id": p["passage_id"],
                    "document_id": p["document_id"],
                    "hybrid_score": p["score"],
                }
                for i, p in enumerate(pool[:5])
            ]

    public_summary: dict[str, Any] = {}
    for m in eval_methods:
        rr = per_method_rows[m]
        public_summary[m] = {
            "avg_doc_recall@5": round(float(np.mean([r["doc_recall@5"] for r in rr])), 4),
            "avg_doc_mrr@5": round(float(np.mean([r["doc_mrr@5"] for r in rr])), 4),
            "avg_passage_recall@5": round(float(np.mean([r["passage_recall@5"] for r in rr])), 4),
            "avg_passage_mrr@5": round(float(np.mean([r["passage_mrr@5"] for r in rr])), 4),
            "per_query": rr,
        }

    report = {
        "dataset_summary": {
            "total_pairs": len(rows),
            "train_pairs": len(tr_idx),
            "val_pairs": len(va_idx),
            "distinct_questions": len(set(qids_all)),
            "train_questions": len(set(q_tr)),
            "val_questions": len(set(q_va)),
            "distinct_case_families": len({r["case_family_id"] for r in rows}),
            "train_case_families": sorted({rows[i]["case_family_id"] for i in tr_idx}),
            "val_case_families": sorted({rows[i]["case_family_id"] for i in va_idx}),
            "positive_pairs": int(y_all.sum()),
            "negative_pairs": int((1 - y_all).sum()),
            "hard_negative_pairs": sum(1 for r in rows if r.get("neg_type") == "hard_negative"),
        },
        "ablation": {
            "single_change": "Training objective: Pointwise Binary Cross-Entropy (LogReg) vs Pairwise RankNet-style logistic difference (x_pos - x_neg)",
            "held_fixed": "10 features, StandardScaler, L2 regularization family, 72 checked pairs, whole-family train/val split, validation MRR@5 selection",
            "reference_method": "Burges et al. (2005), Learning to Rank using Gradient Descent (ICML 2005)",
        },
        "feature_names": FEATURE_NAMES,
        "tuning_logs": tuning_logs,
        "best_by_config": best_by_cfg,
        "selected_config": selected_config,
        "model_weights": {
            k: v["weights"] for k, v in bundle["models"].items()
        },
        "public_evaluation": public_summary,
        "sample_hybrid_top5": sample_pools,
    }
    write_json(TASK3_DIR / "task3_results.json", report)
    return report
