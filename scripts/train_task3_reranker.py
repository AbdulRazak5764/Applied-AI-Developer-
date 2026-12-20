"""Train and evaluate Task 3 passage reranker ablation (Pointwise vs Pairwise)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vaidh.task3_rerank import train_and_evaluate_rerankers

if __name__ == "__main__":
    report = train_and_evaluate_rerankers()
    print("=== TASK 3 COMPLETE ===")
    ds = report["dataset_summary"]
    print(f"Dataset: {ds['total_pairs']} pairs ({ds['train_pairs']} train / {ds['val_pairs']} val), {ds['distinct_questions']} questions, {ds['distinct_case_families']} families")
    print(f"Selected on validation MRR@5: {report['selected_config']}")
    for k, v in report["best_by_config"].items():
        print(f"  Val {k:18s}: C={v['best_C']}, MRR@5={v['val_mrr@5']:.4f}, Acc={v['val_acc']:.4f}")
    print("\nPublic Evaluation (Q01-Q10, fixed 20-candidate Hybrid pool):")
    for m, v in report["public_evaluation"].items():
        print(
            f"  {m:18s}: Doc R@5={v['avg_doc_recall@5']:.4f} MRR@5={v['avg_doc_mrr@5']:.4f} | "
            f"Pas R@5={v['avg_passage_recall@5']:.4f} MRR@5={v['avg_passage_mrr@5']:.4f}"
        )
