"""Run Task 2 pipeline: build full-corpus Sparse/Dense/Hybrid indexes, eval Q01-Q10, GraphRAG."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vaidh.task2_search import LegalSearchEngine, evaluate_task2

if __name__ == "__main__":
    engine = LegalSearchEngine()
    engine.build_indexes(force=True)
    engine.load_or_build_graph(force=True)
    report = evaluate_task2(engine)
    print("=== TASK 2 COMPLETE ===")
    st = report["index_stats"]
    print(f"Indexed: {st['sparse_records_indexed']} records / {st['sparse_words_indexed']:,} words / {st['sparse_passages_indexed']:,} passages")
    print(f"Dense encoder: {st['dense_encoder']} (explained var={st['dense_explained_variance']:.4f})")
    print("\nQ01-Q10 Retrieval Scores:")
    for m in ("sparse", "dense", "hybrid"):
        mm = report["methods"][m]
        print(
            f"  {m:6s}: Doc Recall@5={mm['avg_doc_recall@5']:.4f} | Doc MRR@5={mm['avg_doc_mrr@5']:.4f} | "
            f"Pas Recall@5={mm['avg_passage_recall@5']:.4f} | Pas MRR@5={mm['avg_passage_mrr@5']:.4f}"
        )
    gc = report["graph_comparison"]
    print(f"\nGraphRAG ({gc['graph_record_count']} records, {gc['graph_node_count']} nodes, {gc['graph_edge_count']} edges) on {gc['chosen_queries']}:")
    print(f"  OFF: Doc R@5={gc['avg_doc_recall@5_off']:.4f} MRR@5={gc['avg_doc_mrr@5_off']:.4f} | Pas R@5={gc['avg_passage_recall@5_off']:.4f} MRR@5={gc['avg_passage_mrr@5_off']:.4f}")
    print(f"  ON : Doc R@5={gc['avg_doc_recall@5_on']:.4f} MRR@5={gc['avg_doc_mrr@5_on']:.4f} | Pas R@5={gc['avg_passage_recall@5_on']:.4f} MRR@5={gc['avg_passage_mrr@5_on']:.4f}")
