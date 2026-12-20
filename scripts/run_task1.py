"""Run Task 1 pipeline: PDF/OCR extraction, CER, NER eval, duplicate check, corpus chunking."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vaidh.task1_ingest import run_task1_pipeline

if __name__ == "__main__":
    summary = run_task1_pipeline()
    print("=== TASK 1 COMPLETE ===")
    print(f"Public pages processed: {len(summary['public_pages'])}")
    print(f"Client pages processed: {len(summary['client_pages'])}")
    print("OCR Evaluation:")
    for row in summary["ocr_evaluation"]:
        print(
            f"  {row['document_id']} ({row['language']}): method={row['method_used']}, "
            f"exact_CER={row['exact_cer']:.4f}, norm_CER={row['normalized_cer']:.4f}, "
            f"neg_ok={row['negation_preserved']}, amt_ok={row['amounts_preserved']}"
        )
    ne = summary["ner_evaluation"]
    print(f"NER Evaluation (n={ne['sample_docs']} docs, {ne['gold_total']} gold ents): P={ne['precision']:.4f}, R={ne['recall']:.4f}, F1={ne['f1']:.4f}")
    print(f"Duplicate check: {summary['registry']['duplicate_check']['decision']}")
    cs = summary["corpus_chunk_stats"]
    print(f"Corpus chunked: {cs['corpus_records']} records, {cs['corpus_words']:,} words -> {cs['passage_count']:,} passages")
