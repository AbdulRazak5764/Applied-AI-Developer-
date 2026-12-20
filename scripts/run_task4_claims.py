"""Run Task 4 Part 1: dynamic Client A comparison and C01-C09 claim-check evaluation."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vaidh.task4_review import compare_client_a_accounts, evaluate_claim_checks
from vaidh.utils import write_json
from vaidh.config import ARTIFACTS_DIR

if __name__ == "__main__":
    cmp_v1 = compare_client_a_accounts("v1")
    cmp_v2 = compare_client_a_accounts("v2")
    write_json(ARTIFACTS_DIR / "task4" / "comparison_v1.json", cmp_v1)
    write_json(ARTIFACTS_DIR / "task4" / "comparison_v2.json", cmp_v2)
    cc = evaluate_claim_checks()
    print("=== TASK 4 PART 1 COMPLETE ===")
    print("Comparison v1:")
    for r in cmp_v1["rows"]:
        print(f"  {r['label']:24s}: pet={r['petition']['value']} | resp_v1={r['response']['value']} | {r['comparison']}")
    print("Comparison v2:")
    for r in cmp_v2["rows"]:
        print(f"  {r['label']:24s}: pet={r['petition']['value']} | resp_v2={r['response']['value']} | {r['comparison']}")
    print(f"\nClaim checks (C01-C09): Acc={cc['accuracy']:.4f} ({cc['correct_count']}/{cc['total_claims']}), FAR={cc['false_acceptance_rate']:.4f} ({cc['false_accepts']}), SupAcc={cc['supported_accepted']}, Counts={cc['decision_counts']}")
    for row in cc["results"]:
        print(f"  {row['claim_id']}: pred={row['predicted_decision']:12s} exp={row['expected_binary']:12s} ok={row['correct']} ({row['rule_triggered']})")
