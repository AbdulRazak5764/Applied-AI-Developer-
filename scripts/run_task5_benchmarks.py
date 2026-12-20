"""Run Task 5 benchmarks: latency/RAM before vs after, client isolation, revision, simulated failures."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vaidh.task5_dependability import run_latency_ram_benchmark

if __name__ == "__main__":
    rep = run_latency_ram_benchmark(repeats=3)
    print("=== TASK 5 COMPLETE ===")
    print(f"BEFORE (naive rescan, 10q mean): {rep['before_naive_rescan']['mean_ms_10q']:.2f} ms | RAM={rep['before_naive_rescan']['rss_ram_mib']:.1f} MiB")
    print(f"AFTER  (indexed hybrid, 10q mean): {rep['after_indexed_hybrid']['mean_ms_10q']:.2f} ms | RAM={rep['after_indexed_hybrid']['rss_ram_mib']:.1f} MiB")
    print(f"Speedup: {rep['comparison']['speedup_x']}x ({rep['comparison']['latency_reduction_pct']}% latency reduction)")
    ir = rep["isolation_and_revision"]
    print(f"Scope B isolation passed: {ir['scope_b']['isolation_passed']} | Revision check passed: {ir['revision_check']['revision_passed']}")
