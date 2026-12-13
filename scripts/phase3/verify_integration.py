#!/usr/bin/env python3
"""
Phase 3 (Team 3 / Role C — Coordinator / Integration) — Verification & Packaging Script

Verifies all integration gates:
  1. Official 10k-row sample exists and matches locked SHA-256 checksum
  2. Every PySpark script in the repository calls spark.stop()
  3. All 4 Phase 3 engine outputs exist and pass cross-engine numerical verification
  4. All Phase 3 terminal logs and comparison charts exist and are non-empty
  5. requirements.txt and README.md are present and up to date
  6. Optionally creates a clean submission zip (--zip) excluding .venv / raw data
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
EXPECTED_10K_SHA256 = "004adb99ec044341271ef97336c923c83508624083d8fba50cc7214a19e40182"

EXCLUDE_DIRS = {".git", ".venv", ".tools", "__pycache__", "benchmarks", "hadoop_mr_raw", "hadoop_mr_no_combiner_raw"}
EXCLUDE_PREFIXES = ("data/raw/", "data/processed/")
# Helper modules that only build sessions; callers own the spark.stop() lifecycle
SPARK_STOP_EXEMPT = {"scripts/phase4/spark_utils.py"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text_normalized(path: Path) -> str:
    """SHA-256 of a text file with CRLF normalized to LF (robust to git autocrlf on Windows)."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def check_spark_stop() -> list[tuple[str, bool]]:
    results = []
    for py_file in sorted((PROJECT_ROOT / "scripts").rglob("*.py")):
        text = py_file.read_text(encoding="utf-8")
        rel_posix = py_file.relative_to(PROJECT_ROOT).as_posix()
        if "SparkSession" in text and rel_posix not in SPARK_STOP_EXEMPT:
            has_stop = "spark.stop()" in text
            results.append((str(py_file.relative_to(PROJECT_ROOT)), has_stop))
    return results


def build_submission_zip(zip_path: Path) -> int:
    count = 0
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(PROJECT_ROOT.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(PROJECT_ROOT)
            rel_str = rel.as_posix()
            if any(part in EXCLUDE_DIRS for part in rel.parts):
                continue
            if any(rel_str.startswith(pref) for pref in EXCLUDE_PREFIXES):
                continue
            if p.resolve() == zip_path.resolve():
                continue
            zf.write(p, arcname=f"BigData/{rel_str}")
            count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description="Team 3C Integration Verification & Zip Packager")
    parser.add_argument("--zip", action="store_true", help="Create submission zip in project parent/outputs")
    args = parser.parse_args()

    failures = []
    print("=" * 76)
    print("PHASE 3 (TEAM 3 / ROLE C) — INTEGRATION & SUBMISSION VERIFICATION")
    print("=" * 76)

    # 1. Locked 10k sample checksum
    sample_path = PROJECT_ROOT / "data" / "sample" / "yellow_tripdata_2025-01_sample_10k.csv"
    if sample_path.exists():
        actual_sha = sha256_text_normalized(sample_path)
        ok = actual_sha == EXPECTED_10K_SHA256
        print(f"[{'PASS' if ok else 'FAIL'}] 10k sample checksum: {actual_sha[:16]}...")
        if not ok:
            failures.append("10k sample SHA-256 mismatch")
    else:
        print("[FAIL] 10k sample missing")
        failures.append("10k sample missing")

    # 2. spark.stop() check across all PySpark scripts
    spark_checks = check_spark_stop()
    for rel, has_stop in spark_checks:
        print(f"[{'PASS' if has_stop else 'FAIL'}] spark.stop() verified in {rel}")
        if not has_stop:
            failures.append(f"Missing spark.stop() in {rel}")

    # 3. Cross-engine correctness verification report
    verif_path = PROJECT_ROOT / "outputs" / "phase3" / "correctness_verification.json"
    if verif_path.exists():
        verif = json.loads(verif_path.read_text(encoding="utf-8"))
        all_ok = all(item["passed"] for slice_list in verif.values() for item in slice_list)
        print(f"[{'PASS' if all_ok else 'FAIL'}] Cross-engine numerical verification across {len(verif)} input sizes")
        if not all_ok:
            failures.append("Cross-engine verification failed")
    else:
        print("[FAIL] outputs/phase3/correctness_verification.json missing")
        failures.append("Missing correctness_verification.json")

    # 4. Required Phase 3 outputs, logs, charts
    required_files = [
        "scripts/phase3/mapper.py",
        "scripts/phase3/combiner.py",
        "scripts/phase3/reducer.py",
        "scripts/phase3/run_hadoop_streaming.sh",
        "scripts/phase3/task_pandas.py",
        "scripts/phase3/task_pyspark_rdd.py",
        "scripts/phase3/task_pyspark_df.py",
        "scripts/phase3/run_benchmarks.py",
        "outputs/phase3/benchmark_results.csv",
        "outputs/phase3/benchmark_results.json",
        "outputs/phase3/hadoop_streaming_result.csv",
        "outputs/phase3/pickup_zone_revenue_enriched.csv",
        "logs/phase3/01_hadoop_streaming.log",
        "logs/phase3/02_unified_benchmarks.log",
        "screenshots/phase3/01_execution_time_scaling.png",
        "screenshots/phase3/02_throughput_and_speedup.png",
        "screenshots/phase3/03_pandas_memory_and_limits.png",
        "screenshots/phase3/04_top15_pickup_zones_revenue.png",
        "screenshots/phase3/05_combiner_ablation_and_correctness.png",
        "requirements.txt",
        "README.md",
        # Phase 4 (MLlib)
        "scripts/phase4/spark_utils.py",
        "scripts/phase4/prepare_mllib_dataset.py",
        "scripts/phase4/train_fare_regression.py",
        "scripts/phase4/train_tip_classifier.py",
        "scripts/phase4/generate_charts.py",
        "scripts/phase4/build_notebook.py",
        "notebooks/phase4_mllib.ipynb",
        "outputs/phase4/regression_model_comparison.csv",
        "outputs/phase4/classification_model_comparison.csv",
        "outputs/phase4/mllib_scaling_curve.csv",
        "logs/phase4/01_prepare_mllib_dataset.log",
        "logs/phase4/02_fare_regression.log",
        "logs/phase4/03_tip_classification.log",
        "screenshots/phase4/01_regression_model_comparison.png",
        "screenshots/phase4/06_tip_classification_results.png",
        "docs/phase4_report_section.md",
        # Phase 3 on HDFS (full data)
        "scripts/phase3/run_hadoop_streaming_hdfs.py",
        "logs/phase3/03_hadoop_streaming_hdfs.log",
        "logs/phase3/04_pyspark_df_on_hdfs.log",
        "outputs/phase3/hdfs_run/hadoop_streaming_hdfs_full_3.48M.csv",
        # Phase 2 (cleaning + EDA)
        "scripts/04_pyspark_cleaning_eda.py",
        "logs/phase2/04_pyspark_cleaning_eda.log",
        "outputs/phase2/cleaning_summary.json",
        "screenshots/phase2/01_cleaning_waterfall_and_before_after.png",
        "screenshots/phase2/12_correlation_matrix.png",
        "docs/phase2_report_section.md",
        # Notebooks + final report
        "notebooks/phase1_dataset_and_hdfs.ipynb",
        "notebooks/phase2_cleaning_eda.ipynb",
        "notebooks/phase3_mapreduce_vs_spark.ipynb",
        "docs/final_report.md",
        "docs/BDA_Final_Report.pdf",
    ]
    for rel in required_files:
        p = PROJECT_ROOT / rel
        ok = p.exists() and p.stat().st_size > 0
        print(f"[{'PASS' if ok else 'FAIL'}] Artifact present: {rel}")
        if not ok:
            failures.append(f"Missing or empty artifact: {rel}")

    # Every notebook must be executed: each code cell has output and none raised an error
    import json as _json
    for nb_path in sorted((PROJECT_ROOT / "notebooks").glob("*.ipynb")):
        cells = [c for c in _json.loads(nb_path.read_text(encoding="utf-8"))["cells"] if c["cell_type"] == "code"]
        no_out = sum(1 for c in cells if not c.get("outputs"))
        errors = sum(1 for c in cells for o in c.get("outputs", []) if o.get("output_type") == "error")
        ok = no_out == 0 and errors == 0
        print(f"[{'PASS' if ok else 'FAIL'}] Notebook executed: {nb_path.name} "
              f"({len(cells)} code cells, {no_out} without output, {errors} errors)")
        if not ok:
            failures.append(f"Notebook not cleanly executed: {nb_path.name}")

    if args.zip and not failures:
        zip_path = PROJECT_ROOT.parent / "BDA_Final_Project_Submission.zip"
        n_files = build_submission_zip(zip_path)
        size_mb = zip_path.stat().st_size / (1024 * 1024)
        print(f"\n[PASS] Created submission archive: {zip_path} ({n_files} files, {size_mb:.2f} MB)")

    print("=" * 76)
    if failures:
        print(f"VERIFICATION FAILED ({len(failures)} issue(s)):")
        for f in failures:
            print(f"  - {f}")
        sys.exit(1)
    print("ALL INTEGRATION CHECKS PASSED (PHASES 1-4, NOTEBOOKS, REPORT).")


if __name__ == "__main__":
    main()
