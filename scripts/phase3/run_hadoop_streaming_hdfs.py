#!/usr/bin/env python3
"""
Phase 3 — Hadoop Streaming MapReduce executed on HDFS (cross-platform driver).

Runs mapper.py / combiner.py / reducer.py with hadoop-streaming against files stored in
HDFS (hdfs://localhost:9000/bigdata_project/...), writes the job output to HDFS, then:
  * captures HDFS evidence (ls -R, du, fsck of the input),
  * runs the full 3.48M-row job WITH and WITHOUT the combiner (+ the 10k sample),
  * parses Hadoop job counters and wall-clock time,
  * exports the reducer output to CSV and checks it against the Pandas reference.

  python scripts/phase3/run_hadoop_streaming_hdfs.py --upload
  python scripts/phase3/run_hadoop_streaming_hdfs.py --wrapper C:\\path\\hd.cmd   # Windows env wrapper

`--wrapper` is an optional script that sets JAVA_HOME/HADOOP_HOME/HADOOP_CONF_DIR and then
runs its arguments (needed on Windows, where hadoop.cmd must be called through cmd /c).
The job uses the LocalJobRunner (mapreduce.framework.name=local) for execution, but all
input and output live in HDFS.

Log: logs/phase3/03_hadoop_streaming_hdfs.log   Results: outputs/phase3/hdfs_run/
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
P3 = ROOT / "scripts" / "phase3"
OUT = ROOT / "outputs" / "phase3" / "hdfs_run"
LOG = ROOT / "logs" / "phase3" / "03_hadoop_streaming_hdfs.log"
HDFS_BASE = "/bigdata_project"
HDFS_CSV = f"{HDFS_BASE}/raw/csv/yellow_tripdata_2025-01.csv"
HDFS_SAMPLE = f"{HDFS_BASE}/sample/yellow_tripdata_2025-01_sample_10k.csv"
COLUMNS = ["PULocationID", "trip_count", "total_revenue", "total_fare", "total_tip", "total_distance",
           "avg_total", "avg_fare", "avg_tip", "avg_distance"]
COUNTERS = ["Map input records", "Map output records", "Map output bytes", "Map output materialized bytes",
            "Combine input records", "Combine output records", "Reduce input records",
            "Reduce shuffle bytes", "Reduce output records", "Bytes Read", "Bytes Written",
            "HDFS: Number of bytes read", "HDFS: Number of bytes written", "HDFS: Number of read operations"]

_log_fh = None


def log(msg: str = "") -> None:
    print(msg, flush=True)
    _log_fh.write(msg + "\n")
    _log_fh.flush()


class Hadoop:
    def __init__(self, wrapper: str | None, home: str | None):
        self.wrapper = wrapper
        self.home = home or os.environ.get("HADOOP_HOME", "")

    def run(self, args: list[str], echo: bool = True, check: bool = True) -> str:
        if self.wrapper:
            cmd = ["cmd", "/c", self.wrapper, *args] if os.name == "nt" else [self.wrapper, *args]
        else:
            cmd = args
        if echo:
            log("$ " + " ".join(args))
        p = subprocess.run(cmd, capture_output=True, text=True)
        out = "\n".join(l for l in (p.stdout + p.stderr).splitlines()
                        if not l.startswith("WARNING") and "NativeCodeLoader" not in l)
        if check and p.returncode != 0:
            log(out[-4000:])
            raise SystemExit(f"command failed ({p.returncode}): {' '.join(args)}")
        return out

    def streaming_jar(self) -> str:
        lib = Path(self.home) / "share" / "hadoop" / "tools" / "lib"
        jars = sorted(lib.glob("hadoop-streaming-*.jar"))
        if not jars:
            raise SystemExit(f"hadoop-streaming jar not found under {lib}; set HADOOP_HOME or --hadoop-home")
        return str(jars[-1])


def run_job(h: Hadoop, inp: str, out_dir: str, combiner: bool, label: str) -> dict:
    py = sys.executable.replace("\\", "/")
    s = lambda f: f"{py} {(P3 / f).as_posix()}"  # noqa: E731
    h.run(["hdfs", "dfs", "-rm", "-r", "-f", out_dir], echo=False, check=False)
    args = ["hadoop", "jar", h.streaming_jar(),
            "-D", "mapreduce.framework.name=local",
            "-D", f"mapreduce.job.name=Phase3_ZoneRevenue_{label}",
            "-D", "mapreduce.job.reduces=1",
            "-mapper", s("mapper.py")]
    if combiner:
        args += ["-combiner", s("combiner.py")]
    args += ["-reducer", s("reducer.py"), "-input", inp, "-output", out_dir]
    log(f"\n=== JOB {label}: input hdfs://localhost:9000{inp} | combiner={'on' if combiner else 'off'} ===")
    t0 = time.perf_counter()
    out = h.run(args)
    elapsed = time.perf_counter() - t0
    for line in out.splitlines():
        if re.search(r"Running job|completed successfully|Counters:|number of splits|Total input files|"
                     r"Map input records|Map output|Combine|Reduce (input|output|shuffle)|HDFS: Number of bytes|"
                     r"Bytes (Read|Written)=", line):
            log("  " + line.strip())
    counters = {}
    for name in COUNTERS:
        m = re.findall(rf"\b{re.escape(name)}=(\d+)", out)
        if m:
            counters[name] = int(m[-1])
    ok = "completed successfully" in out
    log(f"  wall-clock: {elapsed:.2f}s | status: {'SUCCESS' if ok else 'FAILED'}")
    return {"label": label, "input": inp, "output": out_dir, "combiner": combiner,
            "elapsed_seconds": round(elapsed, 3), "success": ok, "counters": counters}


def export(h: Hadoop, out_dir: str, csv_path: Path) -> pd.DataFrame:
    text = h.run(["hdfs", "dfs", "-cat", f"{out_dir}/part-*"], echo=False)
    rows = []
    for line in text.splitlines():
        if "\t" not in line:
            continue
        k, v = line.split("\t", 1)
        vals = v.split(",")
        rows.append([int(k), int(vals[0]), *map(float, vals[1:])])
    df = pd.DataFrame(rows, columns=COLUMNS).sort_values("PULocationID").reset_index(drop=True)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False, float_format="%.4f")
    return df


def compare(df: pd.DataFrame, ref_csv: Path) -> dict:
    ref = pd.read_csv(ref_csv).set_index("PULocationID")
    d = df.set_index("PULocationID").reindex(ref.index)
    res = {"reference": str(ref_csv.relative_to(ROOT)), "zones": int(len(df)), "zones_ref": int(len(ref)),
           "valid_trips": int(df.trip_count.sum()), "total_revenue": round(float(df.total_revenue.sum()), 2),
           "trip_counts_identical": bool((d.trip_count == ref.trip_count).all()),
           "max_abs_revenue_diff": round(float((d.total_revenue - ref.total_revenue).abs().max()), 6)}
    res["passed"] = res["zones"] == res["zones_ref"] and res["trip_counts_identical"] and res["max_abs_revenue_diff"] < 0.01
    return res


def main():
    global _log_fh
    ap = argparse.ArgumentParser()
    ap.add_argument("--wrapper", help="env wrapper script for hadoop/hdfs commands (Windows)")
    ap.add_argument("--hadoop-home")
    ap.add_argument("--upload", action="store_true", help="upload local data/ files into /bigdata_project first")
    a = ap.parse_args()
    LOG.parent.mkdir(parents=True, exist_ok=True)
    _log_fh = LOG.open("w", encoding="utf-8")
    h = Hadoop(a.wrapper, a.hadoop_home)

    log("=" * 78)
    log("PHASE 3 - HADOOP STREAMING MAPREDUCE ON HDFS")
    log(f"started {datetime.now():%Y-%m-%d %H:%M:%S} | python {sys.version.split()[0]} | {sys.platform}")
    log("=" * 78)
    log(h.run(["hadoop", "version"]).splitlines()[0])
    log(h.run(["hdfs", "getconf", "-confKey", "fs.defaultFS"]).strip())

    if a.upload:
        log("\n[1] UPLOAD TO HDFS")
        for d in ["raw/csv", "raw/parquet", "lookup", "sample", "processed", "outputs"]:
            h.run(["hdfs", "dfs", "-mkdir", "-p", f"{HDFS_BASE}/{d}"], echo=False)
        for local, dest in [("data/raw/yellow_tripdata_2025-01.csv", "raw/csv"),
                            ("data/raw/yellow_tripdata_2025-01.parquet", "raw/parquet"),
                            ("data/lookup/taxi_zone_lookup.csv", "lookup"),
                            ("data/sample/yellow_tripdata_2025-01_sample_10k.csv", "sample")]:
            h.run(["hdfs", "dfs", "-put", "-f", str(ROOT / local), f"{HDFS_BASE}/{dest}/"])

    log("\n[2] HDFS STORAGE EVIDENCE")
    log(h.run(["hdfs", "dfs", "-ls", "-R", "-h", HDFS_BASE]))
    log(h.run(["hdfs", "dfs", "-du", "-h", "-v", f"{HDFS_BASE}/raw"]))
    fsck = h.run(["hdfs", "fsck", HDFS_CSV, "-files", "-blocks"])
    log("\n".join(l for l in fsck.splitlines() if re.search(
        r"blk_|Status|Total size|Total blocks|Missing|Corrupt|replicated|data-nodes|bytes, replicated", l)))

    log("\n[3] HADOOP STREAMING JOBS (input and output in HDFS)")
    jobs = [run_job(h, HDFS_SAMPLE, f"{HDFS_BASE}/outputs/phase3_mr_10k", True, "10k"),
            run_job(h, HDFS_CSV, f"{HDFS_BASE}/outputs/phase3_mr_full", True, "full_3.48M"),
            run_job(h, HDFS_CSV, f"{HDFS_BASE}/outputs/phase3_mr_full_no_combiner", False, "full_3.48M_no_combiner")]

    log("\n[4] EXPORT + CORRECTNESS vs PANDAS REFERENCE")
    refs = {"10k": "10k", "full_3.48M": "full_3.48M", "full_3.48M_no_combiner": "full_3.48M"}
    for j in jobs:
        df = export(h, j["output"], OUT / f"hadoop_streaming_hdfs_{j['label']}.csv")
        j["correctness"] = compare(df, ROOT / "outputs" / "phase3" / refs[j["label"]] / "pandas_result.csv")
        c = j["correctness"]
        log(f"  {j['label']:<24} zones={c['zones']} trips={c['valid_trips']:,} revenue=${c['total_revenue']:,.2f} "
            f"| max |diff| vs pandas=${c['max_abs_revenue_diff']:.6f} | {'PASS' if c['passed'] else 'FAIL'}")

    on, off = jobs[1]["counters"], jobs[2]["counters"]
    if on.get("Reduce shuffle bytes") and off.get("Reduce shuffle bytes"):
        red = 100 * (1 - on["Reduce shuffle bytes"] / off["Reduce shuffle bytes"])
        log(f"\n  Combiner effect (full data): reduce shuffle bytes {off['Reduce shuffle bytes']:,} -> "
            f"{on['Reduce shuffle bytes']:,} ({red:.2f}% less); reduce input records "
            f"{off.get('Reduce input records', 0):,} -> {on.get('Reduce input records', 0):,}; "
            f"wall-clock {jobs[2]['elapsed_seconds']:.1f}s -> {jobs[1]['elapsed_seconds']:.1f}s")

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "hdfs_run_summary.json").write_text(json.dumps(jobs, indent=2), encoding="utf-8")
    all_ok = all(j["success"] and j["correctness"]["passed"] for j in jobs)
    log(f"\nRESULT: {'ALL HDFS MAPREDUCE JOBS SUCCEEDED AND MATCH THE REFERENCE' if all_ok else 'FAILURES - see above'}")
    _log_fh.close()
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
