#!/usr/bin/env python3
"""
Phase 4 (Team 4) — Cross-Platform PySpark Environment, Portable Parquet I/O,
Leakage Guard, and MLlib Metadata Utilities.

Ensures reproducible execution across:
  - Linux / WSL (with local HDFS hdfs://localhost:9000 or local filesystem)
  - macOS (arm64 / x86_64)
  - Windows (auto-discovers JDK 17/21 and handles Parquet write without winutils.exe)
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path
from typing import Iterable

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def _read_jdk_major(jdk_dir: Path) -> int | None:
    """Read major Java version from a JDK's `release` file (e.g. JAVA_VERSION="21.0.6" -> 21)."""
    release_file = jdk_dir / "release"
    java_bin = jdk_dir / "bin" / ("java.exe" if os.name == "nt" else "java")
    if not release_file.is_file() or not java_bin.is_file():
        return None
    try:
        text = release_file.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return None
    m = re.search(r'JAVA_VERSION="(\d+)(?:\.(\d+))?', text)
    if not m:
        return None
    first = int(m.group(1))
    if first == 1 and m.group(2):
        return int(m.group(2))
    return first


def discover_java_home(min_major: int = 17, max_major: int = 21) -> str | None:
    """Locate a compatible JDK (Java 17..21 preferred for PySpark 4.x; >=11 for PySpark 3.5)."""
    env_jh = os.environ.get("JAVA_HOME")
    if env_jh:
        major = _read_jdk_major(Path(env_jh))
        if major is not None and min_major <= major <= max_major:
            return str(Path(env_jh))

    candidates: list[tuple[int, Path]] = []
    search_roots: list[Path] = []

    # Project-local portable JDK (e.g. Temurin unzipped into <project>/.tools/) takes priority
    tools_dir = PROJECT_ROOT / ".tools"
    if tools_dir.is_dir():
        search_roots.extend([p for p in tools_dir.iterdir() if p.is_dir()])

    if os.name == "nt":
        for base in [
            Path(r"C:\Program Files\Java"),
            Path(r"C:\Program Files\Eclipse Adoptium"),
            Path(r"C:\Program Files\Microsoft"),
            Path(r"C:\Program Files\BellSoft"),
            Path(r"C:\Program Files\Zulu"),
            Path.home() / ".jdks",
        ]:
            if base.is_dir():
                search_roots.extend([p for p in base.iterdir() if p.is_dir()])
        jb_root = Path(r"C:\Program Files\JetBrains")
        if jb_root.is_dir():
            for ide_dir in jb_root.iterdir():
                jbr = ide_dir / "jbr"
                if jbr.is_dir():
                    search_roots.append(jbr)
    else:
        for base in [
            Path("/usr/lib/jvm"),
            Path("/Library/Java/JavaVirtualMachines"),
            Path("/opt/homebrew/opt"),
            Path.home() / ".sdkman" / "candidates" / "java",
        ]:
            if base.is_dir():
                for child in base.iterdir():
                    if child.is_dir():
                        search_roots.append(child)
                        macos_home = child / "Contents" / "Home"
                        if macos_home.is_dir():
                            search_roots.append(macos_home)

    for cand in search_roots:
        major = _read_jdk_major(cand)
        if major is not None and min_major <= major <= max_major:
            candidates.append((major, cand))

    if not candidates:
        return env_jh

    # Prefer Java 21 or 17 (highest within supported range)
    candidates.sort(key=lambda item: (item[0], str(item[1])), reverse=True)
    return str(candidates[0][1])


def configure_spark_env() -> dict[str, str]:
    """Configure PYSPARK_PYTHON and JAVA_HOME before initializing SparkSession."""
    os.environ["PYSPARK_PYTHON"] = sys.executable
    os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

    java_home = discover_java_home(min_major=17, max_major=21)
    if java_home:
        os.environ["JAVA_HOME"] = java_home
        bin_dir = str(Path(java_home) / "bin")
        current_path = os.environ.get("PATH", "")
        if bin_dir.lower() not in current_path.lower():
            os.environ["PATH"] = f"{bin_dir}{os.pathsep}{current_path}"

    return {
        "python": sys.executable,
        "java_home": os.environ.get("JAVA_HOME", ""),
    }


def build_spark_session(
    app_name: str,
    master: str = "local[*]",
    driver_memory: str = "6g",
    shuffle_partitions: int = 16,
):
    """Build a configured SparkSession optimized for local/HDFS MLlib workloads."""
    configure_spark_env()
    from pyspark.sql import SparkSession

    builder = (
        SparkSession.builder
        .appName(app_name)
        .master(master)
        .config("spark.driver.memory", driver_memory)
        .config("spark.driver.host", "127.0.0.1")
        .config("spark.driver.bindAddress", "127.0.0.1")
        .config("spark.sql.shuffle.partitions", str(shuffle_partitions))
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        .config("spark.sql.parquet.compression.codec", "snappy")
        .config("spark.ui.enabled", "false")
    )
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def has_windows_winutils() -> bool:
    """Return True if non-Windows or if winutils.exe is available under HADOOP_HOME."""
    if os.name != "nt":
        return True
    hh = os.environ.get("HADOOP_HOME", "")
    if not hh:
        return False
    return (Path(hh) / "bin" / "winutils.exe").is_file()


def write_parquet_portable(df, target_path: str | Path) -> str:
    """
    Write a Spark DataFrame to Parquet cleanly across HDFS, Linux, macOS, and Windows.
    On Windows without winutils.exe, avoids Hadoop NativeIO$Windows.access0 failure
    by streaming batches via PyArrow into a Snappy Parquet directory/file readable
    by `spark.read.parquet(...)`.
    """
    target_str = str(target_path)
    if target_str.startswith("hdfs://") or has_windows_winutils():
        df.write.mode("overwrite").parquet(target_str)
        return target_str

    import shutil
    import pyarrow.parquet as pq

    out_dir = Path(target_str)
    if out_dir.exists():
        if out_dir.is_dir():
            shutil.rmtree(out_dir)
        else:
            out_dir.unlink()
    out_dir.mkdir(parents=True, exist_ok=True)
    part_file = out_dir / "part-00000.snappy.parquet"

    if hasattr(df, "toArrow"):
        arrow_tbl = df.toArrow()
        pq.write_table(arrow_tbl, part_file, compression="snappy")
    else:
        pdf = df.toPandas()
        pdf.to_parquet(part_file, engine="pyarrow", compression="snappy", index=False)
    return str(out_dir)


def extract_feature_names(transformed_df, features_col: str, fallback_names: list[str] | None = None) -> list[str]:
    """Extract expanded human-readable feature names (including OHE categories) from Spark ML metadata."""
    try:
        meta = transformed_df.schema[features_col].metadata
        ml_attr = meta.get("ml_attr", {})
        attrs_by_type = ml_attr.get("attrs", {})
        all_attrs = []
        for attr_type in ("numeric", "binary", "nominal"):
            all_attrs.extend(attrs_by_type.get(attr_type, []))
        if all_attrs:
            all_attrs.sort(key=lambda a: int(a["idx"]))
            return [str(a.get("name", f"feature_{a['idx']}")) for a in all_attrs]
    except Exception:
        pass
    return list(fallback_names) if fallback_names else []


def assert_no_target_leakage(
    feature_cols: Iterable[str],
    forbidden_cols: Iterable[str],
    task_name: str,
) -> dict:
    """Programmatically verify zero target/accounting-identity leakage in MLlib inputs."""
    feat_set = set(feature_cols)
    forb_set = set(forbidden_cols)
    overlap = sorted(feat_set & forb_set)
    if overlap:
        raise AssertionError(
            f"[DATA LEAKAGE BLOCKED] Task '{task_name}' included forbidden columns: {overlap}"
        )
    return {
        "task": task_name,
        "leakage_check_passed": True,
        "num_input_feature_columns": len(feat_set),
        "verified_excluded_columns": sorted(forb_set),
        "overlapping_leaky_columns": overlap,
    }
