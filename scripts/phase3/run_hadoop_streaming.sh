#!/usr/bin/env bash
# ==============================================================================
# Phase 3 (Team 3 / Role A) — Hadoop Streaming MapReduce Runner
# Executes mapper.py + combiner.py + reducer.py via Hadoop Streaming on HDFS
# (or Hadoop LocalJobRunner with --local), exports standardized CSV output,
# and saves complete terminal execution logs.
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

# Configurable defaults (override via env vars or CLI flags)
HADOOP_HOME="${HADOOP_HOME:-/home/osamaelsa3dny/hadoop}"
JAVA_HOME="${JAVA_HOME:-/usr/lib/jvm/java-21-openjdk-amd64}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
MODE="hdfs"
INPUT_PATH="/bigdata_project/raw/csv/yellow_tripdata_2025-01.csv"
OUTPUT_DIR="/bigdata_project/outputs/phase3_mapreduce"
LOCAL_OUT_CSV="${PROJECT_ROOT}/outputs/phase3/hadoop_streaming_result.csv"
LOG_FILE="${PROJECT_ROOT}/logs/phase3/01_hadoop_streaming.log"
USE_COMBINER="true"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --local)
            MODE="local"
            shift
            ;;
        --hdfs)
            MODE="hdfs"
            shift
            ;;
        --input)
            INPUT_PATH="$2"
            shift 2
            ;;
        --output-dir)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        --out-csv)
            LOCAL_OUT_CSV="$2"
            shift 2
            ;;
        --log)
            LOG_FILE="$2"
            shift 2
            ;;
        --python)
            PYTHON_BIN="$2"
            shift 2
            ;;
        --no-combiner)
            USE_COMBINER="false"
            shift
            ;;
        *)
            echo "Unknown argument: $1" >&2
            exit 1
            ;;
    esac
done

export HADOOP_HOME JAVA_HOME
export PATH="${HADOOP_HOME}/bin:${HADOOP_HOME}/sbin:${JAVA_HOME}/bin:${PATH}"

mkdir -p "$(dirname "${LOCAL_OUT_CSV}")" "$(dirname "${LOG_FILE}")"

# Locate hadoop-streaming JAR
STREAMING_JAR="$(find "${HADOOP_HOME}/share/hadoop/tools/lib" -maxdepth 1 -name 'hadoop-streaming-*.jar' 2>/dev/null | head -n 1 || true)"
if [[ -z "${STREAMING_JAR}" ]]; then
    echo "ERROR: Could not find hadoop-streaming-*.jar under ${HADOOP_HOME}/share/hadoop/tools/lib" >&2
    exit 1
fi

MAPPER="${SCRIPT_DIR}/mapper.py"
COMBINER="${SCRIPT_DIR}/combiner.py"
REDUCER="${SCRIPT_DIR}/reducer.py"
chmod +x "${MAPPER}" "${COMBINER}" "${REDUCER}"

run_job() {
    echo "=============================================================================="
    echo "PHASE 3 (TEAM 3 / ROLE A) — HADOOP STREAMING MAPREDUCE EXECUTION LOG"
    echo "Timestamp     : $(date -u '+%Y-%m-%d %H:%M:%S UTC')"
    echo "Mode          : ${MODE}"
    echo "Hadoop Home   : ${HADOOP_HOME}"
    echo "Streaming JAR : ${STREAMING_JAR}"
    echo "Python Bin    : ${PYTHON_BIN}"
    echo "Input         : ${INPUT_PATH}"
    echo "Output Dir    : ${OUTPUT_DIR}"
    echo "Combiner      : ${USE_COMBINER}"
    echo "=============================================================================="
    echo ""

    echo "[1] ENVIRONMENT CHECK"
    hadoop version | head -n 4
    echo ""

    if [[ "${MODE}" == "hdfs" ]]; then
        echo "[2] CLEANING PREVIOUS HDFS OUTPUT DIRECTORY (IF ANY)"
        hdfs dfs -rm -r -f "${OUTPUT_DIR}" || true
        echo ""
    else
        echo "[2] CLEANING PREVIOUS LOCAL OUTPUT DIRECTORY (IF ANY)"
        rm -rf "${OUTPUT_DIR}"
        echo ""
    fi

    echo "[3] RUNNING HADOOP STREAMING JOB"
    START_NS="$("${PYTHON_BIN}" -c 'import time; print(time.perf_counter())')"

    CMD=(
        hadoop jar "${STREAMING_JAR}"
    )
    if [[ "${MODE}" == "local" ]]; then
        CMD+=(
            -D mapreduce.framework.name=local
            -D fs.defaultFS=file:///
            -D mapreduce.job.name="Phase3_NYC_Taxi_Zone_Revenue"
            -D mapreduce.job.reduces=1
            -mapper "${PYTHON_BIN} ${MAPPER}"
        )
        if [[ "${USE_COMBINER}" == "true" ]]; then
            CMD+=(-combiner "${PYTHON_BIN} ${COMBINER}")
        fi
        CMD+=(-reducer "${PYTHON_BIN} ${REDUCER}")
    else
        CMD+=(
            -D mapreduce.job.name="Phase3_NYC_Taxi_Zone_Revenue"
            -D mapreduce.job.reduces=1
            -files "${MAPPER},${COMBINER},${REDUCER}"
            -mapper "${PYTHON_BIN} mapper.py"
        )
        if [[ "${USE_COMBINER}" == "true" ]]; then
            CMD+=(-combiner "${PYTHON_BIN} combiner.py")
        fi
        CMD+=(-reducer "${PYTHON_BIN} reducer.py")
    fi
    CMD+=(
        -input "${INPUT_PATH}"
        -output "${OUTPUT_DIR}"
    )

    cd "${PROJECT_ROOT}"
    echo "$ ${CMD[*]}"
    "${CMD[@]}"

    END_NS="$("${PYTHON_BIN}" -c 'import time; print(time.perf_counter())')"
    ELAPSED="$("${PYTHON_BIN}" -c "print(f'{${END_NS} - ${START_NS}:.4f}')")"
    echo ""
    echo "[4] JOB COMPLETED IN ${ELAPSED} SECONDS"
    echo ""

    echo "[5] EXPORTING STANDARDIZED CSV RESULT -> ${LOCAL_OUT_CSV}"
    HEADER="PULocationID,trip_count,total_revenue,total_fare,total_tip,total_distance,avg_total,avg_fare,avg_tip,avg_distance"
    echo "${HEADER}" > "${LOCAL_OUT_CSV}"
    if [[ "${MODE}" == "hdfs" ]]; then
        hdfs dfs -cat "${OUTPUT_DIR}/part-*" | sed 's/\t/,/' | sort -t, -k1,1n >> "${LOCAL_OUT_CSV}"
    else
        cat "${OUTPUT_DIR}"/part-* | sed 's/\t/,/' | sort -t, -k1,1n >> "${LOCAL_OUT_CSV}"
    fi

    echo ""
    echo "[6] OUTPUT PREVIEW (TOP 10 BY TOTAL REVENUE)"
    "${PYTHON_BIN}" -c "
import pandas as pd
df = pd.read_csv('${LOCAL_OUT_CSV}')
print(f'Active pickup zones: {len(df)} | Total valid trips: {df[\"trip_count\"].sum():,} | Total revenue: \${df[\"total_revenue\"].sum():,.2f}')
print(df.sort_values('total_revenue', ascending=False).head(10).to_string(index=False))
"
    echo ""
    echo "ELAPSED_SECONDS=${ELAPSED}"
}

run_job 2>&1 | tee "${LOG_FILE}"
