#!/usr/bin/env bash
set -euo pipefail

export HADOOP_HOME="/home/osamaelsa3dny/hadoop"
export JAVA_HOME="/usr/lib/jvm/java-21-openjdk-amd64"
export PATH="${HADOOP_HOME}/bin:${HADOOP_HOME}/sbin:${JAVA_HOME}/bin:${PATH}"

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG_DIR="${PROJECT_ROOT}/logs"
SEC_DIR="${LOG_DIR}/sections"
COMBINED_LOG="${LOG_DIR}/02_hdfs_upload_and_verify.log"
KEEP_RUNNING="${1:-}"

mkdir -p "${LOG_DIR}" "${SEC_DIR}"

STARTED_DAEMONS=()

cleanup() {
    if [[ "${KEEP_RUNNING}" != "--keep-running" && ${#STARTED_DAEMONS[@]} -gt 0 ]]; then
        echo ""
        echo "[8] CLEANLY STOPPING SESSION-STARTED HDFS DAEMONS (restart anytime via scripts/start_hdfs.sh)"
        for d in "${STARTED_DAEMONS[@]}"; do
            hdfs --daemon stop "${d}" || true
        done
    fi
}

start_if_missing() {
    local proc_name="$1"
    local daemon_name="$2"
    if ! jps | grep -qw "${proc_name}"; then
        echo "Starting ${proc_name}..."
        hdfs --daemon start "${daemon_name}"
        STARTED_DAEMONS=("${daemon_name}" "${STARTED_DAEMONS[@]+"${STARTED_DAEMONS[@]}"}")
    else
        echo "${proc_name} already running."
    fi
}

run_and_log() {
    local sec_file="$1"
    shift
    {
        echo "$ $*"
        "$@"
    } | tee "${sec_file}"
}

main() {
    trap cleanup EXIT
    echo "=============================================================================="
    echo "PHASE 1 (TEAM 1 / ROLE A) — HDFS UPLOAD & STORAGE VERIFICATION LOG"
    echo "Timestamp: $(date -u '+%Y-%m-%d %H:%M:%S UTC')"
    echo "=============================================================================="
    echo ""

    echo "[0] ENSURE LOCAL HDFS DAEMONS ARE RUNNING"
    start_if_missing "NameNode" "namenode"
    start_if_missing "DataNode" "datanode"
    start_if_missing "SecondaryNameNode" "secondarynamenode"
    echo ""

    echo "[1] HADOOP & JVM ENVIRONMENT"
    echo "$ hadoop version"
    hadoop version | head -n 4
    echo ""
    run_and_log "${SEC_DIR}/01_jps.txt" jps
    echo ""

    echo "[2] HDFS SAFEMODE & CLUSTER REPORT"
    echo "$ hdfs dfsadmin -safemode wait"
    hdfs dfsadmin -safemode wait
    # Wait briefly until at least 1 live datanode registers
    for _ in $(seq 1 15); do
        if hdfs dfsadmin -report 2>/dev/null | grep -q "Live datanodes (1)"; then
            break
        fi
        sleep 1
    done
    echo ""
    run_and_log "${SEC_DIR}/02_dfsadmin_report.txt" hdfs dfsadmin -report
    echo ""

    echo "[3] CREATE HDFS DIRECTORY HIERARCHY"
    echo "$ hdfs dfs -mkdir -p /bigdata_project/raw/parquet /bigdata_project/raw/csv /bigdata_project/lookup /bigdata_project/sample /bigdata_project/processed /bigdata_project/outputs"
    hdfs dfs -mkdir -p \
        /bigdata_project/raw/parquet \
        /bigdata_project/raw/csv \
        /bigdata_project/lookup \
        /bigdata_project/sample \
        /bigdata_project/processed \
        /bigdata_project/outputs
    echo "Created HDFS folders under /bigdata_project/"
    echo ""

    echo "[4] UPLOAD DATASET FILES TO HDFS"
    echo "$ hdfs dfs -put -f data/raw/yellow_tripdata_2025-01.parquet /bigdata_project/raw/parquet/"
    hdfs dfs -put -f "${PROJECT_ROOT}/data/raw/yellow_tripdata_2025-01.parquet" /bigdata_project/raw/parquet/yellow_tripdata_2025-01.parquet

    echo "$ hdfs dfs -put -f data/raw/yellow_tripdata_2025-01.csv /bigdata_project/raw/csv/"
    hdfs dfs -put -f "${PROJECT_ROOT}/data/raw/yellow_tripdata_2025-01.csv" /bigdata_project/raw/csv/yellow_tripdata_2025-01.csv

    echo "$ hdfs dfs -put -f data/lookup/taxi_zone_lookup.csv /bigdata_project/lookup/"
    hdfs dfs -put -f "${PROJECT_ROOT}/data/lookup/taxi_zone_lookup.csv" /bigdata_project/lookup/taxi_zone_lookup.csv

    echo "$ hdfs dfs -put -f data/sample/yellow_tripdata_2025-01_sample_10k.csv /bigdata_project/sample/"
    hdfs dfs -put -f "${PROJECT_ROOT}/data/sample/yellow_tripdata_2025-01_sample_10k.csv" /bigdata_project/sample/yellow_tripdata_2025-01_sample_10k.csv
    echo "All 4 files uploaded to HDFS."
    echo ""

    echo "[5] VERIFY HDFS DIRECTORY LISTING & DISK USAGE"
    run_and_log "${SEC_DIR}/03_hdfs_ls.txt" hdfs dfs -ls -R -h /bigdata_project
    echo ""
    run_and_log "${SEC_DIR}/04_hdfs_du.txt" hdfs dfs -du -h -v /bigdata_project/raw /bigdata_project/lookup /bigdata_project/sample /bigdata_project/processed /bigdata_project/outputs
    echo ""

    echo "[6] VERIFY HDFS BLOCK ALLOCATION & HEALTH (FSCK)"
    run_and_log "${SEC_DIR}/05_hdfs_fsck.txt" hdfs fsck /bigdata_project -files -blocks -locations
    echo ""

    echo "[7] SAMPLE CONTENT & LINE COUNT VERIFICATION FROM HDFS"
    {
        set +o pipefail
        echo "$ hdfs dfs -cat /bigdata_project/lookup/taxi_zone_lookup.csv | head -n 6"
        hdfs dfs -cat /bigdata_project/lookup/taxi_zone_lookup.csv | head -n 6
        echo ""
        echo "$ hdfs dfs -cat /bigdata_project/sample/yellow_tripdata_2025-01_sample_10k.csv | head -n 4"
        hdfs dfs -cat /bigdata_project/sample/yellow_tripdata_2025-01_sample_10k.csv | head -n 4
        set -o pipefail
        echo ""
        echo "$ hdfs dfs -cat /bigdata_project/raw/csv/yellow_tripdata_2025-01.csv | wc -l"
        HDFS_CSV_LINES="$(hdfs dfs -cat /bigdata_project/raw/csv/yellow_tripdata_2025-01.csv | wc -l)"
        echo "${HDFS_CSV_LINES}"
    } | tee "${SEC_DIR}/06_hdfs_content_check.txt"
    echo ""
    echo "HDFS upload & verification completed successfully."
}

main 2>&1 | tee "${COMBINED_LOG}"
