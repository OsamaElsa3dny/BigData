#!/usr/bin/env bash
set -euo pipefail

export HADOOP_HOME="/home/osamaelsa3dny/hadoop"
export JAVA_HOME="/usr/lib/jvm/java-21-openjdk-amd64"
export PATH="${HADOOP_HOME}/bin:${HADOOP_HOME}/sbin:${JAVA_HOME}/bin:${PATH}"

start_if_missing() {
    local proc_name="$1"
    local daemon_name="$2"
    if ! jps | grep -qw "${proc_name}"; then
        echo "Starting ${proc_name}..."
        hdfs --daemon start "${daemon_name}"
    else
        echo "${proc_name} already running."
    fi
}

start_if_missing "NameNode" "namenode"
start_if_missing "DataNode" "datanode"
start_if_missing "SecondaryNameNode" "secondarynamenode"

hdfs dfsadmin -safemode wait
jps

if [[ "${1:-}" == "--keep-alive" ]]; then
    echo "HDFS daemons active. Keeping session alive (Web UI: http://localhost:9870)..."
    while jps | grep -qw "NameNode"; do
        sleep 30
    done
fi
