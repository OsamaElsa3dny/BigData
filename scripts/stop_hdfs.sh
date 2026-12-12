#!/usr/bin/env bash
set -euo pipefail

export HADOOP_HOME="/home/osamaelsa3dny/hadoop"
export JAVA_HOME="/usr/lib/jvm/java-21-openjdk-amd64"
export PATH="${HADOOP_HOME}/bin:${HADOOP_HOME}/sbin:${JAVA_HOME}/bin:${PATH}"

hdfs --daemon stop secondarynamenode || true
hdfs --daemon stop datanode || true
hdfs --daemon stop namenode || true
jps
