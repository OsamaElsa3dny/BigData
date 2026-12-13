#!/usr/bin/env python3
"""
Phase 3 (Team 3 / Role A) — Hadoop Streaming Mapper
Task: Pickup-Zone Revenue & Trip-Count Aggregation (NYC Yellow Taxi Jan 2025)

Reads raw CSV lines from stdin (skipping header), applies the shared Phase 3
validity filters, and emits:
    <PULocationID>\t<count>,<total_amount>,<fare_amount>,<tip_amount>,<trip_distance>

Shared filter predicates (identical across Hadoop Streaming, Pandas, PySpark RDD, PySpark DF):
  - PULocationID in [1, 265]
  - 0 < trip_distance <= 100
  - 0 < fare_amount <= 500
  - total_amount > 0
  - tip_amount >= 0
"""
import sys


def main() -> None:
    write = sys.stdout.write
    for line in sys.stdin:
        if not line or line.startswith("VendorID"):
            continue
        parts = line.rstrip("\r\n").split(",")
        if len(parts) < 17:
            continue
        try:
            pu_id = int(float(parts[7]))
            trip_distance = float(parts[4])
            fare_amount = float(parts[10])
            tip_amount = float(parts[13])
            total_amount = float(parts[16])
        except ValueError:
            continue

        if not (1 <= pu_id <= 265):
            continue
        if not (0.0 < trip_distance <= 100.0):
            continue
        if not (0.0 < fare_amount <= 500.0):
            continue
        if total_amount <= 0.0 or tip_amount < 0.0:
            continue

        # Zero-pad key to 3 digits so lexicographical Hadoop sort == numerical sort
        write(f"{pu_id:03d}\t1,{total_amount},{fare_amount},{tip_amount},{trip_distance}\n")


if __name__ == "__main__":
    main()
