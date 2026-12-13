#!/usr/bin/env python3
"""
Phase 3 (Team 3 / Role A) — Hadoop Streaming Combiner
Performs map-side local pre-aggregation of associative/commutative sums:
    (count, sum_total_amount, sum_fare_amount, sum_tip_amount, sum_trip_distance)

Input  (stdin, sorted by key):  <PULocationID>\t<count>,<total>,<fare>,<tip>,<dist>
Output (stdout):                <PULocationID>\t<sum_count>,<sum_total>,<sum_fare>,<sum_tip>,<sum_dist>
"""
import sys


def main() -> None:
    write = sys.stdout.write
    current_key = None
    c_count = 0
    c_total = 0.0
    c_fare = 0.0
    c_tip = 0.0
    c_dist = 0.0

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        tab_idx = line.find("\t")
        if tab_idx == -1:
            continue
        key = line[:tab_idx]
        vals = line[tab_idx + 1:].split(",")
        if len(vals) != 5:
            continue
        try:
            cnt = int(vals[0])
            tot = float(vals[1])
            fare = float(vals[2])
            tip = float(vals[3])
            dist = float(vals[4])
        except ValueError:
            continue

        if key == current_key:
            c_count += cnt
            c_total += tot
            c_fare += fare
            c_tip += tip
            c_dist += dist
        else:
            if current_key is not None:
                write(f"{current_key}\t{c_count},{c_total},{c_fare},{c_tip},{c_dist}\n")
            current_key = key
            c_count = cnt
            c_total = tot
            c_fare = fare
            c_tip = tip
            c_dist = dist

    if current_key is not None:
        write(f"{current_key}\t{c_count},{c_total},{c_fare},{c_tip},{c_dist}\n")


if __name__ == "__main__":
    main()
