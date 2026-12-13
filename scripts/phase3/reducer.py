#!/usr/bin/env python3
"""
Phase 3 (Team 3 / Role A) — Hadoop Streaming Reducer
Aggregates partial sums per PULocationID and computes final averages.

Input  (stdin, sorted by key):  <PULocationID>\t<count>,<total>,<fare>,<tip>,<dist>
Output (stdout, tab-separated):
    <PULocationID>\t<trip_count>,<total_revenue>,<total_fare>,<total_tip>,<total_distance>,<avg_total>,<avg_fare>,<avg_tip>,<avg_distance>
"""
import sys


def emit(key: str, cnt: int, tot: float, fare: float, tip: float, dist: float) -> None:
    if cnt <= 0:
        return
    pu_id = int(key)
    avg_tot = tot / cnt
    avg_fare = fare / cnt
    avg_tip = tip / cnt
    avg_dist = dist / cnt
    sys.stdout.write(
        f"{pu_id}\t{cnt},{tot:.4f},{fare:.4f},{tip:.4f},{dist:.4f},"
        f"{avg_tot:.4f},{avg_fare:.4f},{avg_tip:.4f},{avg_dist:.4f}\n"
    )


def main() -> None:
    current_key = None
    r_count = 0
    r_total = 0.0
    r_fare = 0.0
    r_tip = 0.0
    r_dist = 0.0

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
            r_count += cnt
            r_total += tot
            r_fare += fare
            r_tip += tip
            r_dist += dist
        else:
            if current_key is not None:
                emit(current_key, r_count, r_total, r_fare, r_tip, r_dist)
            current_key = key
            r_count = cnt
            r_total = tot
            r_fare = fare
            r_tip = tip
            r_dist = dist

    if current_key is not None:
        emit(current_key, r_count, r_total, r_fare, r_tip, r_dist)


if __name__ == "__main__":
    main()
