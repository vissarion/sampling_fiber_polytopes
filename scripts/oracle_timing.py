#!/usr/bin/env python3
"""E0: time per optimization-oracle call against m, for several d.

For each (d, m) a configuration of m distinct random integer points in
[-R, R]^d is drawn (seeded; R grows with m so that m points fit), K random
integral cost vectors are answered by gkz_query, and the mean wall time per
call is reported (calls that hit a degenerate lifting are included: they are
part of the oracle's cost). One JSON line per (d, m).

Usage: oracle_timing.py --gkz-query EXE [--d 1,2,3,4,5] [--queries K] [--seed S]
       [--m-list "d:m1,m2,...;d:..."]
"""

import argparse
import json
import random
import subprocess

DEFAULT_M = {1: [10, 20, 40, 80, 160], 2: [10, 20, 40, 80, 120],
             3: [10, 20, 30, 40, 60], 4: [10, 15, 20, 30, 40], 5: [10, 15, 20, 25, 32]}


def config(d, m, rng):
    R = 6
    while (2 * R + 1) ** d < 4 * m:
        R *= 2
    pts = set()
    while len(pts) < m:
        pts.add(tuple(rng.randint(-R, R) for _ in range(d)))
    return sorted(pts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gkz-query", required=True)
    ap.add_argument("--d", default="1,2,3,4,5")
    ap.add_argument("--queries", type=int, default=200)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--m-list", default="")
    a = ap.parse_args()
    ms = dict(DEFAULT_M)
    if a.m_list:
        for part in a.m_list.split(";"):
            d, lst = part.split(":")
            ms[int(d)] = [int(x) for x in lst.split(",")]
    rng = random.Random(a.seed)
    for d in [int(x) for x in a.d.split(",")]:
        for m in ms[d]:
            pts = config(d, m, rng)
            lines = [f"{d} {m}"] + [" ".join(map(str, p)) for p in pts]
            lines.append(str(a.queries))
            lines += [" ".join(str(rng.randint(-10 ** 6, 10 ** 6)) for _ in range(m))
                      for _ in range(a.queries)]
            out = subprocess.run([a.gkz_query], input="\n".join(lines) + "\n",
                                 capture_output=True, text=True, check=True)
            st = dict(kv.split("=") for kv in out.stderr.split())
            calls, secs = int(st["calls"]), float(st["seconds"])
            print(json.dumps({"d": d, "m": m, "n": m - d - 1, "calls": calls,
                              "degenerate": int(st["degenerate"]),
                              "ms_per_call": 1000 * secs / max(1, calls)}), flush=True)


if __name__ == "__main__":
    main()
