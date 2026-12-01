#!/usr/bin/env python3
"""Summarise volume_run outputs: estimates against exact volumes and Orevkov's bound.

Usage: analyse_volume.py RUNDIR [--cfg CFGDIR] [--json OUT.json]

RUNDIR holds volume_run outputs named INSTANCE.TAG.SEED.json (TAG = the arm, e.g.
ball-w100). For each (instance, arm) it reports the estimates of vol Sigma(A) in
two conventions:

  chart    Euclidean n-volume of Sigma(A) in R^m (orthonormal chart of its affine
           hull); the convention of volume_run's log_vol_chart and of
           ground_truth.py's volume_chart
  lattice  normalised so that a fundamental cell of the lattice
           Z^m cap lin(Sigma - Sigma) has volume 1 (Orevkov's vol_N). Its covolume
           is sqrt(det(Ahat Ahat^T)) / g, Ahat = [1; A], g = gcd of the maximal
           minors of Ahat (computed exactly here).

Exact values, when known:
  * collinear-N: Orevkov, Thm 1: vol_lattice = 2^(k-1) k^(k-2) / k!, k = N - 1
    (checked against exact hulls for k <= 10 by scripts/orevkov_check.py);
  * CFGDIR/INSTANCE.truth.json from ground_truth.py (TOPCOM + exact hull).

Orevkov, Thm 3 (as printed): vol_N Delta(E_A) > prod_{k=1}^d (k+1)^{i_k} (N-c)!/N!,
c = i_0 - d - 1, i_k = number of points of A in the relative interior of k-faces
of conv A, N = n. Computed here for d <= 2. Known to fail as printed for d = 1,
N - 1 = 3, 4 (STATUS.md 12.3: the proof bounds a coordinate projection whose
lattice index is n), so the ratio estimate/bound is reported, not asserted.
"""
import argparse
import collections
import glob
import itertools
import json
import math
import os
import statistics as st
from fractions import Fraction
from math import gcd


def read_config(path):
    rows = []
    for line in open(path):
        line = line.split("#")[0].split()
        if line:
            rows.append([int(x) for x in line])
    d, m = rows[0]
    return d, rows[1:1 + m]


def det(M):
    M = [[Fraction(x) for x in r] for r in M]
    n, s = len(M), Fraction(1)
    for c in range(n):
        p = next((i for i in range(c, n) if M[i][c] != 0), None)
        if p is None:
            return Fraction(0)
        if p != c:
            M[c], M[p] = M[p], M[c]
            s = -s
        s *= M[c][c]
        for i in range(c + 1, n):
            f = M[i][c] / M[c][c]
            M[i] = [a - f * b for a, b in zip(M[i], M[c])]
    return s


def log_covolume(d, pts):
    """log covolume of Z^m cap ker(Ahat), Ahat = [1; A]  ((d+1) x m)."""
    m = len(pts)
    cols = [[1] + list(p) for p in pts]
    g = 0
    for S in itertools.combinations(range(m), d + 1):
        v = int(det([[cols[j][i] for j in S] for i in range(d + 1)]))
        g = gcd(g, abs(v))
        if g == 1:
            break
    G = [[sum(cols[k][i] * cols[k][j] for k in range(m)) for j in range(d + 1)]
         for i in range(d + 1)]
    return 0.5 * math.log(float(det(G))) - math.log(g), g


def face_counts(d, pts):
    """(i_0, ..., i_d) for d <= 2: points of A in the relative interior of k-faces."""
    if d == 1:
        xs = [p[0] for p in pts]
        return [2, len(pts) - 2]
    if d != 2:
        return None
    P = sorted(set(map(tuple, pts)))

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lower, upper = [], []
    for p in P:                      # strict hull (collinear points dropped)
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(P):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    V = lower[:-1] + upper[:-1]
    edges = list(zip(V, V[1:] + V[:1]))

    def on_edge(p):
        for a, b in edges:
            if cross(a, b, p) == 0 and min(a[0], b[0]) <= p[0] <= max(a[0], b[0]) \
                    and min(a[1], b[1]) <= p[1] <= max(a[1], b[1]):
                return True
        return False
    Vs = set(V)
    i0 = sum(1 for p in P if p in Vs)
    i1 = sum(1 for p in P if p not in Vs and on_edge(p))
    return [i0, i1, len(P) - i0 - i1]


def log_orevkov_bound(d, n, counts):
    if counts is None:
        return None
    c = counts[0] - d - 1
    s = sum(counts[k] * math.log(k + 1) for k in range(1, d + 1))
    return s + math.lgamma(n - c + 1) - math.lgamma(n + 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rundir")
    ap.add_argument("--cfg", default=None, help="configs and .truth.json (default RUNDIR/../cfg)")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    cfgdir = a.cfg or os.path.join(a.rundir, "..", "..", "cfg")

    runs = collections.defaultdict(list)
    failed = collections.Counter()
    for f in sorted(glob.glob(os.path.join(a.rundir, "*.json"))):
        base = os.path.basename(f)[:-5]
        inst, tag, seed = base.rsplit(".", 2)
        try:
            j = json.loads(open(f).read().strip().splitlines()[-1])
        except Exception:
            failed[(inst, tag)] += 1
            continue
        if not j.get("ok"):
            failed[(inst, tag)] += 1
            continue
        runs[(inst, tag)].append(j)

    out = []
    print(f"{'instance':14s} {'arm':12s} {'n':>3s} {'runs':>4s} {'mean rel err':>12s} {'sd':>6s} "
          f"{'max|err|':>8s} {'log10 vol_lat':>13s} {'log10 Thm3':>10s} {'med s':>8s} {'med calls':>9s}")
    for (inst, tag), js in sorted(runs.items(), key=lambda kv: (kv[1][0]["n"], kv[0])):
        cfg = os.path.join(cfgdir, inst + ".txt")
        d, pts = read_config(cfg)
        n = len(pts) - d - 1
        lcov, g = log_covolume(d, pts)
        exact_lat = None
        if inst.startswith("collinear-"):
            k = len(pts) - 1
            exact_lat = (k - 1) * math.log(2) + (k - 2) * math.log(k) - math.lgamma(k + 1)
        tp = os.path.join(cfgdir, inst + ".truth.json")
        if exact_lat is None and os.path.exists(tp):
            try:
                exact_lat = math.log(json.load(open(tp))["volume_chart"]) - lcov
            except (ValueError, KeyError):
                pass                     # still being computed
        lb = log_orevkov_bound(d, n, face_counts(d, pts))
        est_lat = [j["log_vol_chart"] - lcov for j in js]
        rel = [math.exp(e - exact_lat) - 1 for e in est_lat] if exact_lat is not None else None
        secs = [j["total_seconds"] for j in js]
        calls = [j["total_oracle_calls"] for j in js]
        row = {"instance": inst, "arm": tag, "n": n, "runs": len(js), "failed": failed[(inst, tag)],
               "gcd_minors": g, "log_covolume": lcov,
               "log_vol_lattice": est_lat, "log_exact_lattice": exact_lat,
               "rel_err": rel, "log_orevkov_thm3": lb,
               "seconds": secs, "oracle_calls": calls}
        out.append(row)
        L10 = math.log(10)
        mlat = st.mean(est_lat) / L10
        print(f"{inst:14s} {tag:12s} {n:3d} {len(js):4d} "
              + (f"{st.mean(rel):+12.3f} {st.pstdev(rel):6.3f} {max(abs(r) for r in rel):8.3f} "
                 if rel else f"{'-':>12s} {'-':>6s} {'-':>8s} ")
              + f"{mlat:13.3f} " + (f"{lb / L10:10.3f} " if lb is not None else f"{'-':>10s} ")
              + f"{st.median(secs):8.1f} {st.median(calls):9.0f}"
              + (f"  ({failed[(inst, tag)]} failed)" if failed[(inst, tag)] else ""))
    for k, v in failed.items():
        if k not in runs:
            print(f"{k[0]:14s} {k[1]:12s} all {v} runs failed or unfinished")
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
