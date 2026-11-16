#!/usr/bin/env python3
"""Validate the secondary-polytope optimization oracle against TOPCOM.

For every test configuration A:

1. TOPCOM (points2triangs --heights) lists every regular triangulation T of A
   together with a height vector h(T) in the interior of T's secondary cone
   (TOPCOM uses the lower-hull convention).
2. GKZ(T) is computed here from T's simplices: phi_i = sum over simplices
   containing a_i of |det [a; 1]| (un-normalized volumes, as the oracle returns).
3. Checks, all in exact integer arithmetic:
   H  for every T, the oracle maximizing c = -L*h(T) (L clears denominators)
      returns exactly GKZ(T): every vertex is hit, with the right orientation;
   D  the GKZ vectors of distinct regular triangulations are distinct, and
      sum(GKZ) = (d+1) * V_norm for every T;
   R  for random integral c, the oracle returns a GKZ vector of the list that
      attains max over the list of c . g (a non-generic c may return DEG);
   E  (with --respol) respol's full secondary enumeration, res_enum_d -s,
      finds as many vertices as TOPCOM finds regular triangulations.

Usage: validate_topcom.py --topcom DIR --gkz-query EXE [--respol EXE]
                          [--random N] [--seed S]
"""

import argparse
import fractions
import itertools
import math
import random
import re
import subprocess
import sys
import tempfile


def det_int(rows):
    """Exact determinant of a square integer matrix (Bareiss)."""
    a = [list(r) for r in rows]
    n = len(a)
    sign, prev = 1, 1
    for k in range(n - 1):
        if a[k][k] == 0:
            for i in range(k + 1, n):
                if a[i][k] != 0:
                    a[k], a[i] = a[i], a[k]
                    sign = -sign
                    break
            else:
                return 0
        for i in range(k + 1, n):
            for j in range(k + 1, n):
                a[i][j] = (a[i][j] * a[k][k] - a[i][k] * a[k][j]) // prev
        prev = a[k][k]
    return sign * a[n - 1][n - 1]


def gkz(points, simplices):
    phi = [0] * len(points)
    for s in simplices:
        v = abs(det_int([list(points[i]) + [1] for i in s]))
        for i in s:
            phi[i] += v
    return tuple(phi)


def run_topcom(topcom_dir, points):
    inp = "[" + ",".join("[" + ",".join(map(str, list(p) + [1])) + "]"
                         for p in points) + "]\n"
    out = subprocess.run([f"{topcom_dir}/points2triangs", "--heights"],
                         input=inp, capture_output=True, text=True, check=True)
    triangs = []
    pat = re.compile(r"h\[(\{.*\})\] := \[(.*)\];")
    for line in out.stdout.splitlines():
        m = pat.match(line.strip())
        if not m:
            continue
        simp = [tuple(int(x) for x in s.split(","))
                for s in re.findall(r"\{([0-9,]+)\}", m.group(1))]
        h = [fractions.Fraction(x) for x in m.group(2).split(",")]
        triangs.append((simp, h))
    return triangs


def run_oracle(exe, points, costs):
    d = len(points[0])
    lines = [f"{d} {len(points)}"]
    lines += [" ".join(map(str, p)) for p in points]
    lines.append(str(len(costs)))
    lines += [" ".join(map(str, c)) for c in costs]
    out = subprocess.run([exe], input="\n".join(lines) + "\n",
                         capture_output=True, text=True, check=True)
    res = []
    for line in out.stdout.splitlines():
        tok = line.split()
        res.append(None if tok[0] == "DEG" else tuple(int(x) for x in tok[1:]))
    stats = dict(kv.split("=") for kv in out.stderr.split())
    return res, stats


def run_respol(exe, points):
    """Number of vertices of Sigma(A) found by res_enum_d -s (no Cayley trick)."""
    d, m = len(points[0]), len(points)
    inp = (f"{d}\n{m} | {' '.join(map(str, range(m)))}\n["
           + ",".join("[" + ",".join(map(str, p)) + "]" for p in points) + "]\n")
    with tempfile.TemporaryDirectory() as cwd:   # res_enum_d writes res_vertices.txt
        out = subprocess.run([exe, "-v", "0", "-s"], input=inp, cwd=cwd,
                             capture_output=True, text=True, check=True)
    return int(out.stdout.split()[0])


def configs(rng):
    """(name, points) pairs. Coordinates are integers."""
    out = []
    out.append(("A={1,2,4,6} (draft Ex. 1)", [(1,), (2,), (4,), (6,)]))
    for n in range(4, 8):
        out.append((f"{n}-collinear", [(i,) for i in range(n)]))
    for n in range(4, 9):
        out.append((f"{n}-gon (i,i^2)", [(i, i * i) for i in range(n)]))
    out.append(("3-cube", list(itertools.product((0, 1), repeat=3))))
    out.append(("square + centre", [(0, 0), (2, 0), (0, 2), (2, 2), (1, 1)]))
    out.append(("3x3 grid", list(itertools.product(range(3), repeat=2))))
    out.append(("2x4 grid", list(itertools.product(range(2), range(4)))))
    # products of simplices: Delta_1 x Delta_2 (d=3), Delta_2 x Delta_2 (d=4)
    def simplex(k):
        return [tuple(1 if j == i else 0 for j in range(k)) for i in range(k)] \
            + [tuple([0] * k)]
    for a, b in ((1, 2), (2, 2)):
        out.append((f"Delta_{a} x Delta_{b}",
                    [p + q for p in simplex(a) for q in simplex(b)]))
    out.append(("cyclic C(7,3)", [(t, t * t, t ** 3) for t in range(7)]))
    for d, m, k in ((2, 8, 3), (2, 9, 2), (3, 8, 2), (4, 8, 1)):
        for r in range(k):
            pts = set()
            while len(pts) < m:
                pts.add(tuple(rng.randint(-6, 6) for _ in range(d)))
            out.append((f"random d={d} m={m} #{r}", sorted(pts)))
    return out


def lcm_denominators(h):
    return math.lcm(*[x.denominator for x in h])


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--topcom", required=True, help="TOPCOM src/ directory")
    ap.add_argument("--gkz-query", required=True, help="gkz_query executable")
    ap.add_argument("--respol", help="res_enum_d executable (optional check E)")
    ap.add_argument("--random", type=int, default=200)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    all_ok = True
    hdr = (f"{'configuration':28s} {'d':>2s} {'m':>3s} {'#reg':>5s} "
           f"{'H':>9s} {'D':>3s} {'R ok/deg':>10s} {'oracle s':>9s} "
           f"{'E':>5s}  verdict")
    print(hdr)
    print("-" * len(hdr))
    for name, pts in configs(rng):
        d, m = len(pts[0]), len(pts)
        triangs = run_topcom(args.topcom, pts)
        verts = [gkz(pts, simp) for simp, _ in triangs]
        vset = set(verts)
        vnorm_times = {sum(v) for v in verts}
        d_ok = len(vset) == len(verts) and len(vnorm_times) == 1 \
            and next(iter(vnorm_times)) % (d + 1) == 0

        costs = []
        for _, h in triangs:
            lc = lcm_denominators(h)
            costs.append([int(-x * lc) for x in h])
        rand_costs = [[rng.randint(-10 ** 6, 10 ** 6) for _ in range(m)]
                      for _ in range(args.random)]
        res, stats = run_oracle(args.gkz_query, pts, costs + rand_costs)

        h_hits = sum(1 for r, v in zip(res[:len(costs)], verts) if r == v)
        r_ok = r_deg = 0
        for c, r in zip(rand_costs, res[len(costs):]):
            if r is None:
                r_deg += 1
                continue
            best = max(sum(ci * gi for ci, gi in zip(c, v)) for v in vset)
            if r in vset and sum(ci * gi for ci, gi in zip(c, r)) == best:
                r_ok += 1
        ok = d_ok and h_hits == len(verts) and r_ok + r_deg == len(rand_costs)
        e_col = "-"
        if args.respol:
            e = run_respol(args.respol, pts)
            e_col = str(e)
            ok &= e == len(verts)
        all_ok &= ok
        print(f"{name:28s} {d:2d} {m:3d} {len(verts):5d} "
              f"{h_hits:4d}/{len(verts):<4d} {'ok' if d_ok else 'NO':>3s} "
              f"{r_ok:5d}/{r_deg:<4d} {float(stats['seconds']):9.3f} "
              f"{e_col:>5s}  "
              f"{'PASS' if ok else 'FAIL'}")
        sys.stdout.flush()
    print("ALL PASS" if all_ok else "FAILURES")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
