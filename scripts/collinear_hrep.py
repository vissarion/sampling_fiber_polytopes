#!/usr/bin/env python3
"""Explicit inequality description of the secondary polytope of points on a line.

Usage: collinear_hrep.py CONFIG.txt OUT.hrep [--check]

For distinct points x_0 < ... < x_{N-1} on a line, Sigma(A) is combinatorially an
(N-2)-cube with 2(N-2) facets; in integral GKZ coordinates (lengths), for each
interior point x_i:
  (a) phi_i >= 0, tight on the triangulations that do not use x_i;
  (b) sum_j |x_j - x_i| phi_j >= (x_i - x_0)^2 + (x_{N-1} - x_i)^2, tight on those that
      use x_i: with the concave lift w_j = -|x_j - x_i|, w . phi_T = 2 int psi_T and
      psi_T = -|x - x_i| exactly when x_i is a vertex of T, smaller otherwise.
Output lines "h c_1 ... c_m" mean c . phi <= h, in the order of the points in CONFIG
(the input format of sample_run / volume_run hrep=). --check enumerates all
2^(N-2) triangulations (N <= 20) and verifies validity and tightness counts.
"""
import itertools
import sys


def read_config(path):
    rows = [l.split("#")[0].split() for l in open(path)]
    rows = [r for r in rows if r]
    d, m = int(rows[0][0]), int(rows[0][1])
    if d != 1:
        raise SystemExit("collinear_hrep: d must be 1")
    return [int(r[0]) for r in rows[1:1 + m]]


def hrep(x):
    order = sorted(range(len(x)), key=lambda i: x[i])
    if len(set(x)) != len(x):
        raise SystemExit("collinear_hrep: points must be distinct")
    lo, hi = x[order[0]], x[order[-1]]
    out = []
    for i in order[1:-1]:
        c = [0] * len(x)
        c[i] = -1
        out.append((0, c))                                   # -phi_i <= 0
        c = [-abs(x[j] - x[i]) for j in range(len(x))]
        out.append((-((x[i] - lo) ** 2 + (hi - x[i]) ** 2), c))
    return out


def gkz(x, used):
    order = sorted(range(len(x)), key=lambda i: x[i])
    verts = [order[0]] + [i for i in order[1:-1] if i in used] + [order[-1]]
    phi = [0] * len(x)
    for a, b in zip(verts, verts[1:]):
        phi[a] += x[b] - x[a]
        phi[b] += x[b] - x[a]
    return phi


def check(x, H):
    order = sorted(range(len(x)), key=lambda i: x[i])
    interior = order[1:-1]
    tight = [0] * len(H)
    for k in range(len(interior) + 1):
        for used in itertools.combinations(interior, k):
            phi = gkz(x, set(used))
            for r, (h, c) in enumerate(H):
                v = sum(ci * pi for ci, pi in zip(c, phi))
                if v > h:
                    raise SystemExit(f"violated: row {r}, triangulation {used}")
                tight[r] += v == h
    half = 2 ** (len(interior) - 1)
    ok = all(t == half for t in tight)
    print(f"{2 ** len(interior)} triangulations, {len(H)} inequalities, "
          f"each tight on {set(tight)} (expected {half}): {'OK' if ok else 'FAIL'}")
    return ok


def main():
    x = read_config(sys.argv[1])
    H = hrep(x)
    with open(sys.argv[2], "w") as f:
        f.write(f"# {len(H)} inequalities c . phi <= h for {sys.argv[1]}: h c_1 ... c_m\n")
        for h, c in H:
            f.write(" ".join(map(str, [h] + c)) + "\n")
    if "--check" in sys.argv and not check(x, H):
        sys.exit(1)


if __name__ == "__main__":
    main()
