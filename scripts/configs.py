#!/usr/bin/env python3
"""Point configurations for the experiments, with their affine symmetries.

Writes, for each requested instance NAME:
  NAME.txt   "d m" and the m integer points (the input of sample_run and gkz_query)
  NAME.json  family, d, m, n, closed-form vertex count when known, and the
             symmetry generators as permutations of the point indices

The symmetries are used only to CHECK samples (EXPERIMENTS_PLAN.md, E2), never
by the sampler. An affine automorphism g of A permutes the GKZ coordinates and
preserves volume, so the uniform measure on Sigma(A), and hence its centroid,
is invariant: E[phi_i] = E[phi_g(i)]. Every generator is verified here to be
induced by an affine map of R^d that maps A onto itself.

Usage: configs.py OUTDIR NAME [NAME ...]
  ngon-N          points (i, i^2), i = 0..N-1            d = 2
  collinear-N     points 0..N-1                           d = 1
  grid-KxL        {0..K-1} x {0..L-1}                     d = 2
  cube-K          vertices of [0,1]^K                     d = K
  prod-KxL        vertices of Delta_K x Delta_L           d = K+L
  cyclic-N-D      (t, t^2, ..., t^D), t = 0..N-1          d = D
  simplex-M-D     lattice points of M * Delta_D           d = D
  random-M-D-S    M distinct integer points in [-6,6]^D,
                  seed S, all kept (not reduced to convex position)
"""

import itertools
import json
import math
import os
import random
import sys
from fractions import Fraction


def catalan(k):
    return math.comb(2 * k, k) // (k + 1)


def solve_affine(src, dst):
    """Affine map T with T(src[i]) = dst[i] for all i, or None (exact)."""
    d = len(src[0])
    # pick d+1 affinely independent source points greedily
    basis = []
    for i, p in enumerate(src):
        trial = basis + [i]
        M = [[Fraction(x) for x in src[j]] + [Fraction(1)] for j in trial]
        if rank(M) == len(trial):
            basis = trial
        if len(basis) == d + 1:
            break
    if len(basis) < d + 1:
        return None
    # solve for each output coordinate: [src_basis | 1] * coeffs = dst_basis
    M = [[Fraction(x) for x in src[j]] + [Fraction(1)] for j in basis]
    coeffs = []
    for k in range(d):
        rhs = [Fraction(dst[j][k]) for j in basis]
        coeffs.append(gauss_solve(M, rhs))
    for p, q in zip(src, dst):
        for k in range(d):
            v = sum(c * x for c, x in zip(coeffs[k], list(p) + [1]))
            if v != q[k]:
                return None
    return coeffs


def rank(M):
    A = [row[:] for row in M]
    r = 0
    cols = len(A[0])
    for c in range(cols):
        piv = next((i for i in range(r, len(A)) if A[i][c] != 0), None)
        if piv is None:
            continue
        A[r], A[piv] = A[piv], A[r]
        for i in range(len(A)):
            if i != r and A[i][c] != 0:
                f = A[i][c] / A[r][c]
                A[i] = [a - f * b for a, b in zip(A[i], A[r])]
        r += 1
    return r


def gauss_solve(M, b):
    n = len(M)
    A = [row[:] + [bb] for row, bb in zip(M, b)]
    for c in range(n):
        piv = next(i for i in range(c, n) if A[i][c] != 0)
        A[c], A[piv] = A[piv], A[c]
        for i in range(n):
            if i != c and A[i][c] != 0:
                f = A[i][c] / A[c][c]
                A[i] = [a - f * bb for a, bb in zip(A[i], A[c])]
    return [A[i][n] / A[i][i] for i in range(n)]


def perm_from_map(points, f):
    idx = {tuple(p): i for i, p in enumerate(points)}
    return [idx[tuple(f(p))] for p in points]


def make(name):
    parts = name.split("-")
    fam = parts[0]
    count = None
    gens = []
    if fam == "ngon":
        N = int(parts[1])
        pts = [(i, i * i) for i in range(N)]
        # (x, y) -> (N-1-x, y - 2(N-1)x + (N-1)^2) reverses the order
        gens.append(perm_from_map(pts, lambda p: (N - 1 - p[0],
                                                  p[1] - 2 * (N - 1) * p[0] + (N - 1) ** 2)))
        count = catalan(N - 2)
    elif fam == "collinear":
        N = int(parts[1])
        pts = [(i,) for i in range(N)]
        gens.append(perm_from_map(pts, lambda p: (N - 1 - p[0],)))
        count = 2 ** (N - 2)
    elif fam == "grid":
        K, L = map(int, parts[1].split("x"))
        pts = [(i, j) for i in range(K) for j in range(L)]
        gens.append(perm_from_map(pts, lambda p: (K - 1 - p[0], p[1])))
        gens.append(perm_from_map(pts, lambda p: (p[0], L - 1 - p[1])))
        if K == L:
            gens.append(perm_from_map(pts, lambda p: (p[1], p[0])))
    elif fam == "cube":
        K = int(parts[1])
        pts = list(itertools.product((0, 1), repeat=K))
        for c in range(K):
            gens.append(perm_from_map(pts, lambda p, c=c: tuple(1 - x if i == c else x
                                                                for i, x in enumerate(p))))
        for c in range(K - 1):
            gens.append(perm_from_map(pts, lambda p, c=c: tuple(
                p[c + 1] if i == c else p[c] if i == c + 1 else x for i, x in enumerate(p))))
        if K == 3:
            count = 74
    elif fam == "prod":
        K, L = map(int, parts[1].split("x"))

        def simplex(k):  # k+1 vertices in R^k: e_1..e_k and 0
            return [tuple(1 if j == i else 0 for j in range(k)) for i in range(k)] + [tuple([0] * k)]
        SK, SL = simplex(K), simplex(L)
        pts = [p + q for p in SK for q in SL]
        # permutations of the vertices of each factor are affine maps
        for (S, off, k) in ((SK, 0, K), (SL, K, L)):
            for a in range(k):     # transpositions (a, a+1) of the k+1 vertices
                def f(p, a=a, S=S, off=off, k=k):
                    v = S.index(tuple(p[off:off + k]))
                    w = a + 1 if v == a else a if v == a + 1 else v
                    q = list(p)
                    q[off:off + k] = S[w]
                    return tuple(q)
                gens.append(perm_from_map(pts, f))
        if K == L:
            gens.append(perm_from_map(pts, lambda p: tuple(p[K:]) + tuple(p[:K])))
        if K == 1:
            count = math.factorial(L + 1)
        if (K, L) == (2, 2):
            count = 108
    elif fam == "simplex":
        # all lattice points of M * Delta_D (the supports of degree-M forms in D+1
        # variables: A = 3 x Delta_2 is the plane cubics); the vertex symmetric group
        # acts by permuting the barycentric coordinates (x_1..x_D, M - sum x)
        M, D = int(parts[1]), int(parts[2])
        pts = [p for p in itertools.product(range(M + 1), repeat=D) if sum(p) <= M]

        def bary_swap(p, a):
            b = list(p) + [M - sum(p)]
            b[a], b[a + 1] = b[a + 1], b[a]
            return tuple(b[:D])
        for a in range(D):
            gens.append(perm_from_map(pts, lambda p, a=a: bary_swap(p, a)))
    elif fam == "cyclic":
        N, D = int(parts[1]), int(parts[2])
        pts = [tuple(t ** e for e in range(1, D + 1)) for t in range(N)]
    elif fam == "random":
        M, D, S = int(parts[1]), int(parts[2]), int(parts[3])
        rng = random.Random(S)
        s = set()
        while len(s) < M:
            s.add(tuple(rng.randint(-6, 6) for _ in range(D)))
        pts = sorted(s)
    else:
        raise SystemExit(f"unknown family {fam}")

    d, m = len(pts[0]), len(pts)
    for g in gens:
        if sorted(g) != list(range(m)):
            raise SystemExit(f"{name}: generator is not a permutation")
        if solve_affine(pts, [pts[g[i]] for i in range(m)]) is None:
            raise SystemExit(f"{name}: generator is not induced by an affine map")
    # orbits of the group generated by gens (union-find)
    parent = list(range(m))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for g in gens:
        for i in range(m):
            parent[find(i)] = find(g[i])
    orbits = {}
    for i in range(m):
        orbits.setdefault(find(i), []).append(i)
    meta = {"name": name, "family": fam, "d": d, "m": m, "n": m - d - 1,
            "vertex_count": count, "generators": gens,
            "orbits": sorted(orbits.values()), "transitive": len(orbits) == 1}
    return pts, meta


def main():
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    for name in sys.argv[2:]:
        pts, meta = make(name)
        with open(os.path.join(out, name + ".txt"), "w") as f:
            f.write(f"# {name}\n{meta['d']} {meta['m']}\n")
            for p in pts:
                f.write(" ".join(map(str, p)) + "\n")
        with open(os.path.join(out, name + ".json"), "w") as f:
            json.dump(meta, f)
        print(f"{name}: d={meta['d']} m={meta['m']} n={meta['n']} "
              f"vertices={meta['vertex_count']} generators={len(meta['generators'])} "
              f"orbits={len(meta['orbits'])}")


if __name__ == "__main__":
    main()
