#!/usr/bin/env python3
"""Exact ground truth for small secondary polytopes (EXPERIMENTS_PLAN.md, E1).

TOPCOM lists the regular triangulations of A; their GKZ vectors (un-normalized
volumes, as the oracle returns them) are the vertices of Sigma(A). In an
orthonormal chart of the affine hull, the vertex hull gives:
  * the n-dimensional volume and the centroid of Sigma(A) (reported in GKZ
    coordinates, so it does not depend on the chart);
  * the exact mass fraction of K random halfspaces through the centroid.

Usage: ground_truth.py CONFIG.txt [--topcom DIR] [--halfspaces K] [--seed S]
Prints one JSON object. Needs numpy and scipy (qhull); n up to about 7.
"""

import argparse
import json
import math
import os
import re
import subprocess

import numpy as np
from scipy.spatial import ConvexHull, Delaunay, HalfspaceIntersection


def read_config(path):
    rows = []
    for line in open(path):
        line = line.split("#")[0].strip()
        if line:
            rows.append([int(x) for x in line.split()])
    d, m = rows[0]
    return d, rows[1:1 + m]


def regular_triangulations(topcom, pts):
    inp = "[" + ",".join("[" + ",".join(map(str, p + [1])) + "]" for p in pts) + "]\n"
    out = subprocess.run([os.path.join(topcom, "points2triangs"), "--regular"], input=inp,
                         capture_output=True, text=True, check=True).stdout
    triangs = []
    for line in out.splitlines():
        mm = re.search(r":=\s*\[?\{(\{.*\})\}\]?;", line)
        if mm:
            triangs.append([tuple(int(x) for x in s.split(","))
                            for s in re.findall(r"\{([0-9,]+)\}", mm.group(1))])
    return triangs


def gkz(pts, simplices):
    phi = np.zeros(len(pts))
    for s in simplices:
        M = np.array([pts[i] + [1] for i in s], dtype=float)
        v = round(abs(np.linalg.det(M)))
        for i in s:
            phi[i] += v
    return phi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--topcom", default=os.path.expanduser(
        "~/workspace/geomscale/sampling_fiber_polytopes/topcom/src"))
    ap.add_argument("--halfspaces", type=int, default=10)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--volume-only", action="store_true",
                    help="volume from one convex hull (qhull); no centroid, no halfspaces")
    a = ap.parse_args()

    d, pts = read_config(a.config)
    m, n = len(pts), len(pts) - d - 1
    V = np.array([gkz(pts, T) for T in regular_triangulations(a.topcom, pts)])
    V = np.unique(V, axis=0)

    # orthonormal chart of the affine hull: x = x0 + U y
    Mrow = np.vstack([np.ones(m), np.array(pts, dtype=float).T])
    _, _, Vt = np.linalg.svd(Mrow)
    U = Vt[d + 1:].T                      # m x n, orthonormal basis of ker(Mrow)
    x0 = V.mean(axis=0)
    Y = (V - x0) @ U                      # vertices in the chart, n-dim

    if a.volume_only and n >= 2:
        print(json.dumps({"config": a.config, "d": d, "m": m, "n": n,
                          "vertices": int(len(V)), "volume_chart": ConvexHull(Y).volume}))
        return
    if n == 1:
        lo, hi = Y.min(), Y.max()
        vol, cy = hi - lo, np.array([(lo + hi) / 2])
    else:
        tri = Delaunay(Y)
        vol, acc = 0.0, np.zeros(n)
        for s in tri.simplices:
            P = Y[s]
            v = abs(np.linalg.det(P[1:] - P[0])) / math.factorial(n)
            vol += v
            acc += v * P.mean(axis=0)
        cy = acc / vol
    centroid = x0 + U @ cy

    rng = np.random.default_rng(a.seed)
    halfspaces = []
    if n >= 2:
        hull = ConvexHull(Y)
        for _ in range(a.halfspaces):
            c = rng.normal(size=n)
            c /= np.linalg.norm(c)
            t = float(c @ cy)
            # {y : c.y <= t} intersected with the hull
            hs = np.vstack([hull.equations, np.append(c, -t)])
            inner = cy - 1e-3 * c * np.ptp(Y)
            sub = HalfspaceIntersection(hs, inner)
            # QJ (joggle): the intersection points of a cut are often nearly
            # degenerate and plain qhull can fail with a "wide merge" error; the
            # joggle changes the volume at the 1e-11 level only
            frac = ConvexHull(sub.intersections, qhull_options="QJ").volume / hull.volume
            # report the direction in GKZ coordinates: c_amb = U c, threshold on x
            c_amb = U @ c
            halfspaces.append({"c": c_amb.tolist(), "t": float(c_amb @ centroid),
                               "fraction": frac})
    print(json.dumps({"config": a.config, "d": d, "m": m, "n": n,
                      "vertices": int(len(V)), "volume_chart": vol,
                      "centroid": centroid.tolist(), "halfspaces": halfspaces}))


if __name__ == "__main__":
    main()
