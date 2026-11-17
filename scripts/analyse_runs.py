#!/usr/bin/env python3
"""Exact checks of sample_run output that need no enumeration of Sigma(A).

For one instance, given its configs.py metadata (NAME.json) and one or more
chains (each a sample_run JSON line plus its GKZ samples CSV):

  * symmetry z-tests: for every generator g and coordinate i with g(i) != i,
    the series phi_i - phi_g(i) has mean exactly 0 (the uniform measure on
    Sigma(A) is invariant under the coordinate permutation induced by g);
  * exact centroid, when the symmetry group is transitive on A: every
    coordinate of the centroid equals sum(phi)/m = (d+1) V_norm / m;
  * multi-chain PSRF (Gelman-Rubin, split chains) per GKZ coordinate.

z = (mean) / MCSE. The MCSE of each series is sd / sqrt(ESS), with the ESS from
its autocorrelation function truncated by Geyer's initial monotone sequence
(Geyer 1992). Batch means with sqrt(N) batches were used first and are WRONG
for slowly mixing chains: when a batch spans only a few autocorrelation times
the MCSE is underestimated and |z| inflated (seen: 5x5 grid, ~960 steps per
effective sample). Chains are pooled by averaging the chain means. The tests are NECESSARY conditions for
uniformity, not sufficient ones (EXPERIMENTS_PLAN.md, E2).

  * with --truth TRUTH.json (scripts/ground_truth.py, small n): the exact
    centroid coordinate by coordinate, and the exact mass of random halfspaces
    through the centroid.

Usage: analyse_runs.py META.json RUN.json [RUN.json ...] [--truth TRUTH.json]
       (each RUN.json names its samples CSV)
Prints one JSON object.
"""

import json
import math
import sys

import numpy as np


def batch_means(x):
    """(mean, MCSE) of a 1-D series by batch means with ~sqrt(N) batches."""
    n = len(x)
    b = max(1, int(math.sqrt(n)))
    k = n // b
    if k < 2:
        return float(np.mean(x)), float("nan")
    means = x[:k * b].reshape(k, b).mean(axis=1)
    return float(x.mean()), float(means.std(ddof=1) / math.sqrt(k))


def geyer_ess(x):
    """ESS of a 1-D series: autocorrelations by FFT, summed in pairs
    Gamma_k = rho_2k + rho_2k+1 while positive, made monotone (Geyer 1992)."""
    n = len(x)
    if n < 8:
        return float(n)
    y = x - x.mean()
    var = float(y @ y) / n
    if var <= 0:
        return float(n)
    f = np.fft.rfft(y, 2 * n)
    acov = np.fft.irfft(f * np.conj(f))[:n] / n
    rho = acov / acov[0]
    tau = -1.0
    prev = float("inf")
    for k in range(0, n - 1, 2):
        g = rho[k] + rho[k + 1]
        if g <= 0:
            break
        g = min(g, prev)
        prev = g
        tau += 2 * g
    tau = max(tau, 1.0 / n)
    return n / tau


def mcse(x):
    """(mean, MCSE) of a 1-D series, MCSE = sd / sqrt(ESS)."""
    n = len(x)
    if n < 8:
        return float(np.mean(x)), float("nan")
    return float(x.mean()), float(x.std(ddof=1) / math.sqrt(geyer_ess(x)))


def pooled_z(series_per_chain, exact=0.0):
    ms, ses = [], []
    for x in series_per_chain:
        mu, se = mcse(x)
        ms.append(mu)
        ses.append(se)
    k = len(ms)
    mu = sum(ms) / k
    se = math.sqrt(sum(s * s for s in ses)) / k
    return (mu - exact) / se if se > 0 else float("nan"), mu, se


def split_psrf(chains):
    """Gelman-Rubin R-hat on split chains; chains: list of 1-D arrays."""
    halves = []
    for c in chains:
        h = len(c) // 2
        if h < 2:
            return float("nan")
        halves += [c[:h], c[h:2 * h]]
    n = min(len(h) for h in halves)
    H = np.array([h[:n] for h in halves])
    W = H.var(axis=1, ddof=1).mean()
    B = n * H.mean(axis=1).var(ddof=1)
    if W <= 0:
        return float("nan")
    var = (n - 1) / n * W + B / n
    return float(math.sqrt(var / W))


def main():
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    args = sys.argv[1:]
    truth = None
    if "--truth" in args:
        k = args.index("--truth")
        truth = json.load(open(args[k + 1]))
        del args[k:k + 2]
    meta = json.load(open(args[0]))
    runs = [json.loads(open(p).read().strip().splitlines()[-1]) for p in args[1:]]
    data = [np.loadtxt(r["out"], delimiter=",", skiprows=1, ndmin=2) for r in runs]
    m = meta["m"]

    zs = []
    tests = []
    seen = set()
    for g in meta["generators"]:
        for i in range(m):
            j = g[i]
            if j == i or (min(i, j), max(i, j)) in seen:
                continue
            seen.add((min(i, j), max(i, j)))
            z, mu, se = pooled_z([X[:, i] - X[:, j] for X in data])
            zs.append(z)
            tests.append({"type": "pair", "i": i, "j": j, "z": z})
    v_norm = runs[0]["v_norm"]
    d = meta["d"]
    if meta["transitive"]:
        exact = (d + 1) * v_norm / m
        for i in range(m):
            z, mu, se = pooled_z([X[:, i] for X in data], exact)
            zs.append(z)
            tests.append({"type": "centroid", "i": i, "z": z})

    if truth is not None:
        for i, c in enumerate(truth["centroid"]):
            z, mu, se = pooled_z([X[:, i] for X in data], c)
            zs.append(z)
            tests.append({"type": "truth_centroid", "i": i, "z": z})
        for h in truth["halfspaces"]:
            cvec = np.array(h["c"])
            z, mu, se = pooled_z([((X @ cvec) <= h["t"]).astype(float) for X in data],
                                 h["fraction"])
            zs.append(z)
            tests.append({"type": "truth_halfspace", "z": z})

    finite = [abs(z) for z in zs if math.isfinite(z)]
    ntest = len(finite)
    # two-sided Bonferroni threshold at family-wise level 0.05
    from statistics import NormalDist
    thr = NormalDist().inv_cdf(1 - 0.025 / max(1, ntest)) if ntest else float("nan")
    psrf = [split_psrf([X[:, i] for X in data]) for i in range(m)] if len(data) > 1 else []
    out = {
        "instance": meta["name"], "n": meta["n"], "chains": len(data),
        "samples_per_chain": [len(X) for X in data],
        "tests": ntest, "max_abs_z": max(finite) if finite else None,
        "bonferroni_threshold": thr,
        "pass": (max(finite) <= thr) if finite else None,
        "frac_abs_z_gt_2": (sum(1 for a in finite if a > 2) / ntest) if ntest else None,
        "psrf_max": max(psrf) if psrf else None,
        "transitive": meta["transitive"],
    }
    print(json.dumps(out))


if __name__ == "__main__":
    main()
