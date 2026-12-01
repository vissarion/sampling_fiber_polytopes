#!/usr/bin/env python3
"""Crossover figure: time to enumerate Sigma(A) with TOPCOM vs time to sample it.

Usage: plot_crossover.py RUNS_DIR OUT.pdf [--csv OUT.csv]

Two panels (N-gons, collinear points); x = n = dim Sigma(A), y = time (log).
  TOPCOM   measured (runs/ladder/*.topcom.json, 1 h cap), then projected as
           count x (seconds per triangulation at the largest instance solved), a lower
           bound since that cost grows with n; failed runs (timeout / out of memory,
           runs/e7c) are drawn at the time they stopped, as lower bounds.
  sampler  median over chains of start-up + tuning + walk time to an ESS of 1000
           (ESS diagnostics excluded), ball walk, no rounding; chains that stopped on
           the time cap are left out. Sources: runs/xover, runs/e7w (ball), runs/flagship,
           with runs/flagship_v2 replacing the flagship chain of the same name and seed.
All runs on the desktop (bench PC), one chain per core.
"""
import argparse
import csv
import glob
import json
import math
import os
import statistics as st

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TOPCOM_C, SAMPLER_C = "#f47230", "#257de0"     # categorical slots 2 and 1 (validated)
INK, INK2, GRID = "#1f1f1f", "#5c5c5c", "#e6e6e6"


def load(path):
    try:
        return json.loads(open(path).read().strip().splitlines()[-1])
    except Exception:
        return None


def catalan(k):
    return math.comb(2 * k, k) // (k + 1)


FAMILIES = {
    "ngon": {"title": "$N$-gons", "n": lambda N: N - 3, "count": lambda N: catalan(N - 2),
             "label": lambda N: f"{N}-gon", "proj_max": 50},
    "collinear": {"title": "$N$ collinear points", "n": lambda N: N - 2, "count": lambda N: 2 ** (N - 2),
                  "label": lambda N: f"{N} points", "proj_max": 50},
}


def sampler_times(runs):
    chains = {}
    for sub, pat in (("xover", "*.json"), ("e7w", "*.ball.*.json"), ("flagship", "*.json"),
                     ("flagship_v2", "*.json")):
        for f in glob.glob(os.path.join(runs, sub, pat)):
            j = load(f)
            if not j or j.get("stop") != "ess":
                continue
            base = os.path.basename(f)[:-5]
            name = base.split(".")[0]
            seed = base.split(".")[-1]
            t = sum(j.get(k) or 0 for k in ("boot_seconds", "tune_seconds", "round_seconds",
                                            "walk_seconds"))
            chains[(name, seed)] = t          # flagship_v2 is read last: it replaces
    out = {}
    for (name, _), t in chains.items():
        out.setdefault(name, []).append(t)
    return out


def topcom_times(runs):
    """Ladder runs (1 h cap) and the 12 h / 18 GB runs of runs/e7c, which replace them.
    Of the 1 h timeouts only the smallest per family is kept: larger ones say nothing new."""
    res = {}
    for sub in ("ladder", "e7c"):
        for f in glob.glob(os.path.join(runs, sub, "*.topcom.json")):
            j = load(f)
            if j:
                j["long"] = sub == "e7c"
                res[os.path.basename(f).split(".")[0]] = j
    keep = {}
    for fam in FAMILIES:
        fails = sorted(int(k.split("-")[1]) for k, j in res.items()
                       if k.startswith(fam + "-") and j.get("status") != "ok" and not j["long"])
        for k, j in res.items():
            if k.startswith(fam + "-") and (j.get("status") == "ok" or j["long"]
                                            or int(k.split("-")[1]) == (fails or [0])[0]):
                keep[k] = j
    return keep


YTICKS = [(1, "1 s"), (60, "1 min"), (3600, "1 h"), (86400, "1 day"), (3.156e7, "1 yr"),
          (3.156e10, r"$10^3$ yr"), (3.156e13, r"$10^6$ yr"), (3.156e16, r"$10^9$ yr"),
          (3.156e19, r"$10^{12}$ yr"), (3.156e22, r"$10^{15}$ yr")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs")
    ap.add_argument("out")
    ap.add_argument("--csv")
    a = ap.parse_args()
    samp = sampler_times(a.runs)
    topc = topcom_times(a.runs)
    rows = []

    plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.edgecolor": INK2,
                         "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                         "axes.linewidth": 0.6, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.55), sharey=True)
    for ax, (fam, F) in zip(axes, FAMILIES.items()):
        # TOPCOM measured / failed
        solved, failed = [], []
        for name, j in topc.items():
            if not name.startswith(fam + "-"):
                continue
            N = int(name.split("-")[1])
            if j.get("status") == "ok":
                solved.append((F["n"](N), j["seconds"], N, j["count"]))
            else:
                failed.append((F["n"](N), j["seconds"], N, j.get("status")))
        solved.sort()
        failed.sort()
        xs = [r[0] for r in solved]
        ax.plot(xs, [r[1] for r in solved], "-", color=TOPCOM_C, lw=2, marker="s", ms=4.5,
                mec="white", mew=0.8, zorder=3)
        if failed:
            ax.plot([r[0] for r in failed], [r[1] for r in failed], "x", color=TOPCOM_C, ms=6,
                    mew=1.5, zorder=3)
        for r in solved:
            rows.append({"family": fam, "N": r[2], "n": r[0], "series": "TOPCOM measured",
                         "seconds": r[1], "count": r[3]})
        for r in failed:
            rows.append({"family": fam, "N": r[2], "n": r[0], "series": f"TOPCOM {r[3]}",
                         "seconds": r[1], "count": ""})
        # TOPCOM projected from the largest solved instance
        nl, tl, Nl, cl = solved[-1]
        per = tl / cl
        Ns = list(range(Nl, F["proj_max"] + 1))
        proj = [(F["n"](N), F["count"](N) * per) for N in Ns]
        ax.plot([p[0] for p in proj], [p[1] for p in proj], "--", color=TOPCOM_C, lw=1.5, zorder=2)
        for N, p in zip(Ns[1:], proj[1:]):
            rows.append({"family": fam, "N": N, "n": p[0], "series": "TOPCOM projected",
                         "seconds": p[1], "count": F["count"](N)})
        # sampler
        pts = []
        for name, ts in samp.items():
            if name.startswith(fam + "-"):
                N = int(name.split("-")[1])
                pts.append((F["n"](N), st.median(ts), min(ts), max(ts), len(ts), N))
        pts.sort()
        ax.vlines([p[0] for p in pts], [p[2] for p in pts], [p[3] for p in pts], color=SAMPLER_C,
                  lw=1, zorder=3)
        ax.plot([p[0] for p in pts], [p[1] for p in pts], "-", color=SAMPLER_C, lw=2, marker="o",
                ms=4.5, mec="white", mew=0.8, zorder=4)
        for p in pts:
            rows.append({"family": fam, "N": p[5], "n": p[0], "series": "sampler median",
                         "seconds": p[1], "count": p[4]})
        tcurve = {r[0]: r[1] for r in solved}
        tcurve.update({p[0]: p[1] for p in proj})
        # crossover: smallest n from which the sampler median stays below the TOPCOM curve
        cmp = [p for p in pts if p[0] in tcurve]
        cross = next((p for i, p in enumerate(cmp)
                      if all(q[1] < tcurve[q[0]] for q in cmp[i:])), None)
        if cross:
            ax.axvline(cross[0], color=INK2, lw=0.6, ls=":", zorder=1)
            ax.text(cross[0] + 0.8, 3e15, f"sampler faster\nfrom $n={cross[0]}$", color=INK2,
                    fontsize=7, va="center")
        # direct labels
        ax.text(proj[-1][0], proj[-1][1] * 3, "TOPCOM (projected)", color=INK, fontsize=7,
                ha="right", va="bottom")
        ax.text(pts[-1][0], pts[-1][2] / 4, "sampler", color=INK, fontsize=7, ha="right", va="top")
        ax.set_yscale("log")
        ax.set_ylim(1e-2, 1e24)
        ax.set_yticks([t for t, _ in YTICKS])
        ax.set_yticklabels([l for _, l in YTICKS])
        ax.minorticks_off()
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.set_xlabel(r"$n=\dim\Sigma(A)$")
        ax.set_title(F["title"], fontsize=8, color=INK, loc="left")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=TOPCOM_C, lw=2, marker="s", ms=4.5, mec="white",
                      label="TOPCOM, measured"),
               Line2D([], [], color=TOPCOM_C, lw=1.5, ls="--", label="TOPCOM, projected"),
               Line2D([], [], color=TOPCOM_C, lw=0, marker="x", ms=6, mew=1.5,
                      label="TOPCOM, stopped (time or memory)"),
               Line2D([], [], color=SAMPLER_C, lw=2, marker="o", ms=4.5, mec="white",
                      label="sampler, ESS 1000 (median, range)")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=7,
               bbox_to_anchor=(0.5, -0.02), handlelength=2.2)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(a.out, bbox_inches="tight")
    if a.csv:
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["family", "N", "n", "series", "seconds", "count"])
            w.writeheader()
            w.writerows(rows)
    fams = tuple(f + "-" for f in FAMILIES)
    for name in sorted((s for s in samp if s.startswith(fams)),
                       key=lambda s: (s.split("-")[0], int(s.split("-")[1]))):
        ts = samp[name]
        print(f"{name:14s} chains {len(ts)}  median {st.median(ts) / 3600:8.3f} h"
              f"  range {min(ts):.0f}-{max(ts):.0f} s")


if __name__ == "__main__":
    main()
