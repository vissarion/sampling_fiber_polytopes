#!/usr/bin/env python3
"""E1 table: correctness against exact ground truth (EXPERIMENTS_PLAN.md, E1).

Usage: summarise_e1.py DIR
  DIR/cfg/NAME.json, DIR/cfg/NAME.truth.json      (configs.py, ground_truth.py)
  DIR/runs/NAME.WALK.SEED.json and .csv            (sample_run)
For every (instance, walk) with at least one chain, runs analyse_runs.py with
--truth and prints one row: chains, samples, min ESS, tests, max |z|, the
Bonferroni threshold, PASS/FAIL, PSRF, and the share of |z| > 2.
"""

import glob
import json
import os
import subprocess
import sys

here = os.path.dirname(os.path.abspath(__file__))


def main():
    d = sys.argv[1]
    rows = []
    groups = {}
    for p in sorted(glob.glob(os.path.join(d, "runs", "*.json"))):
        name, walk, seed = os.path.basename(p)[:-5].rsplit(".", 2)
        try:
            j = json.loads(open(p).read().strip().splitlines()[-1])
        except (ValueError, IndexError):
            continue
        groups.setdefault((name, walk), []).append((p, j))
    print(f"{'instance':16s} {'walk':5s} {'n':>2s} {'ch':>2s} {'samples':>8s} {'ESSmin':>7s} "
          f"{'tests':>5s} {'max|z|':>7s} {'thr':>5s} {'verdict':7s} {'PSRF':>5s} {'%|z|>2':>6s} "
          f"{'cap':>4s} {'amb':>4s}")
    allpass = True
    for (name, walk), runs in sorted(groups.items()):
        meta = os.path.join(d, "cfg", name + ".json")
        truth = os.path.join(d, "cfg", name + ".truth.json")
        cmd = [sys.executable, os.path.join(here, "analyse_runs.py"), meta] + [p for p, _ in runs]
        if os.path.exists(truth):
            cmd += ["--truth", truth]
        r = json.loads(subprocess.run(cmd, capture_output=True, text=True, check=True).stdout)
        ess = min(j["ess_min"] for _, j in runs)
        cap = sum(j["fw_cap_hits"] for _, j in runs)
        amb = sum(j["fw_ambiguous"] for _, j in runs)
        ok = bool(r["pass"])
        allpass &= ok
        print(f"{name:16s} {walk:5s} {r['n']:2d} {r['chains']:2d} {sum(r['samples_per_chain']):8d} "
              f"{ess:7.0f} {r['tests']:5d} {r['max_abs_z']:7.2f} {r['bonferroni_threshold']:5.2f} "
              f"{'PASS' if ok else 'FAIL':7s} {r['psrf_max'] or float('nan'):5.3f} "
              f"{100 * r['frac_abs_z_gt_2']:5.1f}% {cap:4.0f} {amb:4.0f}")
    print("ALL PASS" if allpass else "FAILURES")


if __name__ == "__main__":
    main()
