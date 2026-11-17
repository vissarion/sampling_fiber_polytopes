#!/usr/bin/env python3
"""Tables for E0 (oracle cost), E4 (ablations) and E5 (theorem parameters).

Usage: summarise_e0e4e5.py DIR
  DIR/e0.jsonl or DIR/e0/oracle_timing.json   scripts/oracle_timing.py
  DIR/e5/NAME.json          sample_run ... L=1 samples=1 burn=0 (bootstrap only)
  DIR/e4/INST.VARIANT.json  sample_run, one variant per file
Missing parts are skipped.

E5 also prints the a-priori lattice bound. GKZ vectors are integral and their
differences lie in the lattice Z^m cap ker[1; A], whose covolume is >= 1 (its Gram
determinant is a positive integer). A lattice simplex therefore has volume >= 1/n!,
each facet has (n-1)-volume <= D^(n-1)/(n-1)! (Hadamard; D = longest edge <= 2R),
so every altitude is >= 1/D^(n-1) and
    rho_simp >= rho_lat = 1 / ((n+1) (2R)^(n-1)).
"""

import glob
import json
import math
import os
import sys


def last_json(p):
    return json.loads(open(p).read().strip().splitlines()[-1])


def e0(d):
    p = next((q for q in (os.path.join(d, "e0.jsonl"), os.path.join(d, "e0", "oracle_timing.json"))
              if os.path.exists(q)), None)
    if p is None:
        return
    rows = [json.loads(line) for line in open(p) if line.strip()]
    print("E0  oracle cost (ms per call); slope = log-log exponent in m over the row")
    by = {}
    for r in rows:
        by.setdefault(r["d"], []).append(r)
    for dd, rs in sorted(by.items()):
        rs.sort(key=lambda r: r["m"])
        a, b = rs[0], rs[-1]
        slope = math.log(b["ms_per_call"] / a["ms_per_call"]) / math.log(b["m"] / a["m"])
        cells = "  ".join(f"m={r['m']}:{r['ms_per_call']:.3g}" for r in rs)
        print(f"  d={dd}  {cells}   slope {slope:.2f}")


def e5(d):
    ps = glob.glob(os.path.join(d, "e5", "*.json"))
    if not ps:
        return
    print("E5  theorem parameters (natural logs)")
    print(f"  {'instance':15s} {'n':>3s} {'rho_simp':>9s} {'R':>9s} {'log R/rho':>9s} "
          f"{'log R/rho_lat':>13s} {'boot calls':>10s} {'boot s':>7s}")
    rows = []
    for p in ps:
        j = last_json(p)
        n, R = j["n"], j["R_lemma"]
        lat = math.log(R) + math.log(n + 1) + (n - 1) * math.log(2 * R)
        rows.append((n, os.path.basename(p)[:-5], j["rho_simp"], R, j["log_R_over_rho"], lat,
                     j["boot_calls"], j["boot_seconds"]))
    for n, name, rho, R, lr, lat, bc, bs in sorted(rows):
        print(f"  {name:15s} {n:3d} {rho:9.3g} {R:9.3g} {lr:9.2f} {lat:13.1f} {bc:10d} {bs:7.3f}")


def e4(d):
    ps = sorted(glob.glob(os.path.join(d, "e4", "*.json")))
    if not ps:
        return
    print("E4  ablations (same wall-clock budget per variant)")
    print(f"  {'instance':15s} {'variant':11s} {'steps':>9s} {'acc':>5s} {'calls/step':>10s} "
          f"{'iters/q':>7s} {'caps':>7s} {'ESSmin':>7s} {'ESS/s':>7s} {'ESS/kcall':>9s} "
          f"{'oracle%':>7s} {'xdefault':>8s}")
    rows = {}
    for p in ps:
        inst, var = os.path.basename(p)[:-5].rsplit(".", 1)
        rows.setdefault(inst, {})[var] = last_json(p)
    order = ["default", "nowarm", "nolazy", "frankwolfe", "cdhr", "rdhr"]
    for inst, vs in sorted(rows.items()):
        base = vs.get("default", {}).get("ess_min_per_sec")
        for var in order + sorted(set(vs) - set(order)):
            if var not in vs:
                continue
            j = vs[var]
            c = j["walk_oracle_calls"]
            ekc = f"{1000 * j['ess_min'] / c:9.1f}" if c else f"{'inf':>9s}"
            hr = j["walk"] in ("cdhr", "rdhr")
            acc = "  -  " if hr else f"{j['acceptance']:5.3f}"
            rel = f"{j['ess_min_per_sec'] / base:8.3f}" if base else f"{'':8s}"
            orac = 100 * j["walk_oracle_seconds"] / max(1e-12, j["walk_seconds"])
            print(f"  {inst:15s} {var:11s} {j['steps']:9d} {acc} {j['calls_per_step']:10.3f} "
                  f"{j['fw_iters'] / max(1, j['fw_queries']):7.1f} {j['fw_cap_hits']:7d} "
                  f"{j['ess_min']:7.0f} {j['ess_min_per_sec']:7.2f} {ekc} {orac:6.1f}% {rel}")


def main():
    d = sys.argv[1]
    e0(d)
    e5(d)
    e4(d)


if __name__ == "__main__":
    main()
