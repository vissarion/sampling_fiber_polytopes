#!/usr/bin/env python3
"""Enumeration baselines: how long TOPCOM and respol take to list Sigma(A)'s vertices.

Usage: enumerate_baseline.py TOOL CONFIG.txt [--timeout SEC] [--mem-gb GB]
                              [--topcom DIR] [--respol EXE]
  TOOL = topcom   TOPCOM points2ntriangs --regular (counts regular triangulations)
         respol   res_enum_d -v 0 -s (enumerates the vertices of Sigma(A))

Runs the tool under a time limit and an address-space limit, measures wall time
and peak RSS (from getrusage of the child), and prints one JSON line:
  {"tool", "config", "status": ok|timeout|oom|error, "count", "seconds", "peak_rss_mb"}
"""

import argparse
import json
import os
import resource
import subprocess
import tempfile
import time


def read_config(path):
    rows = []
    for line in open(path):
        line = line.split("#")[0].strip()
        if line:
            rows.append([int(x) for x in line.split()])
    d, m = rows[0]
    return d, rows[1:1 + m]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tool", choices=["topcom", "respol"])
    ap.add_argument("config")
    ap.add_argument("--timeout", type=float, default=3600)
    ap.add_argument("--mem-gb", type=float, default=32)
    ap.add_argument("--topcom", default=os.path.expanduser(
        "~/workspace/geomscale/sampling_fiber_polytopes/topcom/src"))
    ap.add_argument("--respol", default=os.path.expanduser(
        "~/workspace/geomscale/sampling_fiber_polytopes/respol/build_gs/res_enum_d"))
    a = ap.parse_args()

    d, pts = read_config(a.config)
    m = len(pts)
    if a.tool == "topcom":
        cmd = [os.path.join(a.topcom, "points2ntriangs"), "--regular"]
        inp = "[" + ",".join("[" + ",".join(map(str, p + [1])) + "]" for p in pts) + "]\n"
    else:
        cmd = [a.respol, "-v", "0", "-s"]
        inp = (f"{d}\n{m} | {' '.join(map(str, range(m)))}\n["
               + ",".join("[" + ",".join(map(str, p)) + "]" for p in pts) + "]\n")

    limit = int(a.mem_gb * 1024 ** 3)

    def set_limits():
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
        # respol's enumeration recurses over the cells of its n-dimensional
        # triangulation (CC_iterator in the vendored Triangulation package); with
        # the default 8 MB stack it segfaults from n ~ 9-12 (14 collinear
        # points). An unlimited stack lets it run to completion or to the limits.
        try:
            resource.setrlimit(resource.RLIMIT_STACK,
                               (resource.RLIM_INFINITY, resource.RLIM_INFINITY))
        except (ValueError, OSError):
            pass

    status, count = "ok", None
    t0 = time.monotonic()
    with tempfile.TemporaryDirectory() as cwd:   # res_enum_d writes files in cwd
        try:
            p = subprocess.run(cmd, input=inp, capture_output=True, text=True, cwd=cwd,
                               timeout=a.timeout, preexec_fn=set_limits)
            out = p.stdout.split()
            if p.returncode != 0:
                status = "oom" if ("bad_alloc" in p.stderr or p.returncode in (-6, -9, 134, 137)) \
                    else "error"
            elif out:
                count = int(out[-1])
            else:
                status = "error"
        except subprocess.TimeoutExpired:
            status = "timeout"
    secs = time.monotonic() - t0
    rss_kb = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    print(json.dumps({"tool": a.tool, "config": a.config, "status": status, "count": count,
                      "seconds": round(secs, 3), "peak_rss_mb": round(rss_kb / 1024, 1),
                      "timeout": a.timeout, "mem_gb": a.mem_gb}))


if __name__ == "__main__":
    main()
