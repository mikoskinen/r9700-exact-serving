#!/usr/bin/env python3
"""p30t-f65.py RUNDIR [SWX] (19.11.2026, tp8 loop PREFILL round 22; P30t = F65's one-start bisection) -- for every arm of the SWX file
(default kit/swx-p30t.txt) that ran a1 and loadid32, compare the arm's loadid32 answers with THAT ARM's own a1 answers (the kit's
cmpid compares every arm with ONE reference, the start's first a1, and an arm with another twin mask answers other text by design:
rule B). One line an arm: IDENTICAL n / 20, the differing probes with the first differing character and the first 60 characters of
both. F65's class is the arm whose loadid32 differs from its own a1 (garbage from token 0 in lq172); tw0 = the plain int8 shared
expert alone. Reads RUNDIR/id/a1-<arm>.jsonl and RUNDIR/id/loadid32-<arm>.jsonl only."""
import json
import os
import sys


def load(p):
    out = {}
    with open(p) as f:
        for line in f:
            line = line.strip()
            if line:
                r = json.loads(line)
                out[r["i"]] = r.get("text") or ""
    return out


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    rd = sys.argv[1]
    swx = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "swx-p30t.txt")
    arms = []
    with open(swx) as f:
        for line in f:
            p = line.split(None, 2)
            if len(p) >= 2 and "a1" in p[1].split(",") and "loadid32" in p[1].split(","):
                arms.append((p[0], p[2].strip() if len(p) > 2 else ""))
    for lb, js in arms:
        a, b = os.path.join(rd, "id", "a1-%s.jsonl" % lb), os.path.join(rd, "id", "loadid32-%s.jsonl" % lb)
        if not (os.path.exists(a) and os.path.exists(b)):
            print("P30T-F65 %s: not run (%s%s missing)" % (lb, "" if os.path.exists(a) else os.path.basename(a) + " ",
                                                          "" if os.path.exists(b) else os.path.basename(b)))
            continue
        ra, rb = load(a), load(b)
        same, diff = 0, []
        for i in sorted(ra):
            if i not in rb:
                diff.append((i, -1, ra[i][:60], "<missing>"))
            elif ra[i] == rb[i]:
                same += 1
            else:
                k = next((j for j, (x, y) in enumerate(zip(ra[i], rb[i])) if x != y), min(len(ra[i]), len(rb[i])))
                diff.append((i, k, ra[i][:60], rb[i][:60]))
        print("P30T-F65 %s %s: loadid32 vs its own a1 IDENTICAL %d / %d%s" % (lb, js, same, len(ra),
              "" if not diff else "; DIFFERENT " + ", ".join("p%d@%d" % (i, k) for i, k, _, _ in diff)))
        for i, k, x, y in diff:
            print("    p%d char %d: a1 %r | loadid32 %r" % (i, k, x, y))
    return 0


if __name__ == "__main__":
    sys.exit(main())
