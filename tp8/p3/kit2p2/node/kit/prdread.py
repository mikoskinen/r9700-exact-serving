#!/usr/bin/env python3
"""prdread.py LOG [LOG...] (tp8 loop P57, PREFILL round 66) -- lever PRD's leader lines from one start's engine log (.log or .log.gz):
one line a request (engine id): preemptions while it had output ('kept'), the output tokens at each, its finished replays (steps, steps with
the card's own verify not the known tokens, seconds since the preemption), and the F84 log's re-admission hit (RADIANCE_SCHED_PREEMPT_LOG=1)
beside its prompt length -- then the totals: kept, done, kept - done (re-preempted while replaying), refused, card disagreements.
Pass reading for the d53 cell: disagreements 0 (greedy: the replay rows reproduce the unpreempted run's) and every hit <= its prompt."""
import gzip
import re
import sys
from collections import defaultdict

KEPT = re.compile(r"lever PRD: request (\d+) preempted at (\d+) output tokens \((\d+) of (\d+) positions computed(, again while replaying)?\): "
                  r"its prompt of (\d+)")
DONE = re.compile(r"lever PRD: request (\d+) replayed (\d+) output tokens in decode form: (\d+) steps, (\d+) of them with the card's own "
                  r"verify not the known tokens, ([0-9.]+) s")
REFU = re.compile(r"lever PRD: request (\d+) preempted at (\d+) output tokens recomputes in prefill form \(([^)]*)\)")
READM = re.compile(r"request (\d+) re-admitted after preemption \(tp8 loop F84\): prompt \+\+ output (\d+) rows \((\d+) output\), its hit (\d+) "
                   r"attention rows")
PRE = re.compile(r"request (\d+) preempted by recompute \(tp8 loop F84\): prompt (\d+) tokens")


def lines(path):
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt", errors="replace") as f:
        for ln in f:
            yield ln


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    R = defaultdict(lambda: {"kept": [], "again": 0, "done": [], "refused": [], "hits": [], "prompt": 0})
    start = False
    for p in sys.argv[1:]:
        for ln in lines(p):
            if "RADIANCE_SCHED_PREEMPT_REPLAY=1 (tp8 loop P57" in ln:
                start = True
            m = KEPT.search(ln)
            if m:
                r = R[m.group(1)]
                r["kept"].append(int(m.group(2)))
                r["again"] += 1 if m.group(5) else 0
                r["prompt"] = int(m.group(6))
                continue
            m = DONE.search(ln)
            if m:
                R[m.group(1)]["done"].append((int(m.group(2)), int(m.group(3)), int(m.group(4)), float(m.group(5))))
                continue
            m = REFU.search(ln)
            if m:
                R[m.group(1)]["refused"].append(m.group(3))
                continue
            m = PRE.search(ln)
            if m:
                R[m.group(1)]["prompt"] = int(m.group(2))
                continue
            m = READM.search(ln)
            if m:
                R[m.group(1)]["hits"].append(int(m.group(4)))
    print("PRDREAD start line (lever PRD on): %s" % ("yes" if start else "NO"))
    tk = td = ta = tr = tdiff = 0
    over = 0
    for rid in sorted(R, key=lambda x: int(x)):
        r = R[rid]
        if not (r["kept"] or r["done"] or r["refused"] or r["hits"]):
            continue
        k, d = len(r["kept"]), len(r["done"])
        diff = sum(x[2] for x in r["done"])
        steps = sum(x[1] for x in r["done"])
        toks = sum(x[0] for x in r["done"])
        hi = max(r["hits"]) if r["hits"] else -1
        if r["prompt"] and hi > r["prompt"]:
            over += 1
        tk += k
        td += d
        ta += r["again"]
        tr += len(r["refused"])
        tdiff += diff
        print("PRDREQ %s: prompt %d, kept %d at output %s (%d again while replaying), replays done %d (%d tokens in %d steps = %.2f a step, "
              "card disagreements %d, %s s), refused %d, re-admission hits %s%s" % (
                  rid, r["prompt"], k, r["kept"], r["again"], d, toks, steps, toks / steps if steps else 0.0, diff,
                  "/".join("%.1f" % x[3] for x in r["done"]) or "-", len(r["refused"]), r["hits"] or "-",
                  "  HIT PAST THE PROMPT" if r["prompt"] and hi > r["prompt"] else ""))
    print("PRDSUM kept %d, done %d, kept - done %d (re-preempted while replaying: %d lines), refused %d, card disagreements %d, "
          "re-admission hits past the prompt %d" % (tk, td, tk - td, ta, tr, tdiff, over))
    return 0


if __name__ == "__main__":
    sys.exit(main())
