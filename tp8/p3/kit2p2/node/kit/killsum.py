#!/usr/bin/env python3
# killsum.py REQS.jsonl KILL_EPOCH: the kill test's verdict from killload.py's rows (tp8 S4 hardware)
import json, sys

kt = float(sys.argv[2])
try:
    rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip() and l.strip() != "null"]
except Exception as e:
    print("kill test requests: unreadable (%s)" % e)
    sys.exit(0)
ends = [r["end"] - kt for r in rows if r.get("end")]
lasts = [r["last"] - kt for r in rows if r.get("last")]
ok = len(rows) == 4 and all(r.get("how") != "done" for r in rows) and ends and max(ends) <= 3.0
print("kill test requests: %d, each ended %s s after the kill (last chunk %s s), how %s, chunks %s -> %s" % (
    len(rows), [round(e, 2) for e in ends], [round(e, 2) for e in lasts], json.dumps([r.get("how") for r in rows]),
    [r.get("chunks") for r in rows], "PASS (every request ended within 3 s)" if ok else "FAIL (bound 3 s)"))
