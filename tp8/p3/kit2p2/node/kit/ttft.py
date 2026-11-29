import json, sys, glob, os
for d in sys.argv[1:]:
    for f in sorted(glob.glob(os.path.join(d, "mb", "*-reqs.jsonl"))):
        t = sorted(r["ttft"] for r in (json.loads(l) for l in open(f) if l.strip()) if r.get("ev") == "done" and r.get("ttft") is not None)
        if not t: continue
        q = lambda p: t[min(len(t) - 1, int(p * (len(t) - 1) + 0.5))]
        print("%s %s: n %d TTFT p50 %.2f p90 %.2f max %.2f" % (os.path.basename(d), os.path.basename(f)[:-11], len(t), q(0.5), q(0.9), t[-1]))
