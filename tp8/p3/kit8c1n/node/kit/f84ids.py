#!/usr/bin/env python3
# f84ids.py RUN D53DIR [URL] (tp8 loop F84, DECODE round 72): which d53pcell requests were preempted, and where each recompute resumed.
# Reads the leader's 'request N preempted by recompute (tp8 loop F84): prompt P tokens [16 ids], O output tokens, C rows computed ...' and
# 're-admitted after preemption (tp8 loop F84): ... resumes at R ...' lines (start env RADIANCE_SCHED_PREEMPT_LOG=1 on the leader, image
# ds41-dev-<tip> of DECODE READY 22.11. round 72 or a tag that folds it) from RUN/engine-deepseek-p*.log.gz (else `docker logs deepseek`),
# and maps each engine request id to the d53pcell request index rNN by its prompt's first token ids (POST URL/tokenize of D53DIR/prompts.jsonl,
# the server must be up). Prints F84ID lines: rNN, engine id, output tokens at the preemption, rows computed, the resume row(s).
# Standard library only.
import glob, gzip, json, os, re, sys, urllib.request
run, d53 = sys.argv[1], sys.argv[2]
url = sys.argv[3] if len(sys.argv) > 3 else os.environ.get("DS41_URL", "http://127.0.0.1:8090")
logs = sorted(glob.glob(os.path.join(run, "engine-deepseek-p*.log.gz")))
src = gzip.open(logs[-1], "rt", errors="replace") if logs else os.popen("docker logs deepseek 2>&1")
rp = re.compile(r"^(\S+) .*request (\d+) preempted by recompute \(tp8 loop F84\): prompt (\d+) tokens \[([\d ]*)\], (\d+) output tokens, "
                r"(\d+) rows computed \((\w+ ?\w*)\)")
ra = re.compile(r"^(\S+) .*request (\d+) re-admitted after preemption \(tp8 loop F84\): prompt \+\+ output (\d+) rows \((\d+) output\), its "
                r"hit (-?\d+) attention rows \(snapshot (-?\d+)\), resumes at (-?\d+)(.*)")
pre, adm, heads = [], [], {}
for l in src:
    m = rp.search(l)
    if m:
        pre.append(m.groups()); heads[m.group(2)] = [int(x) for x in m.group(4).split()]
        continue
    m = ra.search(l)
    if m: adm.append(m.groups())
prompts = [json.loads(x)["prompt"] for x in open(os.path.join(d53, "prompts.jsonl"))]
def tok(text):
    rq = urllib.request.Request(url + "/tokenize", data=json.dumps({"content": text}).encode(), headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(rq, timeout=120).read()).get("tokens") or []
name = {}
want = set(heads)
for i, p in enumerate(prompts):
    if not want: break
    t = tok(p)[:12]
    for rid in list(want):
        h = heads[rid]
        if any(h[o:o + len(t)] == t for o in range(0, 3)):
            name[rid] = "r%02d" % i; want.discard(rid)
print("F84 LINES: %d preemptions, %d re-admissions, %d of %d preempted requests named" % (len(pre), len(adm), len(name), len(heads)))
for g in pre:
    print("F84ID preempt %s = engine request %s at %s: %s output tokens, %s rows computed (%s)" % (name.get(g[1], "r??"), g[1], g[0], g[4], g[5], g[6]))
for g in adm:
    print("F84ID resume  %s = engine request %s at %s: %s rows (%s output), hit %s (snapshot %s), resumes at %s%s -> %d rows re-prefilled" % (
        name.get(g[1], "r??"), g[1], g[0], g[2], g[3], g[4], g[5], g[6], g[7].split(";")[0], int(g[2]) - int(g[6])))
