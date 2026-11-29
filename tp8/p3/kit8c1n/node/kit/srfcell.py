#!/usr/bin/env python3
"""srfcell.py OUTDIR DEPTHS [MODE] (tp8 loop P44, PREFILL round 36; distinct texts PREFILL round 53, COORDINATOR 21:39 21.11.) -- concurrent
cold prompts on the DS41 server (:8090, DS41_URL), for fn4 sched_srf's A/B: N distinct deepq-style prompts (deepq.py's filler, task and
3.95 chars / token), 64 tokens each, greedy, thinking off.
TEXTS: the filler is ONE stdlib corpus built exactly as ds41_tests.text_chars builds deepq's (files SRC[1200:] + SRC, each with its
'# === name ===' header); prompt k of depth D = the corpus' chars [k x 400000, k x 400000 + D x 3.95). So prompt 0 IS deepq's cold prompt
of that depth (= the cold cell's text vs ov1; asserted: == text_chars(D x 3.95, 1200)), and prompts 1.. are disjoint stretches of it.
(Before round 53 the offset 1200 + k x 400000 went to text_chars as a FILE index: past the end of every stdlib (gpu02: 624 files), so
every prompt k started at file 0 = the same text / a prefix of it.) Before any request the cell asserts: every prompt's text has its own
md5 and no two share more than their fixed first line + 16 chars (a shared prefix would be a prefix-cache hit between them). A prompt
of more than 101,265 tokens (400,000 chars) reaches into the next prompt's text (inside it, not its prefix: no hit); srfrun.sh uses <= 64k.
DEPTHS: comma list, one prompt each, e.g. 16000,16000 or 16000,16000,16000,16000 or 16000,8000.
MODE together (default): all sent at once in list order, 10 ms apart; alone: one after another (each prompt's lone text = the reference);
plan: no request -- build the texts, run the asserts, print one 'SRFPLAN {json}' line (per prompt: start char, chars, text md5).
Run the kit's prefix-cache reset before each cell (a cached prompt is not cold). Writes OUTDIR/p<k>-<depth>.txt (+ .json) and prints one
'SRFCELL {json}' line: per prompt TTFT (client, s), prompt / cached tokens, md5 of its answer (md5) and of its prompt text (pmd5); the
mean / max TTFT and the wall. Compare texts: together-at-sched_srf-2 vs alone = IDENTICAL expected (each prompt runs its lone chunk
plan); sched_srf 0 together may differ from alone (the prompts' chunks interleave off their lone plans: sched_test
srf_2_prompts_over_the_lanes_*). SRF_TESTS_PY = another ds41_tests.py (host checks only)."""
import hashlib, importlib.util, json, os, sys, threading, time
spec = importlib.util.spec_from_file_location("t", os.environ.get("SRF_TESTS_PY") or os.path.expanduser("~/gpu/ds41/ds41_tests.py"))
t = importlib.util.module_from_spec(spec); spec.loader.exec_module(t)
out = sys.argv[1]
depths = [int(x) for x in sys.argv[2].split(",") if x]
mode = sys.argv[3] if len(sys.argv) > 3 else "together"
if mode not in ("together", "alone", "plan"):
    sys.exit("srfcell: MODE is together, alone or plan, not %r" % mode)
CPT, OFF, STEP = 3.95, 1200, 400000
HEAD = "# deepq fixed prompt v1\n"
task = ("\n\nYou have read the source files above. Write a long, detailed technical review of this code: explain what "
        "the main modules do, how they depend on each other, which functions are the most complex and why, and "
        "propose concrete refactorings with example code.")


def corpus(need):
    """text_chars(need, OFF)'s parts, as many as need chars take: its first n chars ARE text_chars(n, OFF) for every n <= need."""
    parts, k = [], 0
    for f in t.SRC[OFF:] + t.SRC:
        try:
            s = open(f, encoding="utf-8").read()
        except Exception:
            continue
        parts.append(f"\n# === {os.path.basename(f)} ===\n" + s); k += len(s)
        if k >= need:
            break
    return "".join(parts)


nch = [int(d * CPT) for d in depths]
need = max(k * STEP + n for k, n in enumerate(nch)) if depths else 0
C = corpus(need)
if len(C) < need:
    sys.exit("srfcell: the stdlib corpus has %d chars, prompt %d of this cell needs %d (%d files)" % (len(C), len(depths) - 1, need, len(t.SRC)))
bodies = [C[k * STEP:k * STEP + n] for k, n in enumerate(nch)]
pmd5 = [hashlib.md5((HEAD + b + task).encode()).hexdigest()[:8] for b in bodies]
if bodies and bodies[0] != t.text_chars(nch[0], offset=OFF):
    sys.exit("srfcell: prompt 0 is not deepq's cold prompt of depth %d (text_chars(%d, %d))" % (depths[0], nch[0], OFF))
if len(set(pmd5)) != len(pmd5):
    sys.exit("srfcell: prompt texts not distinct: md5s %s" % pmd5)
SHARE = 16   # chars of filler two prompts may share at their start (with the fixed first line ~14 tokens: less than one KV block)


def common(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


shared = max([common(bodies[i], bodies[j]) for i in range(len(bodies)) for j in range(i + 1, len(bodies))] or [0])
if shared > SHARE:
    sys.exit("srfcell: two prompts share their first %d chars of filler (> %d: a prefix-cache hit between them)" % (shared, SHARE))
if mode == "plan":
    print("SRFPLAN " + json.dumps(dict(depths=depths, files=len(t.SRC), corpus_chars=len(C), shared_chars=shared, prompts=[
        dict(k=k, depth=d, start=k * STEP, chars=n, pmd5=pmd5[k]) for k, (d, n) in enumerate(zip(depths, nch))])), flush=True)
    sys.exit(0)
os.makedirs(out, exist_ok=True)
t.MODEL = t.model_id()
res = [None] * len(depths)


def one(k, depth):
    msgs = [{"role": "user", "content": HEAD + bodies[k] + task}]
    t0 = time.time()
    r = t.chat({"messages": msgs, "max_tokens": 64, "temperature": 0.0, "reasoning_effort": "none", "ignore_eos": True},
               timeout=600)
    u = r.get("usage") or {}
    text = (r.get("content") or "") + ("\n[reasoning]\n" + r["reasoning"] if r.get("reasoning") else "")
    f = os.path.join(out, "p%d-%d.txt" % (k, depth))
    open(f, "w").write(text)
    info = dict(k=k, depth=depth, status=r.get("status"), prompt_tokens=u.get("prompt_tokens"), cached=t.cached(u),
                ttft=round(r.get("ttft") or 0, 3), sent=round(t0, 3), done=round(time.time(), 3), tokens=u.get("completion_tokens"),
                md5=hashlib.md5(text.encode()).hexdigest()[:8], pmd5=pmd5[k], err=r.get("raw_err"))
    json.dump(info, open(f + ".json", "w"))
    res[k] = info


w0 = time.time()
if mode == "alone":
    for k, d in enumerate(depths):
        one(k, d)
else:
    th = []
    for k, d in enumerate(depths):
        x = threading.Thread(target=one, args=(k, d))
        x.start()
        th.append(x)
        time.sleep(0.010)
    for x in th:
        x.join()
wall = time.time() - w0
ok = all(r and r.get("status") == 200 for r in res)
tt = [r["ttft"] for r in res if r]
s = dict(mode=mode, depths=depths, ok=ok, wall=round(wall, 3), ttft_mean=round(sum(tt) / max(1, len(tt)), 3),
         ttft_max=round(max(tt) if tt else 0, 3), prompts=res)
json.dump(s, open(os.path.join(out, "srfcell.json"), "w"))
print("SRFCELL " + json.dumps(s), flush=True)
sys.exit(0 if ok else 1)
