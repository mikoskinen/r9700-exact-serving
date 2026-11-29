#!/usr/bin/env python3
# bgrread.py RUN_DIR (gpu02; DECODE round 25, 19.11. 16:30; images ds41-dev-9cbecc31 and later): per mb cell (marks.jsonl window) the leader's cumulative
# 'two-node pipeline: decode beside BG steps so far (tp8 loop D32)' lines (start with PPX RADIANCE_PP_BGRATE_LINE_S=10 for 10-s lines; default 60 s)
# differenced over the lines INSIDE the mb tool's measured window (as mrgread.py), else around the mark span: decode tok/s WITH a BG step in flight vs
# WITHOUT + ratio (= MERGE's line: lq187 BEST c32 0.456), gaps > 100 ms with BG in flight per BG step; and the M9 / D32 line (same period from image
# ds41-dev-<after 9cbecc31>, once a minute on 9cbecc31; cumulative): BG steps in segments, other tails between two segments, tails taken first (form 2),
# parts whole, rings, parts beside another's.
import gzip, glob, json, os, re, sys, datetime
d = sys.argv[1]
win = {}
for l in open(os.path.join(d, "marks.jsonl")):
    m = json.loads(l)
    if m.get("section") == "mb": win.setdefault(m["name"], {})[m["ev"]] = m["t"]
logs = sorted(glob.glob(os.path.join(d, "engine-deepseek-p*.log.gz")))
src = gzip.open(logs[-1], "rt", errors="replace") if logs else os.popen("docker logs -t deepseek 2>&1")
n = r"(-?[0-9.]+)"
rb = re.compile(r"^(\S+)Z .*decode beside BG steps[^(]*\(tp8 loop D32\): decode tokens with a BG step in flight " + n + r" in " + n + r" s = " + n +
                r" tok/s, without " + n + r" in " + n + r" s = " + n + r" tok/s, ratio " + n + r"; decode-commit gaps > 100 ms with a BG step in flight " + n +
                r" \(" + n + r" ms\), BG steps committed " + n + r" \(" + n + r" ms a BG step\); pp_lead_seg " + n)
rl = re.compile(r"^(\S+)Z .*two-node pipeline: " + n + r" BG steps ran their leader parts in " + n + r" segments, " + n + r" other lanes' tails while one was in "
                r"flight \(" + n + r" of them between two of its segments\), " + n + r" polls.*?pp_lead_seg " + n + r" now \(tp8 loop D32\): " + n +
                r" tails taken first while a BG step was in segments, " + n + r" BG steps ran their head whole and " + n + r" their tail whole with no decode "
                r"lane busy; " + n + r" boundary ring\(s\), " + n + r" BG parts began")
KB = ["tok_bg", "bg_s", "r_bg", "tok_no", "no_s", "r_no", "ratio", "stops", "stop_ms", "bgc", "ms_bgc", "pls"]
KL = ["steps", "parts", "tails", "between", "polls", "pls", "first", "whole_h", "whole_t", "rings", "beside"]
def ts(s): return datetime.datetime.fromisoformat(s[:26]).replace(tzinfo=datetime.timezone.utc).timestamp()
B, L = [], []
for l in src:
    m = rb.search(l)
    if m: v = dict(zip(KB, [float(x) for x in m.groups()[1:]])); v["t"] = ts(m.group(1)); B.append(v); continue
    m = rl.search(l)
    if m: v = dict(zip(KL, [float(x) for x in m.groups()[1:]])); v["t"] = ts(m.group(1)); L.append(v)
print("BGRATE LINES %d, M9/D32 LINES %d" % (len(B), len(L)))
def around(pts, t0, t1):
    a = [p for p in pts if p["t"] <= t0 + 0.5]; b = [p for p in pts if p["t"] >= t1 - 0.5]
    return (a[-1], b[0]) if a and b else (None, None)
for name, w in sorted(win.items(), key=lambda kv: kv[1].get("start", 0)):
    t0, t1 = w.get("start"), w.get("end"); src_w = "mark span"
    if t0 is None or t1 is None: continue
    m0, m1 = t0, t1
    try:
        w0 = json.load(open(os.path.join(d, "mb", name + "-st-w0.json")))["now_ms"] / 1000.0; w1 = json.load(open(os.path.join(d, "mb", name + "-st-w1.json")))["now_ms"] / 1000.0
        if abs(w0 - t0) < 600: t0, t1, src_w = w0, w1, "inside the measured window"
    except Exception: pass
    if src_w == "mark span": a, b = around(B, t0, t1)
    else:
        ins = [p for p in B if t0 <= p["t"] <= t1]
        a, b = (ins[0], ins[-1]) if len(ins) >= 2 else (None, None)
    if a is None: print("BGR %s: too few lines (start with RADIANCE_PP_BGRATE_LINE_S=10)" % name)
    else:
        D = {k: b[k] - a[k] for k in KB}
        r1 = D["tok_bg"] / D["bg_s"] if D["bg_s"] > 0 else 0.0; r0 = D["tok_no"] / D["no_s"] if D["no_s"] > 0 else 0.0
        print("BGR %s (pp_lead_seg %d..%d, %.0f s of lines %s): with BG in flight %.0f tok in %.1f s = %.1f tok/s, without %.0f in %.1f s = %.1f tok/s, "
              "ratio %.3f; gaps > 100 ms with BG %d (%.0f ms) over %d BG steps = %.1f ms a BG step" % (name, a["pls"], b["pls"], b["t"] - a["t"], src_w,
              D["tok_bg"], D["bg_s"], r1, D["tok_no"], D["no_s"], r0, r1 / r0 if r0 else 0.0, D["stops"], D["stop_ms"], D["bgc"],
              D["stop_ms"] / D["bgc"] if D["bgc"] else 0.0))
    if src_w == "mark span": a, b = around(L, t0, t1)
    else:
        ins = [p for p in L if t0 <= p["t"] <= t1]
        a, b = (ins[0], ins[-1]) if len(ins) >= 2 else around(L, m0, m1)
    if a is not None:
        D = {k: b[k] - a[k] for k in KL}
        print("LSP %s (%.0f s of lines): %d BG steps in %d segments, %d other tails in flight (%d between two segments), %d taken first "
              "(form 2), %d heads / %d tails whole with no decode lane busy, %d ring(s), %d parts began beside another BG step's" % (name, b["t"] - a["t"],
              D["steps"], D["parts"], D["tails"], D["between"], D["first"], D["whole_h"], D["whole_t"], b["rings"], D["beside"]))
