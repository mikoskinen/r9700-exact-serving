#!/usr/bin/env python3
# mrgread.py RUN_DIR (gpu02; TEST side 19.11. 15:05, TESTQUEUE 22m / MERGE READY 14:35 + 14:50): per mb cell (marks.jsonl window), the leader's
# cumulative 'two-node pipeline: merge so far (fn4 pp_merge=N, tp8 MERGE)' lines (RADIANCE_PP_MERGE_LINE_S=10) differenced between the last line at or
# before the cell's start and the first line at or after its end: merges / drains (ms) / splits, merged s of wall s, merged / split lane steps (tokens,
# rows), decode tok/s WITH a BG step in flight vs WITHOUT + ratio, gaps > 100 ms with BG in flight (ms a BG step), requests moved in / out.
import gzip, glob, json, os, re, sys, datetime
d = sys.argv[1]
win = {}
for l in open(os.path.join(d, "marks.jsonl")):
    m = json.loads(l)
    if m.get("section") == "mb": win.setdefault(m["name"], {})[m["ev"]] = m["t"]
logs = sorted(glob.glob(os.path.join(d, "engine-deepseek-p*.log.gz")))
src = gzip.open(logs[-1], "rt", errors="replace") if logs else os.popen("docker logs -t deepseek 2>&1")
num = r"(-?[0-9.]+)"
rx = re.compile(r"^(\S+)Z .*merge[^(]*\(fn4 pp_merge=(\d+), tp8 MERGE\): " + num + r" merges \(" + num + r" drains, " + num + r" ms\), " + num +
                r" splits, merged " + num + r" s of " + num + r" s; decode lane steps merged " + num + r" \(" + num + r" tokens, " + num + r" rows\) / split " +
                num + r" \(" + num + r" tokens, " + num + r" rows\); decode tokens with a BG step in flight " + num + r" in " + num + r" s = " + num +
                r" tok/s, without " + num + r" in " + num + r" s = " + num + r" tok/s, ratio " + num + r"; decode-commit gaps > 100 ms with a BG step in flight " +
                num + r" \(" + num + r" ms\), BG steps committed " + num + r".*?requests moved in " + num + r" / out " + num)
K = ["merges", "drains", "drain_ms", "splits", "merged_s", "wall_s", "st_m", "tok_m", "rows_m", "st_s", "tok_s", "rows_s", "tok_bg", "bg_s", "r_bg",
     "tok_no", "no_s", "r_no", "ratio", "stops", "stop_ms", "bgc", "mv_in", "mv_out"]
pts = []
for l in src:
    m = rx.search(l)
    if not m: continue
    t = datetime.datetime.fromisoformat(m.group(1)[:26]).replace(tzinfo=datetime.timezone.utc).timestamp()
    v = dict(zip(K, [float(x) for x in m.groups()[2:]])); v["pm"] = int(m.group(2)); v["t"] = t; pts.append(v)
print("MERGELINES %d" % len(pts))
for name, w in sorted(win.items(), key=lambda kv: kv[1].get("start", 0)):
    t0, t1 = w.get("start"), w.get("end"); src_w = "mark span"
    try:   # the mb tool's measured window (its /stats snapshots' now_ms): the lines INSIDE it, so every second counted is under the cell's load
        w0 = json.load(open(os.path.join(d, "mb", name + "-st-w0.json")))["now_ms"] / 1000.0; w1 = json.load(open(os.path.join(d, "mb", name + "-st-w1.json")))["now_ms"] / 1000.0
        if abs(w0 - t0) < 600: t0, t1, src_w = w0, w1, "inside the measured window"
    except Exception: pass
    if t0 is None or t1 is None: continue
    if src_w == "mark span":
        a = [p for p in pts if p["t"] <= t0 + 0.5]; b = [p for p in pts if p["t"] >= t1 - 0.5]
        if not a or not b: print("MRG %s: no lines around the window" % name); continue
        a, b = a[-1], b[0]
    else:
        ins = [p for p in pts if t0 <= p["t"] <= t1]
        if len(ins) < 2: print("MRG %s: < 2 lines inside the window" % name); continue
        a, b = ins[0], ins[-1]
    D = {k: b[k] - a[k] for k in K if k not in ("r_bg", "r_no", "ratio")}
    rb = D["tok_bg"] / D["bg_s"] if D["bg_s"] > 0 else 0.0; rn = D["tok_no"] / D["no_s"] if D["no_s"] > 0 else 0.0
    print("MRG %s (pp_merge %d..%d, %.0f s of lines %s): with BG in flight %.0f tok in %.1f s = %.1f tok/s, without %.0f in %.1f s = %.1f tok/s, ratio %.3f; "
          "gaps > 100 ms with BG %d (%.0f ms) over %d BG steps = %.1f ms a BG step; merges %d (drains %d, %.0f ms) splits %d, merged %.1f s of %.1f; "
          "lane steps merged %d (%.0f tok, %.0f rows) / split %d (%.0f tok, %.0f rows); moved in %d / out %d" % (
          name, a["pm"], b["pm"], b["t"] - a["t"], src_w, D["tok_bg"], D["bg_s"], rb, D["tok_no"], D["no_s"], rn, rb / rn if rn else 0.0,
          D["stops"], D["stop_ms"], D["bgc"], D["stop_ms"] / D["bgc"] if D["bgc"] else 0.0, D["merges"], D["drains"], D["drain_ms"], D["splits"],
          D["merged_s"], D["wall_s"], D["st_m"], D["tok_m"], D["rows_m"], D["st_s"], D["tok_s"], D["rows_s"], D["mv_in"], D["mv_out"]))
