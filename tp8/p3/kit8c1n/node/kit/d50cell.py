#!/usr/bin/env python3
# d50cell.py RUN_DIR (gpu02; DECODE round 36, 20.11., QUEUE D50; images ds41-dev-<after 33a33056>): per mb cell (marks.jsonl window) the
# leader's cumulative 'two-node pipeline: tail band so far (tp8 loop D46 / D50)' lines (printed at RADIANCE_PP_BGRATE_LINE_S beside
# the D32 line, with the plugin's tail copy) differenced over the lines inside the cell: decode lanes' steps judged, how many ran as
# tail band passes (= W(h, t - 1)'s decode at --pp-cut h,t), how many of those with no BG step in flight (pp_tband 4 / 4 + 1024 x N),
# steps kept W(h, t)'s for a sequence not held, clean steps kept by the load rule, and the switch value at the cell's last line.
# Prints D50CELL lines. Standard library only; reads the gz'd engine log, else docker logs of the running 'deepseek' container.
import gzip, glob, json, os, re, sys, datetime
d = sys.argv[1]
win = {}
for l in open(os.path.join(d, "marks.jsonl")):
    m = json.loads(l)
    if m.get("section") == "mb": win.setdefault(m["name"], {})[m["ev"]] = m["t"]
logs = sorted(glob.glob(os.path.join(d, "engine-deepseek-p*.log.gz")))
src = gzip.open(logs[-1], "rt", errors="replace") if logs else os.popen("docker logs -t deepseek 2>&1")
rx = re.compile(r"^(\S+)Z .*two-node pipeline: tail band (?:so far|over the run) \(tp8 loop D46 / D50\): (\d+) decode lanes' steps judged, "
                r"(\d+) ran as tail band passes \((\d+) with no BG step in flight\), (\d+) kept W\(h, t\)'s for a sequence not held, (\d+) "
                r"clean ones kept W\(h, t\)'s by the load rule; (\d+) lane steps ran as tail band passes in all; pp_tband (-?\d+)")
def ts(s): return datetime.datetime.fromisoformat(s[:26]).replace(tzinfo=datetime.timezone.utc).timestamp()
L = []
for l in src:
    m = rx.search(l)
    if m: L.append((ts(m.group(1)), [int(x) for x in m.groups()[1:]]))
print(f"TBAND LINES {len(L)}")
for name, w in sorted(win.items(), key=lambda x: x[1].get("start", 0)):
    a, b = w.get("start", 0), w.get("end", 0)
    inside = [x for x in L if a <= x[0] <= b]
    before = [x for x in L if x[0] < a]
    if not inside or not before:
        print(f"D50CELL {name}: too few lines (RADIANCE_PP_BGRATE_LINE_S=10 and a cell of >= 20 s)"); continue
    p, q = before[-1][1], inside[-1][1]
    dv = [q[i] - p[i] for i in range(6)]
    judged, band, clean, skip, low, alls = dv
    print(f"D50CELL {name} (pp_tband {q[6]}, {inside[-1][0] - before[-1][0]:.0f} s of lines): {judged} decode steps judged, {band} tail band passes "
          f"({100.0 * band / max(1, judged):.1f} %; {clean} with no BG step in flight), {skip} kept W(h, t)'s for a sequence not held "
          f"({100.0 * skip / max(1, judged):.1f} %), {low} clean steps kept by the load rule; {alls - band} BG / prompt tail band passes")
