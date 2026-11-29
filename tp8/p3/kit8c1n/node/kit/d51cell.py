#!/usr/bin/env python3
# d51cell.py RUN_DIR (gpu02; DECODE round 37, 20.11., QUEUE D51; images ds41-dev-ba22d22e and later): d50cell.py's companion for fn4 pp_tband 5 --
# per mb cell (marks.jsonl window) the leader's cumulative 'two-node pipeline: the tail band by the measured bound so far (fn4 pp_tband 5, tp8
# loop D51)' lines (printed at RADIANCE_PP_BGRATE_LINE_S beside D50's line once a step was judged under 5) differenced over the lines inside the
# cell: decode steps judged by the bound, banded (the follower busier: layer t - 1 on the leader), kept on the follower (the leader busier), fell
# back to 3's rule (no fresh load report), load reports in the cell, and the mean recent working of both cards over the judged steps.
# Prints D51CELL lines. Standard library only; reads the gz'd engine log, else docker logs of the running 'deepseek' container.
import gzip, glob, json, os, re, sys, datetime
d = sys.argv[1]
win = {}
for l in open(os.path.join(d, "marks.jsonl")):
    m = json.loads(l)
    if m.get("section") == "mb": win.setdefault(m["name"], {})[m["ev"]] = m["t"]
logs = sorted(glob.glob(os.path.join(d, "engine-deepseek-p*.log.gz")))
src = gzip.open(logs[-1], "rt", errors="replace") if logs else os.popen("docker logs -t deepseek 2>&1")
rx = re.compile(r"^(\S+)Z .*two-node pipeline: the tail band by the measured bound (?:so far|over the run) \(fn4 pp_tband 5, tp8 loop D51\): "
                r"(\d+) decode lanes' steps judged by it, (\d+) banded \(the follower busier\), (\d+) kept the band layer on the follower "
                r"\(the leader busier\), (\d+) fell back to 3's rule \(no fresh load report\); mean recent card working leader ([\d.]+) % / "
                r"follower ([\d.]+) % over (\d+) ms windows, hysteresis (\d+) permille; (\d+) load reports came")
def ts(s): return datetime.datetime.fromisoformat(s[:26]).replace(tzinfo=datetime.timezone.utc).timestamp()
L = []
for l in src:
    m = rx.search(l)
    if m:
        g = m.groups()
        n = int(g[1])
        # cumulative sums of the means (mean x judged) so a cell's mean is a difference
        L.append((ts(g[0]), [n, int(g[2]), int(g[3]), int(g[4]), float(g[5]) * n, float(g[6]) * n, int(g[9])], int(g[7]), int(g[8])))
print(f"D51 LINES {len(L)}")
for name, w in sorted(win.items(), key=lambda x: x[1].get("start", 0)):
    a, b = w.get("start", 0), w.get("end", 0)
    inside = [x for x in L if a <= x[0] <= b]
    before = [x for x in L if x[0] < a]
    if not inside:
        print(f"D51CELL {name}: no line inside the cell (pp_tband 5 not set, or RADIANCE_PP_BGRATE_LINE_S unset)"); continue
    p = before[-1][1] if before else [0] * 7
    q = inside[-1][1]
    n, band, keep, fb, ls, fs, rep = [q[i] - p[i] for i in range(7)]
    print(f"D51CELL {name} ({inside[-1][2]} ms windows, h {inside[-1][3]} permille): {n} decode steps judged by the bound, {band} banded "
          f"({100.0 * band / max(1, n):.1f} %), {keep} kept on the follower, {fb} fell back to 3's rule; mean recent working leader "
          f"{ls / max(1, n):.1f} % / follower {fs / max(1, n):.1f} %; {rep} load reports{'' if before else ' (no line before the cell: since the start)'}")
