#!/usr/bin/env python3
# d68cell.py RUN [--local LEADER_LOG_GZ FOLLOWER_LOG_GZ MARKS] (workstation; DECODE round 55, 21.11., QUEUE D68 / D68b): per mb cell of
# tp8loop/RUN, the node-idle parts BY KIND AND SEQUENCES (image ds41-dev-497f8890 or later with RADIANCE_PP_NODE_IDLE=2 and
# RADIANCE_PP_NODE_IDLE_PARTS=1 on both nodes; RADIANCE_PP_NODE_IDLE_S=10 so a cell holds whole windows): every 'node parts by
# kind and sequences' window line inside the cell, both nodes (leader log on gpu02, follower log on gpu03 over ssh, read-only),
# combined per (stretch, kind, phase, sequences) -- parts summed, p50 as the parts-weighted mean of the windows' p50s -- then for
# each kind of the clean stretch's decode-only parts the p50 by sequences and the least-squares slope in ms a sequence (keys with
# >= 10 parts). What it names (QUEUE D68): the leader's head = trunk [0, h), tail = trunk [t, n) + logits + sampler, drafter +
# step end; the follower's pass = trunk [h, t). Prints D68CELL lines.
import json, re, subprocess, sys, datetime, gzip, collections

R = "gpu/ds41/exl3-test/runs/xdsm/tp8loop"
args = sys.argv[1:]
run = args[0] if args else "?"
local = "--local" in args
sh = lambda h, c: subprocess.run(["ssh", h, c], capture_output=True, text=True).stdout


def read_text(host, path):
    if local:
        op = gzip.open if path.endswith(".gz") else open
        with op(path, "rt", errors="replace") as f:
            return f.read()
    return sh(host, f"zcat {path} 2>/dev/null || cat {path}")


if local:
    i = args.index("--local")
    lead_f, fol_f, marks_f = args[i + 1], args[i + 2], args[i + 3]
else:
    lead_f = f"{R}/{run}/engine-deepseek-p1.log.gz"
    fol_f = f"{R}/{run}-f/engine-deepseek-fol-p1.log.gz"
    marks_f = f"{R}/{run}/marks.jsonl"

cells = {}
for l in read_text("gpu02", marks_f).splitlines():
    if not l.strip():
        continue
    m = json.loads(l)
    if m.get("section") == "mb":
        cells.setdefault(m["name"], {})[m["ev"]] = m["t"]

head_rx = re.compile(r"^(\S+?)Z? I two-node pipeline, (leader|follower) node parts by kind and sequences \(RADIANCE_PP_NODE_IDLE_PARTS=1, "
                     r"tp8 loop D68\): rank 0's card over the last (minute|\d+ s), (with|without) a BG step in flight \(\d+ parts; [^)]*\): (.*)$")
key_rx = re.compile(r"(?:^|; )([a-z][a-z +(),]*?) ([DPM]) (\d+) seq: p50 ([\d.]+) ms \(p25 ([\d.]+), p75 ([\d.]+); (\d+) parts, ([\d.]+) rows\)")


def windows(host, path):
    out = []
    for l in read_text(host, path).splitlines():
        if "node parts by kind and sequences" not in l:
            continue
        m = head_rx.match(l)
        if not m:
            continue
        try:
            t1 = datetime.datetime.fromisoformat(m.group(1)[:26]).replace(tzinfo=datetime.timezone.utc).timestamp()
        except ValueError:
            continue
        per = 60.0 if m.group(3) == "minute" else float(m.group(3).split()[0])
        bg = m.group(4) == "with"
        keys = []
        for k in key_rx.finditer(m.group(5)):
            keys.append((k.group(1), k.group(2), int(k.group(3)), float(k.group(4)), int(k.group(7)), float(k.group(8))))
        out.append((t1 - per, t1, bg, keys))
    return out


def combine(ws):
    acc = collections.defaultdict(lambda: [0, 0.0, 0.0])   # (bg, kind, phase, seq) -> parts, sum p50 x parts, sum rows x parts
    for _, _, bg, keys in ws:
        for kind, ph, ns, p50, n, rows in keys:
            a = acc[(bg, kind, ph, ns)]
            a[0] += n
            a[1] += p50 * n
            a[2] += rows * n
    return acc


def slope(pts):
    if len(pts) < 2:
        return None
    sw = sum(w for _, _, w in pts)
    mx = sum(x * w for x, _, w in pts) / sw
    my = sum(y * w for _, y, w in pts) / sw
    sxx = sum(w * (x - mx) ** 2 for x, _, w in pts)
    return None if sxx <= 0 else sum(w * (x - mx) * (y - my) for x, y, w in pts) / sxx


L = windows("gpu02", lead_f)
F = windows("gpu03", fol_f)
for name, w in sorted(cells.items(), key=lambda x: x[1].get("start", 0)):
    a, b = w.get("start", 0), w.get("end", 0)
    for node, ws in (("leader", L), ("follower", F)):
        inside = [x for x in ws if x[0] >= a - 0.5 and x[1] <= b + 0.5]
        if not inside:
            print(f"D68CELL {run} {name} {node}: no parts window inside the cell")
            continue
        acc = combine(inside)
        for bg in (False, True):
            kinds = sorted({k[1] for k in acc if k[0] == bg and k[2] == "D"})
            for kind in kinds:
                pts = sorted((k[3], v[1] / v[0], v[0], v[2] / v[0]) for k, v in acc.items()
                             if k[0] == bg and k[1] == kind and k[2] == "D" and v[0] >= 10)
                if not pts:
                    continue
                s = slope([(ns, p, n) for ns, p, n, _ in pts])
                by = ", ".join(f"{ns} seq {p:.2f} ms ({n}, {r:.0f} rows)" for ns, p, n, r in pts)
                print(f"D68CELL {run} {name} {node} {'BG' if bg else 'clean'} {kind} D ({len(inside)} windows): {by}"
                      + (f"; slope {s:+.3f} ms a sequence" if s is not None else ""))
