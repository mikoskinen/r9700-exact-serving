#!/usr/bin/env python3
# pfops.py LOG(.gz) [LOG2(.gz) ...] (tp8 loop PREFILL round 37, 20.11.2026, QUEUE P42 step 2 / P43): the RADIANCE_DS41_PF_OPS=1 lines
# ("PF layers (RADIANCE_DS41_PF_LAYERS, tp8 loop P42), leader|follower rank 0: prompt of N rows, ops (RADIANCE_DS41_PF_OPS): ...") of each
# log as tables, one block a prompt: a row a layer, a column a group, then the by-group total --
#   body  = every chunk but the last two, ms a 1k rows;   last2 = the last two chunks, ms "a/b".
# Columns: rows = the rows the layer ran after lever PSK's cut (the last two chunks only: fit a cut layer's ms = F + r x rows per group),
# rx = the layer's crossing receive (the wait for X1 / X2 + its copy in), in = the layer before its first group, e Engram block,
# n attention input collapse + norm + mix (+ DSpark tap), q attention input linears / norms / rope / window-key store, c compressor
# chain + stores (kv sources), i indexer (score / candidates / top-k), a attention + output projections, r attention all-reduce + FFN
# input, f MoE (router, experts, shared arm, gather, all-reduce), o layer end (a crossing's send, the next layer's post / norm).
# Optional env LAYERS=a-b limits the rows printed (the totals stay over every layer). Optional env FIT="20 24 28 32 36" (the layers to keep out
# of the fit: the split / candidate layer and the reindex layers; default that list): after each last-two table, per group and for
# the whole layer, a least-squares fit ms = F + r x rows over the cut layers of each chunk (a / b) with >= 2 rows counts and rows > 0
# -- the per-pass fixed part F (ms a layer-pass) and the per-row part r (us a row-layer) by op group.
import gzip, os, re, sys

COLS = ["rows", "rx", "in", "e", "n", "q", "c", "i", "a", "r", "f", "o"]
PAT = re.compile(r"PF layers \(RADIANCE_DS41_PF_LAYERS, tp8 loop P42\), (leader|follower|one process) rank 0: prompt of (\d+) rows, "
                 r"ops \(RADIANCE_DS41_PF_OPS\): (body .*?|the last two chunks \S+ / \S+), ms (?:a 1k rows )?by layer.*?: (.*)$")

# the short prompts' summary (BG newcomers in a decode cell): every 128 prompts under PF_LAYERS' rows
PAT2 = re.compile(r"PF layers \(RADIANCE_DS41_PF_LAYERS, tp8 loop P42\), (leader|follower|one process) rank 0: (\d+) prompts under (\d+) rows, "
                  r"ops \(RADIANCE_DS41_PF_OPS\): ms a 1k rows by layer: (.*)$")

def opn(p):
    return gzip.open(p, "rt", errors="replace") if p.endswith(".gz") else open(p, errors="replace")

def parse(s):
    lay, _, tot = s.partition("; by group:")
    rows = {}
    for l, body in re.findall(r"(\d+) \[([^\]]*)\]", lay):
        toks = body.split()
        rows[int(l)] = {toks[i]: toks[i + 1] for i in range(0, len(toks) - 1, 2)}
    t = {k: v for k, v in re.findall(r"(\w+) ([\d./]+)", tot)}
    return rows, t

def main():
    sel = None
    if os.environ.get("LAYERS"):
        a, _, b = os.environ["LAYERS"].partition("-")
        sel = range(int(a), int(b or a) + 1)
    for path in sys.argv[1:]:
        for line in opn(path):
            m = PAT.search(line)
            if not m:
                m2 = PAT2.search(line)
                if not m2:
                    continue
                node, n, what, rest = m2.group(1), int(m2.group(3)), "summary of %s short prompts" % m2.group(2), m2.group(4)
            else:
                node, n, what, rest = m.group(1), int(m.group(2)), m.group(3), m.group(4)
            rows, tot = parse(rest)
            w = 13 if what.startswith("the last") else 7
            print("== %s, %s %d rows, %s (%s)" % (node, "prompts under" if what.startswith("summary") else "prompt of", n, what,
                                                 "ms a/b" if w > 7 else "ms a 1k rows"))
            print("  layer " + "".join("%*s" % (w, c) for c in COLS) + "%*s" % (w, "sum"))
            for l in sorted(rows):
                if sel and l not in sel:
                    continue
                r = rows[l]
                def tot_of(vals):
                    if w > 7:
                        a = sum(float(v.split("/")[0]) for v in vals)
                        b = sum(float(v.split("/")[1]) for v in vals)
                        return "%.2f/%.2f" % (a, b)
                    return "%.2f" % sum(float(v) for v in vals)
                print("  %5d " % l + "".join("%*s" % (w, r.get(c, "-")) for c in COLS) + "%*s" % (w, tot_of([v for k, v in r.items() if k != "rows"])))
            print("  total " + "".join("%*s" % (w, tot.get(c, "-")) for c in COLS))
            if w > 7:
                fit(rows)

def lsq(pts):
    n = len(pts)
    if n < 2: return None
    mx = sum(x for x, _ in pts) / n; my = sum(y for _, y in pts) / n
    sxx = sum((x - mx) ** 2 for x, _ in pts)
    if sxx <= 0: return None
    b = sum((x - mx) * (y - my) for x, y in pts) / sxx
    return my - b * mx, b

def fit(rows):
    skip = set(int(v) for v in os.environ.get("FIT", "20 24 28 32 36").split())
    for k, side in ((0, "a"), (1, "b")):
        out = []
        for c in COLS[1:] + ["layer"]:
            pts = []
            for l, r in rows.items():
                if l in skip or "rows" not in r: continue
                n = float(r["rows"].split("/")[k])
                if n <= 0: continue
                if c == "layer":
                    y = sum(float(v.split("/")[k]) for kk, v in r.items() if kk != "rows")
                elif c in r:
                    y = float(r[c].split("/")[k])
                else:
                    continue
                pts.append((n, y))
            if len(set(x for x, _ in pts)) < 2: continue
            f = lsq(pts)
            if f: out.append("%s F %.2f ms r %.2f us (%d layers)" % (c, f[0], f[1] * 1000.0, len(pts)))
        if out:
            print("  fit %s (layers not in %s): %s" % (side, sorted(skip), "; ".join(out)))

if __name__ == "__main__":
    main()
