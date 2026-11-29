#!/usr/bin/env python3
# pflread.py LEADER_LOG(.gz) [FOLLOWER_LOG(.gz)] (tp8 loop PREFILL round 34, 20.11.2026, QUEUE P42): the RADIANCE_DS41_PF_LAYERS=1
# lines of both nodes ("PF layers (RADIANCE_DS41_PF_LAYERS, tp8 loop P42), leader|follower rank 0: prompt of N rows ...") side by side,
# one block a prompt (matched by rows, in order):
#   body  = every chunk but the last two, ms a 1k rows by layer (pre = before the first layer: the leader head's token ops);
#   last2 = the last two chunks, ms by layer (a / b);
# and per node the body's layer sum a 1k rows, with and without the receives; the leader's heads vs the follower's pass without the
# receives is the body balance P42 asks for. Summary lines of short prompts (BG newcomers) are printed raw.
# FIXED 20.11. PREFILL round 37 (backup .pflread.py.bak-pf37): the engine's mark names the time to the NEXT mark, so at a layer
# with a receive the layer's own key <l> holds the receive (the wait for the crossing + its copy in: the follower's X1 wait is idle,
# not work) and rx<l> the layer's ops after it (e.g. follower "10 14.25" = X1's wait, "rx10 4.86" = layer 10's ops; leader's last
# tail "32 211.80" = X2's wait, "rx32 10.18" = layer 32's ops). The balance line before this fix subtracted rx<l> (layer ops) and
# kept the wait; it now subtracts <l> where rx<l> exists.
import gzip, re, sys

def opn(p):
    return gzip.open(p, "rt", errors="replace") if p.endswith(".gz") else open(p, errors="replace")

PAT = re.compile(r"PF layers \(RADIANCE_DS41_PF_LAYERS, tp8 loop P42\), (leader|follower|one process) rank 0: (.*)$")

def read(p):
    out, short = [], []
    for l in opn(p):
        m = PAT.search(l)
        if not m:
            continue
        s = m.group(2)
        b = re.match(r"prompt of (\d+) rows, (\d+) chunks, (\d+) records; body (\d+) chunks / (\d+) rows: ms a 1k rows by layer: (.*?); "
                     r"layers sum ([\d.]+), ([\d.]+) ms in all", s)
        if b:
            lay = {k: float(v) for k, v in re.findall(r"(?<!\w)(pre|rx\d+|\d+) ([\d.]+)", b.group(6))}
            out.append({"rows": int(b.group(1)), "chunks": int(b.group(2)), "body_rows": int(b.group(5)), "body": lay,
                        "sum": float(b.group(7)), "ms": float(b.group(8)), "last2": None})
            continue
        t = re.match(r"prompt of (\d+) rows, the last two chunks (\S+) / (\S+): ms by layer \(a / b\): (.*?); sums ([\d.]+) / ([\d.]+) ms", s)
        if t and out and out[-1]["rows"] == int(t.group(1)):
            out[-1]["last2"] = {"a": t.group(2), "b": t.group(3), "sums": (float(t.group(5)), float(t.group(6))),
                                "lay": {k: (float(x), float(y)) for k, x, y in re.findall(r"(?<!\w)(pre|rx\d+|\d+) ([\d.]+) / ([\d.]+)", t.group(4))}}
            continue
        short.append(s)
    return out, short

def order(k):   # pre, then each layer: <l> (its receive where it has rx<l>), then rx<l> (its ops after the receive)
    return -1 if k == "pre" else int(k[2:]) + 0.5 if k.startswith("rx") else int(k)

def main():
    L, ls = read(sys.argv[1])
    F, fs = read(sys.argv[2]) if len(sys.argv) > 2 else ([], [])
    for i, p in enumerate(L):
        f = next((q for q in F if q["rows"] == p["rows"]), None)
        if f:
            F.remove(f)
        print("== prompt of %d rows, %d chunks (body %d rows)" % (p["rows"], p["chunks"], p["body_rows"]))
        for name, q in (("leader", p), ("follower", f)):
            if not q:
                continue
            ks = sorted(q["body"], key=order)
            print("  %-8s body ms a 1k rows: sum %.2f | %s" % (name, q["sum"], "  ".join("%s:%.2f" % (k, q["body"][k]) for k in ks)))
            if q["last2"]:
                l2 = q["last2"]
                ks = sorted(l2["lay"], key=order)
                print("  %-8s last two %s / %s ms: sums %.1f / %.1f | %s" % (name, l2["a"], l2["b"], l2["sums"][0], l2["sums"][1],
                      "  ".join("%s:%.1f/%.1f" % (k, *l2["lay"][k]) for k in ks)))
        if f:
            recv = lambda q: [k for k in q["body"] if not k.startswith("rx") and k != "pre" and ("rx" + k) in q["body"]]
            own = lambda q: sum(v for k, v in q["body"].items() if k not in recv(q))
            rx = lambda q: sum(q["body"][k] for k in recv(q))
            lo, fo = own(p), own(f)
            print("  body balance a 1k rows without receives: leader %.2f vs follower %.2f ms (leader %+.1f %%); receives leader %.2f / follower %.2f" %
                  (lo, fo, 100.0 * (lo - fo) / fo if fo else 0.0, rx(p), rx(f)))
    for s in ls:
        print("leader short: " + s)
    for s in fs:
        print("follower short: " + s)

if __name__ == "__main__":
    main()
