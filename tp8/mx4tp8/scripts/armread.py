#!/usr/bin/env python3
"""armread.py RUN ARM (MXFP4 TP8 agent 28.11.): one AgentX arm of a held arms start: the harness numbers (summary + ITL p95) and, from the
LIVE leader container's log inside the arm's marks (agx-ARM start / end in gpu02 marks.jsonl): run / wait / kv / residency over the live
lines, mover h2d GiB a minute + promotions a minute (live-line deltas), ALH regrows / recalls a minute, BG steps / time-hold lines."""
import json, re, subprocess, sys, statistics as S, datetime as DT, os
run, arm = sys.argv[1], sys.argv[2]
R = f"gpu/ds41/exl3-test/runs/xdsm/tp8loop/{run}"
sh = lambda h, c: subprocess.run(["ssh", "-n", h, c], capture_output=True, text=True).stdout
marks = [json.loads(l) for l in sh("gpu02", f"cat {R}/marks.jsonl").splitlines() if l.strip().startswith("{")]
t0 = next((m["t"] for m in marks if m.get("name") == f"agx-{arm}" and m.get("ev") == "start"), None)
t1 = next((m["t"] for m in marks if m.get("name") == f"agx-{arm}" and m.get("ev") == "end"), None)
if t0 is None: sys.exit(f"no start mark for agx-{arm}")
t1 = t1 or DT.datetime.now().timestamp()
f = lambda t: DT.datetime.utcfromtimestamp(t).strftime("%Y-%m-%dT%H:%M:%S")
log = sh("gpu02", f"docker logs -t --since {f(t0)} --until {f(t1)} deepseek 2>&1")
if not log.strip():
    log = sh("gpu02", f"zcat {R}/engine-deepseek-p1.log.gz 2>/dev/null | awk '$1 >= \"{f(t0)}\" && $1 <= \"{f(t1)}\"'")
live = []
for l in log.splitlines():
    if " live step=" not in l: continue
    d = dict(re.findall(r"(\w+)=([0-9.]+)%?", l)); ts = DT.datetime.fromisoformat(l[:26].rstrip("Z")).replace(tzinfo=DT.timezone.utc).timestamp()
    live.append((ts, d))
def g(d, k): return float(d[k]) if k in d else float("nan")
mins = (t1 - t0) / 60
out = {"arm": arm, "minutes": round(mins, 1)}
if live:
    ld = [d for _, d in live if g(d, "run") > 0] or [d for _, d in live]
    out.update({"live_lines": len(live), "run_mean": round(S.mean(g(d, "run") for d in ld), 1), "run_max": max(g(d, "run") for d in ld),
                "wait_mean": round(S.mean(g(d, "wait") for d in ld), 1), "wait_max": max(g(d, "wait") for d in ld),
                "kv_mean": round(S.mean(g(d, "kv") for d in ld), 2), "kv_max": max(g(d, "kv") for d in ld),
                "resident_mean_%": round(S.mean(g(d, "resident") for d in ld), 1), "resident_min_%": min(g(d, "resident") for d in ld),
                "decode_tps_mean": round(S.mean(g(d, "decode_tps") for d in ld), 1)})
    (ta, a), (tb, b) = live[0], live[-1]; dm = (tb - ta) / 60 or float("nan")
    out.update({"h2d_GiB_a_min": round((g(b, "h2d") - g(a, "h2d")) / 2**30 / dm, 1), "promo_a_min": round((g(b, "promo") - g(a, "promo")) / dm),
                "demo_a_min": round((g(b, "demo") - g(a, "demo")) / dm)})
alh = [l for l in log.splitlines() if "activation arena loan (lever ALH" in l]
rg = sum(int(m.group(1)) for l in alh for m in [re.search(r"(\d+) regrows", l)] if m); rc = sum(int(m.group(1)) for l in alh for m in [re.search(r"(\d+) recalls", l)] if m)
out.update({"ALH_lines": len(alh), "ALH_regrows": rg, "ALH_recalls": rc, "ALH_recalls_a_min": round(rc / mins, 1) if mins else None})
# BG / BGH / time-hold counters are cumulative over the process: arm delta = the last line <= t1 minus the last line <= t0
bl = sh("gpu02", f"docker logs -t --until {f(t1)} deepseek 2>&1 | grep -E 'BG steps so far|decode beside BG steps so far|time-hold episodes'")
if not bl.strip():
    bl = sh("gpu02", f"zcat {R}/engine-deepseek-p1.log.gz 2>/dev/null | grep -E 'BG steps so far|decode beside BG steps so far|time-hold episodes' | awk '$1 <= \"{f(t1)}\"'")
P = {"bg_steps": r"BG steps so far \(RADIANCE[^)]*\): (\d+) steps with (\d+) newcomers", "bgh": r"(\d+) plans held, (\d+) holds ended with company, (\d+) alone",
     "beside": r"in flight (\d+) in ([\d.]+) s = [\d.]+ tok/s, without (\d+) in ([\d.]+) s", "committed": r"BG steps committed (\d+) \(([\d.]+) ms a BG step\)",
     "timehold": r"(\d+) time-hold episodes"}
def last(pat, before):
    v = None
    for l in bl.splitlines():
        try: ts = DT.datetime.fromisoformat(l[:26].rstrip("Z")).replace(tzinfo=DT.timezone.utc).timestamp()
        except ValueError: continue
        if ts > before: break
        m = re.search(pat, l)
        if m: v = [float(x) for x in m.groups()]
    return v
for k, pat in P.items():
    a, b = last(pat, t0), last(pat, t1)
    out["d_" + k] = [round(y - (x if a else 0), 1) for x, y in zip(a or [0] * len(b), b)] if b else None
if out.get("d_beside"):
    w, ws, wo, wos = out["d_beside"]; out["decode_beside_BG_ratio"] = round((w / ws) / (wo / wos), 3) if ws and wos and wo else None
A = os.path.expanduser(f"~/gpu/agentx/runs/{run}-{arm}/c32")
try:
    s = json.load(open(f"{A}/summary.json")); out["harness"] = {k: s.get(k) for k in ("req", "out tok/s", "user tok/s p50", "TTFT p50 ms", "TTFT p90 ms", "ITL p50 ms", "in-flight avg", "cache read %", "valid")}
    e = json.load(open(f"{A}/artifacts/profile_export_aiperf.json")); out["harness"]["ITL p95 ms"] = round(e["inter_token_latency"]["p95"], 1)
except Exception as x:
    out["harness"] = f"not read: {x}"
print(json.dumps(out, indent=1))
