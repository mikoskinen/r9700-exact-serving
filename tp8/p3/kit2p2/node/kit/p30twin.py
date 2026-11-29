#!/usr/bin/env python3
# p30twin.py RUN CTRL [CTRL_LABEL] (workstation; tp8 loop PREFILL round 18, READY 03:58 / QUEUE P30t): the int8 TWIN's prize from TESTQUEUE
# line 5's start (RUN: the P30 (b) int8 sidecar, prompt AND decode rows on int8) against its control start (CTRL: the same image at BEST's SP
# env, its cells labelled CTRL_LABEL, default p0w = READY 03:58's arm). Per cell c16 / c32 (marks.jsonl windows): the newcomer's own ms per
# node = the follower's P22b per-newcomer lines ('passes X ms', prompts >= 512 rows) + the leader's PF-timeline lines of BG prompts (heads +
# the last tail, 1 chunk, >= 512 rows), p50; the decode side = kit steps.py's full-row lane step p50 (run it on gpu02 for both runs). The
# twin keeps the decode rows on GGUF, so its prize is the newcomer side alone: d pair ms a newcomer, d node-ms a token (one newcomer per 512
# tokens), and tok/s by lq157's calibration (P25 family: -13 F / -9 L ms a newcomer = +2.2 % c32 -> 0.1 % per pair-ms). Read-only ssh.
import json, re, subprocess, sys, datetime, statistics as st
run, ctrl = sys.argv[1], sys.argv[2]; clab = sys.argv[3] if len(sys.argv) > 3 else "p0w"
R = "gpu/ds41/exl3-test/runs/xdsm/tp8loop"; MN = 512
sh = lambda h, c: subprocess.run(["ssh", h, c], capture_output=True, text=True).stdout
ts = lambda s: datetime.datetime.fromisoformat(s[:26]).replace(tzinfo=datetime.timezone.utc).timestamp()
FOL = re.compile(r"^(\S+)Z I follower prefill timeline \(RADIANCE_PP_PF_TIMELINE=1.*?prompt \d+, \d+ passes, (\d+) rows(?: \(context \d+\))?(?: of (\d+) prompt)?.*?passes ([\d.]+) ms")
LEAD = re.compile(r"^(\S+)Z I prefill timeline \(RADIANCE_PP_PF_TIMELINE=1, tp8 loop P7\): request \d+, 1 chunks, (\d+) rows; .*?heads ([\d.]+) ms.*?the last tail ([\d.]+) ms")


def cells(r):
    c = {}
    for l in sh("gpu02", f"cat {R}/{r}/marks.jsonl").splitlines():
        if l.strip():
            m = json.loads(l)
            if m.get("section") == "mb": c.setdefault(m["name"], {})[m["ev"]] = m["t"]
    return c


def lines(r):
    f = [(ts(m.group(1)), float(m.group(4)) / int(m.group(3) or 1)) for m in map(FOL.match, sh("gpu03", f"zcat {R}/{r}-f/engine-deepseek-fol-p1.log.gz | grep 'follower prefill timeline (RADIANCE'").splitlines()) if m and int(m.group(2)) >= MN]
    l = [(ts(m.group(1)), float(m.group(3)), float(m.group(4))) for m in map(LEAD.match, sh("gpu02", f"zcat {R}/{r}/engine-deepseek-p1.log.gz | grep 'tp8 loop P7): request'").splitlines()) if m and int(m.group(2)) >= MN]
    return f, l


def side(r, want):
    c, (f, l) = cells(r), lines(r)
    out = {}
    for n in (16, 32):
        nm = next((k for k in c if k.startswith(f"c{n}-") and (want is None or k.endswith("-" + want))), None)
        if not nm: continue
        w = c[nm]; a, b = w.get("start", 0), w.get("end", 0)
        ff = [x[1] for x in f if a <= x[0] <= b]; ll = [x[1] + x[2] for x in l if a <= x[0] <= b]
        out[n] = (nm, len(ff), st.median(ff) if ff else float("nan"), len(ll), st.median(ll) if ll else float("nan"))
    return out


A, B = side(run, None), side(ctrl, clab)
for n in (16, 32):
    if n not in A or n not in B: print(f"P30TWIN c{n}: cell missing (run {sorted(A)} / ctrl {sorted(B)})"); continue
    (na, fa_n, fa, la_n, la), (nb, fb_n, fb, lb_n, lb) = A[n], B[n]
    df, dl = fa - fb, la - lb
    print(f"P30TWIN c{n}: follower own ms a newcomer {fa:.1f} ({fa_n}) vs {fb:.1f} ({fb_n}) = {df:+.1f}; leader BG head + tail {la:.1f} ({la_n}) vs "
          f"{lb:.1f} ({lb_n}) = {dl:+.1f}; pair {df + dl:+.1f} ms a newcomer = {df / 512:+.3f} F / {dl / 512:+.3f} L node-ms a token; twin tok/s "
          f"~{-0.1 * (df + dl):+.1f} % (lq157 calibration); cells {na} / {nb}")
