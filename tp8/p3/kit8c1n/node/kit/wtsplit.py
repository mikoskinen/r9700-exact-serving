#!/usr/bin/env python3
# wtsplit.py LEADER_RUN_DIR FOLLOWER_LOG_GZ CELL... (tp8 loop PREFILL round 78, QUEUE R78 (c)) -- where a prompt's plan -> first token goes
# under load, by prompt KIND: fresh newcomers (no prefix hit) and FOLLOW-UP TURNS (a prefix hit with a snapshot restore: the lanes line's
# P67 part), each by chunk count and by where the restore ran (lent WITH the restore to a BG lane = lever RBG / RBH, or kept home); = kit/ncsplit.py
# (one-chunk newcomers only) widened. Joins, by request id over each named cell's marks.jsonl window (e.g. c16-rbg-s0 c16-rbg-s1 c16-g0):
#   leader  : lanes line (plan -> first token, at the scheduler, P67 / P70 parts), the P7 timeline line (heads, last tail, collect + commit +
#             drafter finish = 'coll', host) and its chunk lines (rows@context);
#   follower: the P22 / P22b line of the same prompt (its passes' own card ms incl. the X1 wait, the passes run between its segments, span).
# Printed per cell and kind: n, rows, context, p2t, sched, head, follower span (own, x1 wait, between: n passes / ms), last tail, coll, and
#   'open' = p2t - head - (span - x1) - last tail: what no card bracket holds (the leader's queue before the head / tail, X1 / X2 crossings,
#   the commit) -- the parts overlap a little (coll overlaps the tail), so 'open' is a reading, not a sum.
# + per one-chunk prompt the TAIL ISSUE (its lane step line, RADIANCE_LOG_STEPS=1: printed at lane_tail_issue; matched by rows + context):
#   plan -> tail issued (heads, X1, the follower's span, X2, the host's pickup) and tail issued -> first token (the leader's queue + tail + commit).
# + (images from UPDATE 55 on) the leader's R78 'head -> tail' line: the head's queue on the leader's card (host release -> tail release less the
#   card's head start -> tail start) and head end -> tail start (X1, the follower's queue, its span, X2): with the follower's span, its queue.
# Needs RADIANCE_PP_PF_TIMELINE=1 on both nodes (BEST's start has it). Read-only; no card.
import gzip, json, re, sys
from datetime import datetime, timezone
if len(sys.argv) < 4:
    sys.exit('usage: wtsplit.py LEADER_RUN_DIR FOLLOWER_LOG_GZ CELL...')
D, FOL = sys.argv[1], sys.argv[2]
def ts(s):
    return datetime.strptime(s[:26], '%Y-%m-%dT%H:%M:%S.%f').replace(tzinfo=timezone.utc).timestamp()
win = {}
for l in open(D + '/marks.jsonl'):
    if l.strip():
        m = json.loads(l); win.setdefault(m['name'], {})[m['ev']] = m['t']
L = {}
lanes = re.compile(r"^(\S+)Z I lanes: request (\d+)'s prompt of (\d+) tokens: (\d+) chunk\(s\) planned by its lane -?\d+, (\d+) lent.*?"
                   r"first token ([0-9.]+) ms; at the scheduler ([0-9.-]+) ms")
p7 = re.compile(r"^(\S+)Z I prefill timeline \(RADIANCE_PP_PF_TIMELINE=1, tp8 loop P7\): request (\d+), (\d+) chunks, (\d+) rows; .*?heads ([0-9.]+) ms"
                r".*?the last tail ([0-9.-]+) ms.*?collect \+ commit \+ drafter finish ([0-9.]+) ms")
stepl = re.compile(r"^(\S+)Z I lane (\d+) step (\d+) (prefill|MIXED|decode) n_seq=(\d+) n_tok=(\d+)(.*)$")
STEPS = {}   # (q, ctx) of a prefill / MIXED step's entries -> [tail issue times] (the lane step line is printed at the TAIL ISSUE)
p7c = re.compile(r"^\S+Z I prefill timeline request (\d+) chunks \d+-\d+ \(rows@context.*?\): (.*)$")
for l in gzip.open(D + '/engine-deepseek-p1.log.gz', 'rt', errors='replace'):
    if ' step ' in l and ' n_seq=' in l and (' prefill ' in l or ' MIXED ' in l):
        m = stepl.match(l)
        if m:
            for q, c in re.findall(r"q=(\d+) ctx=(\d+)", m.group(7)):
                if int(q) >= 64: STEPS.setdefault((int(q), int(c)), []).append(ts(m.group(1)))
        continue
    if ' I lanes: request ' in l:
        m = lanes.match(l)
        if not m: continue
        r = L.setdefault(int(m.group(2)), {})
        r.update(t=ts(m.group(1)), tok=int(m.group(3)), chunks=int(m.group(4)), lent=int(m.group(5)), p2t=float(m.group(6)), sched=float(m.group(7)))
        r['follow'] = '; tp8 loop P67: ' in l
        r['rbg'] = int((re.search(r"(\d+) lent to a BG lane with the restore", l) or [0, 0])[1])
        r['home_restore'] = int((re.search(r"tp8 loop P67: (\d+) chunk\(s\) kept home beside decode rows for a snapshot restore", l) or [0, 0])[1])
        r['snap_hold_ms'] = float((re.search(r"tp8 loop P70: its sequence held ([0-9.]+) ms", l) or [0, 0])[1])
        r['snh'] = 'saved by node part' in l
        r['held_plans'] = int((re.search(r"held for a snapshot's commit (\d+)", l) or [0, 0])[1])
    elif 'tp8 loop P7): request ' in l:
        m = p7.match(l)
        if m:
            L.setdefault(int(m.group(2)), {}).update(head=float(m.group(5)), tail=float(m.group(6)), coll=float(m.group(7)), rows=int(m.group(4)))
    elif ' head -> tail (RADIANCE_PP_PF_TIMELINE=1, tp8 loop R78) chunks ' in l:   # images from UPDATE 55 on
        m = re.match(r"^\S+Z I prefill timeline request (\d+) head -> tail .*?read\): (.*)$", l)
        if m:
            r = L.setdefault(int(m.group(1)), {})
            for k, x, y, z in re.findall(r"(\d+): ([0-9.-]+)\|([0-9.-]+)\|([0-9.-]+)", m.group(2)):
                if float(x) >= 0 and float(y) >= 0:
                    r.setdefault('hq', 0.0); r.setdefault('h2t', 0.0); r.setdefault('nht', 0)
                    r['hq'] += float(x) - float(y); r['h2t'] += float(z); r['nht'] += 1
    elif ' I prefill timeline request ' in l:
        m = p7c.match(l)
        if m:
            r = L.setdefault(int(m.group(1)), {})
            for part in m.group(2).split():
                if '@' in part and ':' in part:
                    rows, ctx = part.split(':', 1)[1].split('@')
                    r.setdefault('ctx0', int(ctx))
F = {}
fb = re.compile(r"^\S+Z I follower prefill timeline \(RADIANCE_PP_PF_TIMELINE=1, tp8 loop P22b\): prompt (\d+), (\d+) passes, (\d+) rows .*?passes ([0-9.]+) ms"
                r".*?waiting for X1 ([0-9.]+) ms.*?; (\d+) other passes ran between its segments, the card ([0-9.]+) ms between them; span ([0-9.]+) ms")
fp = re.compile(r"^\S+Z I follower prefill timeline \(RADIANCE_PP_PF_TIMELINE=1, tp8 loop P22\): prompt (\d+), (\d+) passes, (\d+) rows .*?passes ([0-9.]+) ms"
                r".*?waiting for X1 ([0-9.]+) ms.*?between passes ([0-9.]+) ms")
for l in gzip.open(FOL, 'rt', errors='replace'):
    if 'follower prefill timeline (RADIANCE' not in l: continue
    m = fb.match(l)
    if m:
        k = int(m.group(1)); f = F.setdefault(k, dict(own=0.0, x1=0.0, nother=0, between=0.0, span=0.0, passes=0))
        f['own'] += float(m.group(4)); f['x1'] += float(m.group(5)); f['nother'] += int(m.group(6)); f['between'] += float(m.group(7))
        f['span'] += float(m.group(8)); f['passes'] += int(m.group(2))
        continue
    m = fp.match(l)
    if m:
        k = int(m.group(1)); f = F.setdefault(k, dict(own=0.0, x1=0.0, nother=0, between=0.0, span=0.0, passes=0))
        own, x1, btw = float(m.group(4)), float(m.group(5)), float(m.group(6))
        f['own'] += own; f['x1'] += x1; f['between'] += btw; f['span'] += own + btw; f['passes'] += int(m.group(2))
def tail_issue(v):
    """ms from the one-chunk prompt's tail issue (its step line) to its first token (the lanes line), -1 if not found"""
    if v.get('chunks') != 1 or 'ctx0' not in v or 'rows' not in v: return -1.0
    ts_ = [t for t in STEPS.get((v['rows'], v['ctx0']), []) if t <= v['t'] + 1e-4]
    return (v['t'] - max(ts_)) * 1000.0 if ts_ else -1.0
def kind(v):
    if not v.get('follow'): return 'newcomer'
    where = 'lent+restore' if v.get('rbg') else ('home restore' if v.get('home_restore') else 'other')
    return f"turn {'1' if v['chunks'] == 1 else '2+'}ch {where}"
for name in sys.argv[3:]:
    if name not in win or 'end' not in win[name]:
        print(name, 'no window in marks.jsonl'); continue
    t0, t1 = win[name]['start'], win[name]['end']
    groups = {}
    for k, v in L.items():
        if 't' not in v or not (t0 <= v['t'] <= t1) or 'head' not in v or k not in F: continue
        v['ti'] = tail_issue(v)
        groups.setdefault(kind(v), []).append((v, F[k]))
    if not groups:
        print(name, 'none'); continue
    for g in sorted(groups):
        rs = groups[g]; n = len(rs)
        mn = lambda f: sum(f(v, w) for v, w in rs) / n
        print(f"{name} {g}: n {n}, {mn(lambda v, w: v['rows']):.0f} rows at ctx {mn(lambda v, w: v.get('ctx0', 0)):.0f}: plan->token {mn(lambda v, w: v['p2t']):.0f} ms "
              f"(at the scheduler {mn(lambda v, w: v['sched']):.0f} before it) = leader heads {mn(lambda v, w: v['head']):.0f} + follower span {mn(lambda v, w: w['span']):.0f} "
              f"(own {mn(lambda v, w: w['own']):.0f} incl. X1 wait {mn(lambda v, w: w['x1']):.0f}; {mn(lambda v, w: w['nother']):.1f} other passes between, "
              f"{mn(lambda v, w: w['between']):.0f} ms) + last tail {mn(lambda v, w: v['tail']):.0f} | coll {mn(lambda v, w: v['coll']):.0f} | open "
              f"{mn(lambda v, w: v['p2t'] - v['head'] - (w['span'] - w['x1']) - v['tail']):.0f}; P70 hold {mn(lambda v, w: v['snap_hold_ms']):.0f} ms, "
              f"SNH {sum(1 for v, w in rs if v.get('snh'))}, held-plan lines {sum(1 for v, w in rs if v.get('held_plans'))}")
        hq = [(v, w) for v, w in rs if v.get('nht')]
        if hq:
            m3 = lambda f: sum(f(v, w) for v, w in hq) / len(hq)
            print(f"  {name} {g}: {len(hq)} with the R78 head -> tail line: the head's queue on the leader's card (less the tail's) "
                  f"{m3(lambda v, w: v['hq']):.0f} ms, head end -> tail start {m3(lambda v, w: v['h2t']):.0f} ms (X1 + the follower's queue + its span "
                  f"{m3(lambda v, w: w['span']):.0f} + X2) -> the follower's queue + crossings {m3(lambda v, w: v['h2t'] - (w['span'] - w['x1'])):.0f} ms")
        ti = [(v, w) for v, w in rs if v['ti'] >= 0]
        if ti:
            m2 = lambda f: sum(f(v, w) for v, w in ti) / len(ti)
            print(f"  {name} {g}: {len(ti)} with the tail issue's step line: plan -> the tail issued {m2(lambda v, w: v['p2t'] - v['ti']):.0f} ms "
                  f"(= heads + X1 + the follower's span + X2 + the leader host's pickup), the tail issue -> first token {m2(lambda v, w: v['ti']):.0f} ms "
                  f"(the leader's queue before the tail + the tail {m2(lambda v, w: v['tail']):.0f} + the commit)")
