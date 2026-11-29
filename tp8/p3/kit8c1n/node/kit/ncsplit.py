#!/usr/bin/env python3
# ncsplit.py LEADER_RUN_DIR FOLLOWER_LOG_GZ CELL... (tp8 loop PREFILL round 71, QUEUE P64) -- where a one-chunk newcomer's TTFT goes under load:
# the leader's P7 prefill timelines + per-prompt lanes lines (LEADER_RUN_DIR/engine-deepseek-p1.log.gz, marks.jsonl) joined by request id with
# the follower's P22b timelines (FOLLOWER_LOG_GZ = the follower run's engine-deepseek-fol-p1.log.gz), over each named cell's marks window
# (e.g. c16-g0 c32-g3): plan -> first token = leader head + the follower's span (its own segments, X1 wait, the other passes between its
# segments) + last tail + collect (the parts overlap a little), and the wait at the scheduler. Needs RADIANCE_PP_PF_TIMELINE=1 on both nodes
# (BEST's start has it). Read-only.
import gzip, json, re, sys
from datetime import datetime, timezone
D = sys.argv[1]
FOL = sys.argv[2]
def ts(s):
    s = s[:26]
    return datetime.strptime(s, '%Y-%m-%dT%H:%M:%S.%f').replace(tzinfo=timezone.utc).timestamp()
marks = [json.loads(l) for l in open(D + '/marks.jsonl') if l.strip()]
win = {}
for m in marks: win.setdefault(m['name'], {})[m['ev']] = m['t']
L = {}
for l in gzip.open(D + '/engine-deepseek-p1.log.gz', 'rt', errors='replace'):
    m = re.match(r"^(\S+)Z I prefill timeline \(RADIANCE_PP_PF_TIMELINE=1, tp8 loop P7\): request (\d+), (\d+) chunks, (\d+) rows; .*heads ([0-9.]+) ms .*the last tail ([0-9.]+) ms.*before heads ([0-9.]+) in .*before tails ([0-9.]+) in .*collect \+ commit \+ drafter finish ([0-9.]+) ms", l)
    if m: L.setdefault(int(m.group(2)), {}).update(t=ts(m.group(1)), chunks=int(m.group(3)), rows=int(m.group(4)), head=float(m.group(5)), tail=float(m.group(6)), idle_h=float(m.group(7)), idle_t=float(m.group(8)), coll=float(m.group(9)))
    m = re.match(r"^(\S+)Z I lanes: request (\d+)'s prompt of (\d+) tokens.*first token ([0-9.]+) ms; at the scheduler ([0-9.-]+) ms", l)
    if m: L.setdefault(int(m.group(2)), {}).update(p2t=float(m.group(4)), sched=float(m.group(5)), tok=int(m.group(3)))
F = {}
for l in gzip.open(FOL, 'rt', errors='replace'):
    m = re.match(r"^(\S+)Z I follower prefill timeline .*: prompt (\d+), (\d+) passes, (\d+) rows .*lane (\d+), .*passes ([0-9.]+) ms .*waiting for X1 ([0-9.]+) ms .*; (\d+) other passes ran between its segments, the card ([0-9.]+) ms between them; span ([0-9.]+) ms", l)
    if m: F[int(m.group(2))] = dict(passes=int(m.group(3)), rows=int(m.group(4)), lane=int(m.group(5)), own=float(m.group(6)), x1=float(m.group(7)), nother=int(m.group(8)), between=float(m.group(9)), span=float(m.group(10)))
for name in sys.argv[3:]:
    if name not in win or 'end' not in win[name]: print(name, 'no window in marks.jsonl'); continue
    t0, t1 = win[name]['start'], win[name]['end']
    rs = [(k, v, F.get(k)) for k, v in L.items() if 't' in v and t0 <= v['t'] <= t1 and 'p2t' in v and v['chunks'] == 1 and 500 <= v['rows'] <= 2100 and F.get(k)]
    if not rs: print(name, 'none'); continue
    n = len(rs)
    def mn(f): return sum(f(v, w) for _, v, w in rs) / n
    print(f"{name}: {n} one-chunk newcomers {mn(lambda v, w: v['rows']):.0f} rows: plan->token {mn(lambda v, w: v['p2t']):.0f} ms = leader head {mn(lambda v, w: v['head']):.0f} + follower span {mn(lambda v, w: w['span']):.0f} (own {mn(lambda v, w: w['own']):.0f}, of it X1 wait {mn(lambda v, w: w['x1']):.0f}; {mn(lambda v, w: w['nother']):.1f} other passes between its segments, {mn(lambda v, w: w['between']):.0f} ms) + last tail {mn(lambda v, w: v['tail']):.0f} + collect {mn(lambda v, w: v['coll']):.0f} + the rest {mn(lambda v, w: v['p2t'] - v['head'] - w['span'] - v['tail'] - v['coll']):.0f}; at the scheduler {mn(lambda v, w: v['sched']):.0f}")
