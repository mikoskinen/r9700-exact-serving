#!/usr/bin/env python3
# pmrread.py LEADER_LOG_GZ MARKS_JSONL WINDOW[=HARNESS_EXPORT_JSONL] ... (tp8 loop PREFILL round 83, QUEUE P82; read-only, no card)
# Where an AgentX window's TTFT went, by what the prefix cache lost (images from UPDATE 61 on, leader env RADIANCE_PC_MISS=1):
#  - the engine: per window (marks.jsonl 'mb' pair, e.g. agx-k0 / agx-k17) the 'prefix lookup (tp8 loop P82)' lines in it, counted by
#    cause with the tokens lost, and the deltas of the 'two-node pipeline: prefix cache (tp8 loop P82 ...' run line over the window
#    (lookups, tokens resumed, lookups short / tokens, snapshots released by retention / evicted from a full store, entries evicted);
#  - the harness (optional, WINDOW=path to its artifacts/profile_export.jsonl): the profiling requests' TTFT summed by kind -- cold
#    FIRST turns of a conversation, cold LATER turns (the conversation had a prefix and read 0 cached tokens), hits -- and the cache read %.
import gzip, json, re, sys, collections
from datetime import datetime, timezone
def ts(s): return datetime.strptime(s[:26], '%Y-%m-%dT%H:%M:%S.%f').replace(tzinfo=timezone.utc).timestamp()
if len(sys.argv) < 4: sys.exit(__doc__ or 'usage: pmrread.py LEADER_LOG_GZ MARKS_JSONL WINDOW[=EXPORT] ...')
LOG, MARKS = sys.argv[1], sys.argv[2]
win = {}
for l in open(MARKS):
    if l.strip():
        m = json.loads(l); win.setdefault(m['name'], {})[m['ev']] = m['t']
per = re.compile(r"^(\S+)Z I prefix lookup \(tp8 loop P82\): request (\d+)'s prompt of (\d+) tokens resumes at (\d+) .*?would resume at (\d+): (\d+) tokens lost to (.*)$")
summ = re.compile(r"^(\S+)Z I two-node pipeline: prefix cache \(tp8 loop P82; fn4 pc_keep (\d+) now.*?\): (\d+) admissions looked up \((\d+) tokens resumed\), (\d+) of them short of what was evicted by (\d+) tokens.*?snapshots released by retention (\d+), evicted from a full store (\d+), reservations refused (\d+); entries evicted (\d+)")
P, S = [], []
op = gzip.open if LOG.endswith('.gz') else open
for l in op(LOG, 'rt', errors='replace'):
    if 'tp8 loop P82' not in l: continue
    m = per.match(l)
    if m: P.append((ts(m.group(1)), int(m.group(3)), int(m.group(4)), int(m.group(5)), int(m.group(6)), m.group(7).strip())); continue
    m = summ.match(l)
    if m: S.append((ts(m.group(1)),) + tuple(int(x) for x in m.groups()[1:]))
def at(t):
    b = None
    for s in S:
        if s[0] <= t: b = s
    return b
for w in sys.argv[3:]:
    name, _, exp = w.partition('=')
    if name not in win or 'start' not in win[name] or 'end' not in win[name]:
        print(f'{name}: no marks window'); continue
    t0, t1 = win[name]['start'], win[name]['end']
    print(f'== {name}: {t1 - t0:.0f} s')
    c = collections.Counter(); tok = collections.Counter()
    for p in P:
        if t0 <= p[0] <= t1: c[p[5]] += 1; tok[p[5]] += p[4]
    print(f'  engine: {sum(c.values())} admissions short of what was evicted, {sum(tok.values())} tokens lost')
    for k in sorted(c, key=lambda k: -tok[k]): print(f'    {c[k]:5d} requests / {tok[k]:10d} tokens: {k}')
    a, b = at(t0), at(t1)
    if a and b:
        names = ('pc_keep', 'lookups', 'resumed', 'short', 'lost', 'snap_retained_away', 'snap_store_full', 'refused', 'entries_evicted')
        print('  run line over the window: ' + ', '.join(f'{n} +{b[i + 1] - a[i + 1]}' if i else f'{n} {b[1]}' for i, n in enumerate(names)))
    elif b: print(f'  run line (cumulative, none before the window): pc_keep {b[1]}, lookups {b[2]}, resumed {b[3]}, short {b[4]} / {b[5]} tokens, '
                  f'snapshots released by retention {b[6]}, evicted from a full store {b[7]}, entries evicted {b[9]}')
    if exp:
        recs = []
        for l in open(exp):
            if not l.strip(): continue
            r = json.loads(l); m = r['metadata']; x = r.get('metrics', {}); g = lambda k: (x.get(k) or {}).get('value')
            recs.append(dict(conv=m.get('conversation_id'), ph=m.get('benchmark_phase'), st=m['request_start_ns'], isl=g('input_sequence_length') or 0,
                             cr=g('usage_prompt_cache_read_tokens') or 0, ttft=(g('time_to_first_token') or 0) / 1000))
        recs.sort(key=lambda r: r['st']); seen = set(); k = collections.Counter(); kt = collections.Counter(); isl = cr = 0
        for r in recs:
            first = r['conv'] not in seen; seen.add(r['conv'])
            if r['ph'] != 'profiling': continue
            kind = 'hit' if r['cr'] > 0 else ('cold first turn' if first else 'cold LATER turn (prefix lost)')
            k[kind] += 1; kt[kind] += r['ttft']; isl += r['isl']; cr += r['cr']
        tot = sum(kt.values()) or 1
        print(f'  harness: {sum(k.values())} requests, TTFT summed {tot:.0f} s, cache read {100 * cr / max(1, isl):.1f} %')
        for kind in ('cold LATER turn (prefix lost)', 'cold first turn', 'hit'):
            print(f'    {kind:30s} {k[kind]:4d} requests, TTFT {kt[kind]:8.0f} s ({100 * kt[kind] / tot:5.1f} %)')
