#!/usr/bin/env python3
# wstmix.py LEADER_RUN_DIR CELL... (tp8 loop PREFILL round 77, QUEUE P76) -- lever WST's bound and reach BY PROMPT KIND in any cell, from the
# leader's per-prompt lanes lines (engine-deepseek-p1.log.gz, P65 split; images from UPDATE 45 on) over the marks.jsonl windows: follow-up
# turns (the line has the P67 part: a prefix hit with a restore / cone replay), short newcomers (< 8,000 tokens, no P67 part) and long ones.
# Per kind: wait at the scheduler, its lane's first plan, ANY decode lane's first plan (WST's bound: the wait if the first decode plan after
# its arrival admitted it), plan -> first token, how often the other decode lane planned first, and the bound (wait -> any) in ms a prompt
# and in % of wait + plan -> first token; 'taken by WST' from the line's '; taken from lane A's queue' part (+ 'out of that lane's prefill hold
# after N plan(s)' = lever WSH, fn4 pp_wait_steal D + 256, images from UPDATE 52 on), 'still held' = the line's P68 why 'a prefill hold'. Read-only.
# E.g. after the HOLD's WST pass in the follow-up mix: python3 -I kit/wstmix.py RUN_DIR c16-rbg-w0 c16-rbg-w2 c16-rbg-w2b c16-rbg-w0b
import gzip, json, re, sys
from datetime import datetime, timezone
D = sys.argv[1]
def ts(s): return datetime.strptime(s[:26], '%Y-%m-%dT%H:%M:%S.%f').replace(tzinfo=timezone.utc).timestamp()
win = {}
for l in open(D + '/marks.jsonl'):
    if l.strip():
        m = json.loads(l); win.setdefault(m['name'], {})[m['ev']] = m['t']
pat = re.compile(r"^(\S+)Z I lanes: request (\d+)'s prompt of (\d+) tokens: (\d+) chunk\(s\) planned by its lane (-?\d+), (\d+) lent.*first chunk's plan to its "
                 r"first token ([0-9.]+) ms; at the scheduler ([0-9.-]+) ms.*; tp8 loop P65: its lane's first plan ([0-9.-]+) ms after its arrival, admitted at "
                 r"that lane's plan (\d+); any decode lane's first plan ([0-9.-]+) ms \(lane (-?\d+)\); BG lanes idle at its arrival (-?\d+)(; taken from lane \d+)?")
R = []
for l in gzip.open(D + '/engine-deepseek-p1.log.gz', 'rt', errors='replace'):
    m = pat.match(l)
    if not m: continue
    t = ts(m.group(1)); p2t = float(m.group(7)); w = float(m.group(8))
    R.append(dict(arr=t - (p2t + w) / 1e3, tok=int(m.group(3)), p2t=p2t, wait=w, home=float(m.group(9)), any=float(m.group(11)),
                  anyl=int(m.group(12)), lane=int(m.group(5)), taken=m.group(14) is not None, fu='tp8 loop P67' in l,
                  wsh=' prefill hold after ' in l, held='a prefill hold (--prefill-interleave)' in l))
mean = lambda v: sum(v) / len(v) if v else float('nan')
for n in sys.argv[2:]:
    w = win.get(n, {})
    if 'end' not in w: print(n, 'no window in marks.jsonl'); continue
    rs = [r for r in R if w['start'] <= r['arr'] <= w['end']]
    for kind, sel in (('follow-up turns', lambda r: r['fu']), ('newcomers < 8k', lambda r: not r['fu'] and r['tok'] < 8000),
                      ('newcomers >= 8k', lambda r: not r['fu'] and r['tok'] >= 8000)):
        q = [r for r in rs if sel(r)]
        if not q: continue
        other = [r for r in q if r['anyl'] != r['lane'] and 0 <= r['any'] < r['home'] - 1]
        gain = [max(0.0, r['wait'] - max(r['any'], 0.0)) for r in q]
        print(f"{n} {kind}: {len(q)} (tokens mean {mean([r['tok'] for r in q]):.0f}); wait {mean([r['wait'] for r in q]):.1f} ms, its lane's first plan "
              f"{mean([r['home'] for r in q]):.1f}, any decode lane's first plan {mean([r['any'] for r in q]):.1f}; plan -> first token "
              f"{mean([r['p2t'] for r in q]):.0f}; the other decode lane planned first in {len(other)}; taken by WST {sum(r['taken'] for r in q)} "
              f"(of them out of their lane's prefill hold, lever WSH: {sum(r['wsh'] for r in q)}); still held by the hold {sum(r['held'] for r in q)}; "
              f"WST bound (wait -> any) -{mean(gain):.1f} ms a prompt ({100 * mean(gain) / mean([r['wait'] + r['p2t'] for r in q]):.1f} % of wait + "
              f"plan -> first token)")
