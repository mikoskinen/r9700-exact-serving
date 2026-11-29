#!/usr/bin/env python3
"""agrread.py LEADER_LOG(.gz | -) MARKS_JSONL [NAME ...]  (tp8 loop DECODE round 86, QUEUE D88: lever AGR's card read)

Per window of marks.jsonl (every name with a start + end, or only the NAMEs given), from the leader's engine log (docker logs -t):
  live   the 'live step=' lines inside the window: kv max / mean, waiting mean / max, running mean, prefix_hit mean,
         prefix_evict entries evicted in the window (last - first) and per second
  host   'lane-step-host' lines (RADIANCE_LOG_STEP_HOST=<ms>): count, sched ms p50 / max, restore calls, gate evict calls /
         entries, AGR refused / walks ended (the lane's cumulative counters: last - first per lane, summed)
  adm    the last 'two-node pipeline: admission (tp8 loop D88)' line at or before the window's end (cumulative over the run)
Reads only; prints one block a window. --selftest runs it on a synthetic log.
"""
import datetime
import gzip
import json
import re
import statistics
import sys

LIVE = re.compile(r'live step=\d+ run=(\d+) wait=(\d+) kv=([\d.]+) prefix_hit=([\d.]+) prefix_evict=(\d+)')
HOST = re.compile(r'lane-step-host lane (\d+) step \d+ \S+: sched ([\d.]+) ms: .*? restores (\d+) / [\d.]+ ms; evict '
                  r'calls/entries/ms:(.*?) \| waiting (\d+) running (\d+) \| agr refused (\d+) stops (\d+) on (\d+)')
GATE = re.compile(r' gate (\d+)/(\d+)/')
ADM = 'two-node pipeline: admission (tp8 loop D88)'


def ts(line):
    """docker logs -t prefix -> epoch seconds (UTC), None if absent"""
    m = re.match(r'(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d+)?)Z ', line)
    if not m:
        return None
    s = m.group(1)
    if '.' in s:
        a, b = s.split('.')
        s = a + '.' + b[:6]
        fmt = '%Y-%m-%dT%H:%M:%S.%f'
    else:
        fmt = '%Y-%m-%dT%H:%M:%S'
    return datetime.datetime.strptime(s, fmt).replace(tzinfo=datetime.timezone.utc).timestamp()


def windows(marks, names):
    st, out = {}, []
    for l in open(marks):
        l = l.strip()
        if not l:
            continue
        j = json.loads(l)
        n = j.get('name')
        if names and n not in names:
            continue
        if j.get('ev') == 'start':
            st[n] = j['t']
        elif j.get('ev') == 'end' and n in st:
            out.append((n, st.pop(n), j['t']))
    return out


def read(src, wins):
    acc = {w[0]: {'live': [], 'host': {}, 'hostn': [], 'gate': [0, 0], 'adm': None} for w in wins}
    last_adm = None
    for line in src:
        t = ts(line)
        if t is None:
            continue
        if ADM in line:
            last_adm = (t, line[line.index(ADM):].strip())
        for n, t0, t1 in wins:
            a = acc[n]
            if t <= t1 and last_adm and last_adm[0] <= t1:
                a['adm'] = last_adm[1]
            if not (t0 <= t <= t1):
                continue
            m = LIVE.search(line)
            if m:
                a['live'].append(tuple(float(x) for x in m.groups()))
                continue
            m = HOST.search(line)
            if m:
                lane = int(m.group(1))
                a['hostn'].append(float(m.group(2)))
                g = GATE.search(' ' + m.group(4))
                if g:
                    a['gate'][0] += int(g.group(1))
                    a['gate'][1] += int(g.group(2))
                refused, stops = int(m.group(7)), int(m.group(8))
                h = a['host'].setdefault(lane, {'first': (refused, stops), 'last': (refused, stops), 'rc': 0})
                h['last'] = (refused, stops)
                h['rc'] += int(m.group(3))
    return acc


def report(wins, acc, out=sys.stdout):
    for n, t0, t1 in wins:
        a = acc[n]
        d = t1 - t0
        print('== %s (%.0f s)' % (n, d), file=out)
        lv = a['live']
        if lv:
            kv = [x[2] for x in lv]
            wt = [x[1] for x in lv]
            rn = [x[0] for x in lv]
            hit = [x[3] for x in lv]
            ev = lv[-1][4] - lv[0][4]
            print('  live  %d lines: kv max %.2f mean %.2f; waiting mean %.1f max %d; running mean %.1f; prefix_hit mean %.3f; '
                  'prefix_evict +%d entries (%.0f / s)' % (len(lv), max(kv), statistics.mean(kv), statistics.mean(wt), max(wt),
                                                           statistics.mean(rn), statistics.mean(hit), ev, ev / d if d > 0 else 0),
                  file=out)
        else:
            print('  live  none in the window', file=out)
        hs = a['hostn']
        if hs:
            ref = sum(h['last'][0] - h['first'][0] for h in a['host'].values())
            stp = sum(h['last'][1] - h['first'][1] for h in a['host'].values())
            print('  host  %d lane-step-host lines: sched p50 %.2f max %.2f ms; restore calls %d; gate evict calls %d / entries %d; '
                  'AGR refused +%d, walks ended +%d (between the lanes\' first and last line in the window)'
                  % (len(hs), statistics.median(hs), max(hs), sum(h['rc'] for h in a['host'].values()), a['gate'][0],
                     a['gate'][1], ref, stp), file=out)
        else:
            print('  host  no lane-step-host line (RADIANCE_LOG_STEP_HOST unset, or no plan that slow)', file=out)
        print('  adm   %s' % (a['adm'] or 'no admission line by the window\'s end'), file=out)


def selftest():
    import io
    import tempfile
    base = datetime.datetime(2026, 11, 23, 20, 0, 0, tzinfo=datetime.timezone.utc).timestamp()

    def stamp(s):
        return datetime.datetime.fromtimestamp(base + s, datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%S.%f000Z')
    log = []
    for k in range(20):
        log.append('%s live step=%d run=30 wait=%d kv=0.75 prefix_hit=0.02 prefix_evict=%d prefill_tps=1 decode_tps=1'
                   % (stamp(1 + k), k, k % 3, 1000 + 200 * k))
    log.append('%s I two-node pipeline: admission (tp8 loop D88): 9 requests asked by the lanes\' walks, 9 prefix-tier restore calls '
               '(0.1 ms; ...), prefix-cache evict calls/entries by site: gate 4/800; lever AGR (RADIANCE_SCHED_ADMIT_GATE=1): 3 fresh '
               'prompts refused before a restore, 0 walks ended at a refused fresh prompt, 6 let on to the room gate' % stamp(5))
    for k in range(3):
        log.append('%s I lane-step-host lane %d step %d decode: sched %.2f ms: lock 0.01 walk 0.20 asked 2 restores 1 / 0.01 ms; '
                   'evict calls/entries/ms: gate 1/100/0.30 | waiting 2 running 3 | agr refused %d stops 0 on 4'
                   % (stamp(6 + k), k % 2, 100 + k, 300.0 + k, 10 + k))
    log.append('%s live step=99 run=1 wait=0 kv=0.10 prefix_hit=0.5 prefix_evict=99999 x' % stamp(50))
    with tempfile.NamedTemporaryFile('w', suffix='.jsonl', delete=False) as f:
        f.write(json.dumps({'name': 'w1', 'ev': 'start', 't': base}) + '\n')
        f.write(json.dumps({'name': 'w1', 'ev': 'end', 't': base + 21}) + '\n')
        mk = f.name
    wins = windows(mk, [])
    acc = read(iter(log), wins)
    buf = io.StringIO()
    report(wins, acc, buf)
    txt = buf.getvalue()
    ok = True
    for want in ('20 lines: kv max 0.75', 'prefix_evict +3800 entries', '3 lane-step-host lines', 'gate evict calls 3 / entries 300',
                 'AGR refused +2', '3 fresh prompts refused before a restore'):
        if want not in txt:
            ok = False
            print('MISSING: %s' % want)
    print(txt, end='')
    print('selftest %s' % ('PASS' if ok else 'FAIL'))
    return 0 if ok else 1


def main():
    if len(sys.argv) > 1 and sys.argv[1] == '--selftest':
        return selftest()
    if len(sys.argv) < 3:
        print(__doc__)
        return 2
    wins = windows(sys.argv[2], set(sys.argv[3:]))
    if sys.argv[1] == '-':
        src = sys.stdin
    elif sys.argv[1].endswith('.gz'):
        src = gzip.open(sys.argv[1], 'rt', errors='replace')
    else:
        src = open(sys.argv[1], errors='replace')
    report(wins, read(src, wins))
    return 0


if __name__ == '__main__':
    sys.exit(main())
