#!/usr/bin/env python3
"""res8c1n.py LABEL=DIR ... -- the 8C1N table from local copies of run dirs (run.log, identity.txt, mb.jsonl, cold.jsonl, cold/*.txt)
and the bw4 reads (DIR-bw-leader.txt / -follower.txt next to DIR): c1, c16 x3, c32 x2 (agg decode tok/s), colds as prompt tok / TTFT,
straights (coldnc), exactness (a1x / loadid32 vs a1m, cold text md5s), each group's H2D (four at once)."""
import glob, hashlib, json, os, re, sys

def rows(path):
    try:
        return [json.loads(l) for l in open(path) if l.strip()]
    except OSError:
        return []

def h2d(path):
    try:
        t = open(path).read()
    except OSError:
        return '-'
    one = [float(x) for x in re.findall(r'card \d+ h2d ([\d.]+)', t)]
    at = re.search(r'h2d at once ([\d.]+)', t)
    return '%s at once (alone %s)' % (at.group(1) if at else '?', '/'.join('%.1f' % x for x in one) if one else '?')

cols = []
for a in sys.argv[1:]:
    lab, d = a.split('=', 1)
    mb = {r.get('tag', '').replace('mx4tp8-', ''): r for r in rows(d + '/mb.jsonl')}
    cold = rows(d + '/cold.jsonl')
    ide = open(d + '/identity.txt').read() if os.path.exists(d + '/identity.txt') else ''
    c = {}
    c['c1 (tok/s)'] = '%.1f' % mb['c1-w0']['agg_dec_tps'] if 'c1-w0' in mb else '-'
    for n, g in (('c16', 3), ('c32', 2)):
        v = [mb['%s-u%d' % (n, i)]['agg_dec_tps'] for i in range(1, g + 1) if '%s-u%d' % (n, i) in mb]
        c['%s (tok/s)' % n] = ('%s (mean %.1f)' % (' / '.join('%.1f' % x for x in v), sum(v) / len(v))) if v else '-'
    for depth in (130000, 64000, 16000):
        v = ['%.0f' % (r['prompt_tokens'] / r['ttft']) for r in cold if r.get('depth') == depth and r.get('arm') in ('U1', 'U2') and r.get('ttft')]
        s = [('%.0f' % (r['prompt_tokens'] / r['ttft'])) for r in cold if r.get('depth') == depth and r.get('arm') == 'US' and r.get('ttft')]
        c['cold %dk (tok/s)' % (depth // 1000)] = ' / '.join(v) or '-'
        c['straight %dk (tok/s)' % (depth // 1000)] = ' / '.join(s) or '-'
    ex = []
    for k in ('a1x', 'loadid32-U'):
        m = re.search(r'^%s: ([A-Z]+): (\d+) of (\d+)' % re.escape(k), ide, re.M)
        ex.append('%s %s' % (k.split('-')[0], ('%s/%s %s' % (m.group(2), m.group(3), m.group(1))) if m else '?'))
    c['exact (vs a1m)'] = ', '.join(ex)
    md = []
    for f in sorted(glob.glob(d + '/cold/cold-*.txt')):
        md.append('%s %s' % (os.path.basename(f)[5:-4], hashlib.md5(open(f, 'rb').read()).hexdigest()[:8]))
    c['cold text md5'] = ' '.join(md) or '-'
    c['H2D leader group (GB/s)'] = h2d(d + '-bw-leader.txt')
    c['H2D follower group (GB/s)'] = h2d(d + '-bw-follower.txt')
    cols.append((lab, c))
keys = list(cols[0][1].keys()) if cols else []
print('| | ' + ' | '.join(l for l, _ in cols) + ' |')
print('|---|' + '---|' * len(cols))
for k in keys:
    print('| %s | ' % k + ' | '.join(c.get(k, '-') for _, c in cols) + ' |')
