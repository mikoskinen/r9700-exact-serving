#!/usr/bin/env python3
"""clientrate.py RUN_DIR [FAMILY=cell,cell ...] (DRAFTER round 126): the mb cells' token rate from the CLIENT side beside the
server's agg_dec_tps (radiance:decode_tokens_total delta / the mb window), per cell and per family mean:
  in-window: every request's streamed tokens (n - 1 after its first token) spread evenly over t_first..t_end, the part inside
             the mb window marks (reqs.jsonl ev 'mark' k 0 / 1) / the window;
  per-request (closed loop, k >= 1, max_tokens 512): cycle = t_end - t_send, decode = t_end - t_first, TTFT = t_first - t_send;
  whole cell: all streamed tokens / (last end - first send).
RUN_DIR = a tp8loop run dir with mb/<cell>-reqs.jsonl and mb.jsonl. Families default: each cell alone."""
import json, sys, os, statistics
d = sys.argv[1]
mbl = {}
for l in open(os.path.join(d, 'mb.jsonl')):
    try:
        x = json.loads(l); mbl[x['name']] = x
    except Exception:
        pass
fams = [a.split('=', 1) for a in sys.argv[2:]] or [[n, n] for n in mbl]
def cell(c):
    rs = [json.loads(l) for l in open(os.path.join(d, 'mb', c + '-reqs.jsonl'))]
    mk = {r['k']: r['t'] for r in rs if r.get('ev') == 'mark'}
    done = [r for r in rs if r.get('ev') == 'done' and not r.get('err') and r.get('t_first')]
    tok = 0.0
    for r in done:
        a, b, n = r['t_first'], r['t_end'], r['n'] - 1
        if b > a: tok += n * max(0.0, min(b, mk[1]) - max(a, mk[0])) / (b - a)
    win = mk[1] - mk[0]
    full = [r for r in done if r.get('k', 0) >= 1 and r.get('max_tokens') == 512 and r['n'] == 512]
    sends = [r['t'] for r in rs if r.get('ev') == 'send']
    whole = sum(r['n'] for r in done) / (max(r['t_end'] for r in done) - min(sends))
    m = mbl.get(c, {})
    return dict(agg=m.get('agg_dec_tps'), win=win, client=tok / win, nfull=len(full),
                cyc=statistics.mean(r['t_end'] - r['t_send'] for r in full) if full else float('nan'),
                dec=statistics.mean(r['t_end'] - r['t_first'] for r in full) if full else float('nan'),
                ttft=statistics.mean(r['t_first'] - r['t_send'] for r in full) if full else float('nan'), whole=whole)
for name, cs in fams:
    rows = []
    for c in cs.split(','):
        try: rows.append((c, cell(c)))
        except FileNotFoundError: print(f'{c}: no reqs file'); continue
    for c, r in rows:
        print(f'  {c:14s} window {r["win"]:5.1f} s | server agg {r["agg"]} | client in-window {r["client"]:7.1f} | whole cell {r["whole"]:6.1f} | '
              f'{r["nfull"]:3d} full requests: cycle {r["cyc"]:6.3f} s, decode {r["dec"]:6.3f} s, TTFT {r["ttft"]:5.3f} s')
    if rows:
        f = lambda k: statistics.mean(r[k] for _, r in rows if r[k] is not None)  # noqa: E731
        print(f'{name:16s} MEAN server agg {f("agg"):7.1f} | client in-window {f("client"):7.1f} | whole {f("whole"):6.1f} | cycle {f("cyc"):6.3f} | decode {f("dec"):6.3f} | TTFT {f("ttft"):5.3f}')
