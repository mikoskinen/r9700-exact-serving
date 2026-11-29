#!/usr/bin/env python3
"""budget-p3k.py TAG... (P3K 29.11.2026) -- a card's VRAM for each node of a host-budget run (hostbud-p3k.sh: the engine's own budget on
fake devices of the R9700's 32,624 MiB) moved onto the cards by the per-term offsets of s19's card lines [log] against the same
program's host budget of s19's own two-node form (control c19, cut 10,31) [hb]: card term = host term + (s19 card - c19 host), the
leader's offsets for stage 0, the follower's for stages 1+. Needed for 'every expert resident' (pool 0) = the routed units a rank (the
start's 'routed expert units a rank' line x the slab strides: 4,177,920 / 5,222,400 B trunk halves, 4,702,208 B drafter) + the spare slab
(declare: 141,037,568 B leader, 94,011,392 B follower) + the KV floor (the budget's 'pool that pages RADIANCE_KV_TOKENS'). GiB."""
import re, sys, os
O = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out')
G = 2.0 ** 30; M = 2.0 ** 20
U = {'B': 1, 'KiB': 1024, 'MiB': M, 'GiB': G}
TERMS = ('already held', 'driver drift', 'activation arena', 'step staging', 'hardware queues', 'expert prefetch', 'static weights')
# s19's card lines [log] (gpu02 leader / gpu03 follower, engine logs of s19-prb0), bytes
CARD = {'lead': {'already held': 338.52 * M, 'activation arena': 2.10 * G, 'step staging': 950.89 * M, 'hardware queues': 105.96 * M,
                 'static weights': 3.37 * G, 'driver drift': 16 * M, 'expert prefetch': 0},
        'fol': {'already held': 326.16 * M, 'activation arena': 2.47 * G, 'step staging': 817.15 * M, 'hardware queues': 106.05 * M,
                'static weights': 2.99 * G, 'driver drift': 16 * M, 'expert prefetch': 0}}
SPARE = {'lead': 141037568, 'fol': 94011392}
def bud(path):
    t = open(path).read()
    a = t.index('I VRAM budget, per card'); b = t.index('vram_kv', a)
    blk = t[a:b]
    d = {}
    for k in TERMS + ('elastic', 'card total'):
        m = re.search(r'\n\s+%s\s+([\d.]+) (B|KiB|MiB|GiB)' % re.escape(k) if k != '--gpu-headroom-mib' else '', blk)
        d[k] = float(m.group(1)) * U[m.group(2)] if m else 0.0
    m = re.search(r'--gpu-headroom-mib\s+([\d.]+) (MiB|GiB)', blk); d['headroom'] = float(m.group(1)) * U[m.group(2)]
    m = re.search(r'KV floor is the pool that pages (\d+) tokens, ([\d.]+) (GiB|MiB)', t); d['kv_floor'] = float(m.group(2)) * U[m.group(3)]
    m = re.search(r'routed expert units a rank (\d+) trunk \((\d+) MoE layers x 384\) \+ (\d+) drafter', t)
    d['layers'] = int(m.group(2)); d['units'] = int(m.group(2)) * 192 * (4177920 + 5222400) + int(m.group(3)) * 4702208
    m = re.search(r'layer ranges RADIANCE_DS41_LAYERS=(\S+)', t); d['ranges'] = m.group(1) if m else '?'
    return d
ctl = {'lead': bud(os.path.join(O, 'bud-c19-r0.log')), 'fol': bud(os.path.join(O, 'bud-c19-r1.log'))}
off = {n: {k: CARD[n][k] - ctl[n][k] for k in TERMS} for n in ctl}
print('| node | layers (MoE) | static | arena | step staging | held + queues | elastic (card) | KV floor | experts all + spare | margin, pool 0 |')
print('|---|---|---:|---:|---:|---:|---:|---:|---:|---:|')
for tag in sys.argv[1:]:
    r = 0
    while os.path.exists(os.path.join(O, 'bud-%s-r%d.log' % (tag, r))):
        d = bud(os.path.join(O, 'bud-%s-r%d.log' % (tag, r))); n = 'lead' if r == 0 else 'fol'
        card = {k: d[k] + off[n][k] for k in TERMS}
        ela = d['card total'] - sum(card.values()) - d['headroom']
        need = d['units'] + SPARE[n] + d['kv_floor']
        print('| %s %d | %s (%d) | %.2f | %.2f | %.2f | %.2f | %.2f | %.2f | %.2f | %+.2f |' % (tag, r, d['ranges'], d['layers'],
              card['static weights'] / G, card['activation arena'] / G, card['step staging'] / G,
              (card['already held'] + card['hardware queues']) / G, ela / G, d['kv_floor'] / G, (d['units'] + SPARE[n]) / G, (ela - need) / G))
        r += 1
