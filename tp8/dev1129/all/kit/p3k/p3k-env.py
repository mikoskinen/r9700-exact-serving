#!/usr/bin/env python3
"""p3k-env.py OUTDIR [STAGE=K=V | STAGE=-K | ALL=K=V ...] (P3K 29.11.2026) -- the three stages' docker --env-files of the twelve-card chain
on the AgentX s19 form (handover section 2: env-s19-prb0.sh; ref19/ = run s19-prb0's run-used deepseek.env of each node + the kit's PPENV,
later keys winning as docker -e does), with P3's chain edits (tp8/p3/kit/p3-env.py) and FORM's:
  P3 chain edits: RADIANCE_VRAM_EXPERTS_FIRST + RADIANCE_DRAFT_COLD unset (pool 0 fits only with the lender split, P3 section 4),
    RADIANCE_PP_CHAIN_LINK=shm, NODE_IDLE_PARTS=1 (log only), POST_PHASES=1 on the leader (log only), RADIANCE_DS41_SPHC_X2=1 on 1 / 2.
  FORM=R (default): RADIANCE_DS41_RSA=0 on EVERY stage -- RSA's declare costs +0.59 / +0.50 GiB a gpu03 card (host budgets) and the
    gpu03 stages then hold every expert (S2) / all but ~225 MiB a rank (S1); a stage at RSA=0 refuses an fn4 ds41_sphc_attn with bits
    64 / 128 (deepseek41.cpp switch check), so the leader's RSA could not be engaged either: off there too. NOT like for like with s19,
    whose runs issued RSA on both nodes (engine logs: 'lever RSA ... + 192', 192 SP passes; the pair measured RSA cold +4-5 % at
    64k / 130k): FORM R trades RSA's prefill share for expert residency. Sidecars: the leader keeps s19's p108-rsa-w8s-mx4-1028.rad (its
    twins; slices unread at RSA=0), the gpu03 stages gpu03's plain twin file p30t-i8-w8s-mx4.rad (every layer's twins: the stages hold
    7-34, gpu03's p108 file only 10-31).
  FORM=S19: s19's values on every stage (RSA=1); gpu03 needs data-0735.sh's sidecar (slices 7-19) first; RSA engages on all three
    once fn4 ds41_sphc_attn carries 64 (rank 1) + 128 (ranks 0, 2) = 195 (RSA-ON-P3.md); S1 / S2 then short 0.81 / 0.43 GiB a card.
RADIANCE_WEIGHT_SIDECAR per stage (/models/<file>); RADIANCE_PP_ALLOW_DIFF = s19's list + every key two stages hold differently.
Prints each file's key count and the keys that differ between the stages."""
import os, sys
K = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(K, 'ref19')
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
form = os.environ.get('FORM', 'R')
def load(f):
    d = {}
    for line in open(os.path.join(R, f)):
        line = line.rstrip('\n')
        if line and not line.startswith('#') and '=' in line:
            k, v = line.split('=', 1); d[k] = v
    return d
BANDS_OFF = ('RADIANCE_PP_BAND', 'RADIANCE_PP_TAIL_BAND', 'RADIANCE_PP_BAND_MAX_ROWS', 'RADIANCE_PP_BAND_LEND', 'RADIANCE_PP_RBAND_EVERY',
             'RADIANCE_DS41_PP_BAND', 'RADIANCE_DS41_PP_TBAND', 'RADIANCE_DS41_PP_TBAND_COPY', 'RADIANCE_DS41_PP_RBAND')
pp = load('ppenv-s19.txt')
st = []
for s in range(3):
    d = load('lead-run-used.env' if s == 0 else 'fol-run-used.env'); d.update(pp); st.append(d)
for s, d in enumerate(st):
    for k in ('RADIANCE_VRAM_EXPERTS_FIRST', 'RADIANCE_DRAFT_COLD'):
        d.pop(k, None)
    d['RADIANCE_PP_CHAIN_LINK'] = 'shm'
    d['RADIANCE_PP_NODE_IDLE_PARTS'] = '1'
    if s == 0: d['RADIANCE_PP_POST_PHASES'] = '1'
    else: d['RADIANCE_DS41_SPHC_X2'] = '1'
    d['RADIANCE_PP_PRB'] = '0'   # s19's; a chain stage refuses 1 (P3K)
    for k in BANDS_OFF: d.pop(k, None)   # P3K: a chain runs no band / tail band / reverse band (the leader takes none)
    if form == 'R': d['RADIANCE_DS41_RSA'] = '0'
    if s == 0: d['RADIANCE_WEIGHT_SIDECAR'] = '/models/p108-rsa-w8s-mx4-1028.rad'
    elif form == 'R': d['RADIANCE_WEIGHT_SIDECAR'] = '/models/p30t-i8-w8s-mx4.rad'
    else: d['RADIANCE_WEIGHT_SIDECAR'] = '/models/p108-rsa-w8s-mx4-0735.rad'
for it in sys.argv[2:]:
    who, kv = it.split('=', 1)
    for s in (range(3) if who == 'ALL' else [int(who)]):
        if kv.startswith('-') and '=' not in kv: st[s].pop(kv[1:], None)
        else:
            k, v = kv.split('=', 1); st[s][k] = v
base_ad = open(os.path.join(R, 'allowdiff-s19.txt')).read().strip().split(',')
extra = sorted({'env ' + k for k in set(st[0]) | set(st[1]) | set(st[2]) if len({d.get(k) for d in st}) > 1} |
               {'option --gpu-headroom-mib', 'option --host-pool-mib', 'env file RADIANCE_WEIGHT_SIDECAR'})
ad = ','.join(base_ad + [e for e in extra if e not in base_ad])
for s, d in enumerate(st):
    d['RADIANCE_PP_ALLOW_DIFF'] = ad
    with open(os.path.join(out, 'stage%d.env' % s), 'w') as f:
        for k, v in d.items(): f.write('%s=%s\n' % (k, v))
    print('%s/stage%d.env: %d keys (FORM %s), sidecar %s' % (out, s, len(d), form, d['RADIANCE_WEIGHT_SIDECAR']))
print('the stages differ in: %s' % (', '.join(sorted(e[4:] for e in extra if e.startswith('env '))) or 'nothing'))
