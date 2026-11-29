#!/usr/bin/env python3
"""mkenv-p3k.py OUT RANK [K=V | -K ...] (P3K 29.11.2026): one chain stage's env file on the AgentX s19 form (handover section 2:
env-s19-prb0.sh, the run s19-prb0's run-used deepseek.env + the kit's PPENV, later keys win as docker -e does) with P3's chain edits
(tp8/p3/kit/p3-env.py): RADIANCE_VRAM_EXPERTS_FIRST and RADIANCE_DRAFT_COLD unset, RADIANCE_PP_CHAIN_LINK=shm, NODE_IDLE_PARTS=1,
POST_PHASES=1 on the leader, RADIANCE_DS41_SPHC_X2=1 on stages 1 / 2; then the edits given (K=V sets, -K unsets).
RANK 0 = the leader (gpu02's run-used env), 1 / 2 = gpu03's."""
import sys, os
H = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(H, '..', 'ref19')
out, rank = sys.argv[1], int(sys.argv[2])
BANDS_OFF = ('RADIANCE_PP_BAND', 'RADIANCE_PP_TAIL_BAND', 'RADIANCE_PP_BAND_MAX_ROWS', 'RADIANCE_PP_BAND_LEND', 'RADIANCE_PP_RBAND_EVERY',
             'RADIANCE_DS41_PP_BAND', 'RADIANCE_DS41_PP_TBAND', 'RADIANCE_DS41_PP_TBAND_COPY', 'RADIANCE_DS41_PP_RBAND')
d = {}
for line in open(os.path.join(R, 'gpu02' if rank == 0 else 'gpu03', 'run-used/deepseek/deepseek.env')):
    line = line.rstrip('\n')
    if line and not line.startswith('#') and '=' in line:
        k, v = line.split('=', 1); d[k] = v
for line in open(os.path.join(H, 'ppenv-s19.txt')):
    line = line.strip()
    if '=' in line:
        k, v = line.split('=', 1); d[k] = v
if os.environ.get('P3K_NOCHAIN') != '1':   # P3K_NOCHAIN=1: s19's own two-node form (the controls)
    for k in ('RADIANCE_VRAM_EXPERTS_FIRST', 'RADIANCE_DRAFT_COLD'):
        d.pop(k, None)
    d['RADIANCE_PP_CHAIN_LINK'] = 'shm'
    for k in BANDS_OFF: d.pop(k, None)   # P3K: a chain runs no band / tail band / reverse band
    d['RADIANCE_PP_NODE_IDLE_PARTS'] = '1'
    if rank == 0: d['RADIANCE_PP_POST_PHASES'] = '1'
    else: d['RADIANCE_DS41_SPHC_X2'] = '1'
# s19's allow-diff list (the kit's ALLOWDIFF) + the keys the chain's stages hold differently (P3's p3-env.py rule)
ad = open(os.path.join(H, 'allowdiff-s19.txt')).read().strip()
extra = ['env RADIANCE_DS41_SPHC_X2', 'env RADIANCE_PP_POST_PHASES', 'env RADIANCE_DRAFT_FORCE_AL', 'env RADIANCE_SPEC_DECODE_METRICS',
         'option --gpu-headroom-mib', 'option --host-pool-mib', 'env RADIANCE_PP_PRB', 'env RADIANCE_PP_COLOC_AFTER', 'env RADIANCE_PP_COLOC_DIR']
d['RADIANCE_PP_ALLOW_DIFF'] = ','.join([ad] + [e for e in extra if e not in ad.split(',')])
for e in sys.argv[3:]:
    if e.startswith('-') and '=' not in e: d.pop(e[1:], None)
    else:
        k, v = e.split('=', 1); d[k] = v
with open(out, 'w') as f:
    for k, v in d.items(): f.write('%s=%s\n' % (k, v))
print('%s: %d keys' % (out, len(d)))
