#!/usr/bin/env python3
"""p3-env.py OUTDIR [STAGE=K=V ...] [STAGE=-K ...] [ALL=K=V ...] (P3 build, 26.11.2026) -- the three stages' docker --env-files of
the twelve-card chain, START 34's environment with P3's edits, one file a stage: OUTDIR/stage0.env (gpu02, the leader), stage1.env
(gpu03 root-port cards), stage2.env (gpu03 switch cards).

Base (as twelve-card prep tools/mkenv.py composes a pair node: the run's deepseek.env, then the node's PPENV in order):
  stage 0  ref34/lead-env-file.env + ref34/lead-ppenv.txt   (START 34's leader, gpu02)
  stage 1  ref34/fol-env-file.env  + ref34/fol-ppenv.txt    (START 34's follower, gpu03)
  stage 2  the same as stage 1
P3's edits on every stage (the start form of BUILD-PLAN-3STAGE step 7 and PRICING 4 / 6b, host-declared in tp8/p3/hostdg):
  - RADIANCE_VRAM_EXPERTS_FIRST unset: every expert resident at --host-pool-mib 0 fits only with the lender split (VEF + pool 0
    is short by the spare slab: 242 MiB leader, 161 MiB a gpu03 stage; budget-p3.py)
  - RADIANCE_DRAFT_COLD unset (DCH: the leader holds the drafter's 384 units on the card, +2.99 GiB room left without it)
  - RADIANCE_PP_CHAIN_LINK=shm on every stage (the link between the two gpu03 stages: shared rings in /dev/shm/p3ring, p3-stage.sh
    mounts it; P3 round 2 -- kernel TCP over loopback measured 3.4-3.9 GB/s on the workstation; edit '1=..=tcp 2=..=tcp' for it)
  - log-only reads (node-own keys, no byte changes): RADIANCE_PP_NODE_IDLE_PARTS=1 on every stage (rank 0's card time by part kind:
    which stage binds, the lane step by stage), RADIANCE_PP_POST_PHASES=1 on the leader (its decode chain by phase: the drafter's ms)
  - RADIANCE_PP_ALLOW_DIFF = START 34's list + 'option --gpu-headroom-mib' (the stages' own budgets) + every key a STAGE= edit
    makes differ (so a per-stage RADIANCE_DS41_TWIN=0 starts)
Per-stage edits: '1=RADIANCE_DS41_TWIN=0' (stage 1 only), '2=-RADIANCE_PP_NODE_IDLE' (unset on stage 2), 'ALL=K=V' (every stage),
'0=K=V' (the leader). P3 round 2: RADIANCE_DS41_SPHC_X2=1 on stages 1 and 2 (review F6); 'ALL=RADIANCE_PP_CHAIN_PRE_ISSUE=1' is
review F7's arm (off by default).
Prints each file's key count and the keys that differ between the stages.
"""
import os, sys

REF = '/home/mikoskinen/gpu/ds41/tp8/twelve-card-prep-1126/ref34'
out = sys.argv[1]
os.makedirs(out, exist_ok=True)

def load(envfile, ppenv):
    d = {}
    for path in (envfile, ppenv):
        for line in open(path):
            line = line.rstrip('\n').strip() if path == ppenv else line.rstrip('\n')
            if not line or line.startswith('#') or '=' not in line:
                continue
            k, v = line.split('=', 1)
            d[k] = v
    return d

st = [load(REF + '/lead-env-file.env', REF + '/lead-ppenv.txt'),
      load(REF + '/fol-env-file.env', REF + '/fol-ppenv.txt'),
      load(REF + '/fol-env-file.env', REF + '/fol-ppenv.txt')]
for d in st:
    for k in ('RADIANCE_VRAM_EXPERTS_FIRST', 'RADIANCE_DRAFT_COLD'):
        d.pop(k, None)
    d['RADIANCE_PP_CHAIN_LINK'] = 'shm'
    d['RADIANCE_PP_NODE_IDLE_PARTS'] = '1'   # the parts' card time by kind (log only): which stage binds, lane step by stage
st[0]['RADIANCE_PP_POST_PHASES'] = '1'       # the leader's decode chain by phase (log only): the drafter's ms a lane step
# review F6 (P3 round 2): a gpu03 stage's range end (S1's layer 13 into 14, ...) keeps SP with the row-sharded X2 send (P36, exact by
# construction; START 34's follower ended at 32 under SPHC_X1 only)
for d in st[1:]:
    d['RADIANCE_DS41_SPHC_X2'] = '1'
for it in sys.argv[2:]:
    who, kv = it.split('=', 1)
    targets = range(3) if who == 'ALL' else [int(who)]
    for s in targets:
        if kv.startswith('-') and '=' not in kv:
            st[s].pop(kv[1:], None)
        else:
            k, v = kv.split('=', 1)
            st[s][k] = v
# the keys any two stages hold differently beyond START 34's own leader / follower differences go into the allow-diff list (review
# F12: a leader-only '0=K=V' edit too, not only stage 1 vs 2)
base_ad = open(REF + '/allowdiff-start34.txt').read().strip()
extra = set()
for k in set(st[0]) | set(st[1]) | set(st[2]):
    if len({d.get(k) for d in st}) > 1:
        extra.add('env ' + k)
ad = base_ad + ',option --gpu-headroom-mib' + ''.join(',' + e for e in sorted(extra) if e not in base_ad.split(','))
for s, d in enumerate(st):
    d['RADIANCE_PP_ALLOW_DIFF'] = ad
    with open(os.path.join(out, 'stage%d.env' % s), 'w') as f:
        for k, v in d.items():
            f.write('%s=%s\n' % (k, v))
    print('%s/stage%d.env: %d keys' % (out, s, len(d)))
print('the stages differ in (allow-diff beyond START 34): %s' % (', '.join(sorted(e[4:] for e in extra if e not in base_ad.split(','))) or 'nothing'))
