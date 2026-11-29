#!/usr/bin/env python3
"""mkenv-all.py IN OUT TAG FORM[+FORM...] (dev1129 ALL 29.11.) -- one AgentX start's env file for the tp8-s4 kit's mx4-lq-run.sh =
the node's s19 env (IN = tp8-s4/kit/env-s19-prb0.sh, the handover's recommended form: PRB 0, pp_prb_x 0, KVRAM 3145728, KVIX
8388608, KV_TOKENS 12582912, HPM 28672, STEP_BT 1M) with IMG = TAG, IMGID = SETBYKIT (the driver puts each node's id in at the
start) and the start-time deltas of the named forms, each the track's own edit word for word:
  B    nothing more (the base start: every new switch unset = s19's program on the combined image)
  H    XPF's held start (xpf/kit/env-xsp-agx-NODE.sh): SET_SWITCHES + "xpf_klist": 0 (at its end) and ds41_wmk 19 -> 80019 (XSP off in force),
       PPENV + R4D_MXF_XSP=8, ALLOWDIFF + env R4D_MXF_XSP, --gpu-headroom-mib 256 -> 288 on the leader and 288 added on the follower
  PSR  KVS (kvs/kit/mk-env-psr.sh): both RADIANCE_KVRAM_SLOT_TOKENS=3145728 -> 1081344, PPENV + RADIANCE_KVRAM_PSR=1, ALLOWDIFF + env
       RADIANCE_KVRAM_PSR
  C2 / C  PRB (prb/kit/env-prbC2.sh / C): RADIANCE_STEP_BT_TOKENS=1048576 -> 262144 / 131072
  L    PRB lever LLP (env-prbL.sh): C2 + RADIANCE_STEP_BT_LANE_TOKENS=131072,0 + RADIANCE_PP_LONG_LANE=1 right behind the BT word
  P    PRB lever PLG's start (env-prbP.sh): RADIANCE_PP_PRB=0 -> 1;  PB = P + RADIANCE_PP_PRB_KEEP_FROM=20 behind it (lever PHK)
Forms join with '+' (e.g. PSR+L) for a later combined start; each delta refuses an IN that lacks its anchor (exactly once).
Prints the changed words against IN (tr ' ' '\\n' form, as prbagx.sh checks)."""
import re, sys

IN, OUT, TAG, FORMS = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4].split('+')
txt = open(IN).read()


def sub1(pat, rep, s, n=1, flags=re.M):
    k = len(re.findall(pat, s, flags))
    if k != n:
        sys.exit('mkenv-all: %r found %d times in %s, want %d' % (pat, k, IN, n))
    return re.sub(pat, rep, s, flags=flags)


txt = sub1(r'^export IMG=radiance-local:ds41-dev-kvix-b9edb704$', 'export IMG=' + TAG, txt)
txt = sub1(r'^export IMGID=[0-9a-f]{12}$', 'export IMGID=SETBYKIT', txt)
for f in FORMS:
    if f == 'B':
        pass
    elif f == 'H':
        txt = sub1(r'(^export SET_SWITCHES=.*)\\\}$', r'\1\\,\\ \\"xpf_klist\\":\\ 0\\}', txt)
        txt = sub1(r'(\\"ds41_wmk\\":\\ )19(\\,)', r'\g<1>80019\2', txt)
        txt = sub1(r'(^export PPENV=.*)$', r'\1\\ R4D_MXF_XSP=8', txt)
        txt = sub1(r'(^export ALLOWDIFF=.*)$', r'\1\\,env\\ R4D_MXF_XSP', txt)
        txt = sub1(r'(^export LXFLAGS=.*--gpu-headroom-mib\\ )256$', r'\g<1>288', txt)
        txt = sub1(r'(^export FXFLAGS=.*)$', r'\1\\ --gpu-headroom-mib\\ 288', txt)
    elif f == 'PSR':
        txt = sub1(r'RADIANCE_KVRAM_SLOT_TOKENS=3145728', 'RADIANCE_KVRAM_SLOT_TOKENS=1081344', txt, n=2)
        txt = sub1(r'(^export PPENV=.*)$', r'\1\\ RADIANCE_KVRAM_PSR=1', txt)
        txt = sub1(r'(^export ALLOWDIFF=.*)$', r'\1\\,env\\ RADIANCE_KVRAM_PSR', txt)
    elif f in ('C2', 'C', 'L'):
        t = {'C2': '262144', 'L': '262144', 'C': '131072'}[f]
        tail = r'\\ RADIANCE_STEP_BT_LANE_TOKENS=131072\\,0\\ RADIANCE_PP_LONG_LANE=1' if f == 'L' else ''
        txt = sub1(r'RADIANCE_STEP_BT_TOKENS=1048576(\\ )', 'RADIANCE_STEP_BT_TOKENS=' + t + tail + r'\1', txt)
    elif f in ('P', 'PB'):
        tail = r'\\ RADIANCE_PP_PRB_KEEP_FROM=20' if f == 'PB' else ''
        txt = sub1(r'RADIANCE_PP_PRB=0(\\ )', 'RADIANCE_PP_PRB=1' + tail + r'\1', txt)
    else:
        sys.exit('mkenv-all: unknown form ' + f)
open(OUT, 'w').write(txt)
a = open(IN).read().replace(' ', '\n').split('\n')
b = txt.replace(' ', '\n').split('\n')
import difflib
d = [l for l in difflib.unified_diff(a, b, lineterm='', n=0) if l[:1] in '+-' and not l.startswith(('+++', '---'))]
print(' '.join(d))
