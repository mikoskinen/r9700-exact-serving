#!/usr/bin/env python3
# mkenv-xsp.py (dev1129 XPF round 2): writes env-xsp-agx-NODE.sh from NODE's env-s19-prb0.sh (kept here as env-s19-prb0.sh.orig /
# .orig-gpu03) and re-points env-xkp-agx*-NODE.sh at the combined image. XSP form = s19 with ONLY: IMG / IMGID (the combined image),
# SET_SWITCHES + "xpf_klist": 0 and ds41_wmk 19 -> 80019 (lever XSP off in force at start: the SELFREF a1 is the served launches),
# PPENV + R4D_MXF_XSP=8 (both nodes: 8 slots of the default 3328 KiB = 26.0 MiB a card), ALLOWDIFF + env R4D_MXF_XSP, and both nodes'
# --gpu-headroom-mib 256 -> 288 (the slots + the tapes' larger argument blocks out of the slab: 26.0 + <= 3.2 MiB a card, see STATE).
import json, os, re, subprocess, sys
K = os.path.dirname(os.path.abspath(__file__))
IMG = sys.argv[1]
def q(v): return subprocess.run(['bash', '-c', 'printf %q "$1"', '_', v], capture_output=True, text=True).stdout
def load(p): return [l.rstrip('\n') for l in open(p)]
def val(line):
    k, v = line[len('export '):].split('=', 1)
    return k, subprocess.run(['bash', '-c', 'eval "x=$1"; printf %s "$x"', '_', v], capture_output=True, text=True).stdout
def write(path, head, lines, edit):
    out = list(head)
    for l in lines:
        if not l.startswith('export '): continue
        k, v = val(l)
        nv = edit(k, v)
        out.append('export %s=%s' % (k, q(nv)) if nv != v else l)
    open(path, 'w').write('\n'.join(out) + '\n')
for node, orig in (('gpu02', 'env-s19-prb0.sh.orig'), ('gpu03', 'env-s19-prb0.sh.orig-gpu03')):
    L = load(os.path.join(K, orig))
    def ex(k, v):
        if k == 'IMG': return IMG
        if k == 'IMGID': return 'FILL_AFTER_SHIP'
        if k == 'SET_SWITCHES':
            j = json.loads(v); assert j['ds41_wmk'] == 19; j['ds41_wmk'] = 80019; j['xpf_klist'] = 0
            return json.dumps(j)
        if k == 'PPENV': return v + ' R4D_MXF_XSP=8'
        if k == 'ALLOWDIFF': return v + ',env R4D_MXF_XSP'
        if k == 'LXFLAGS': assert v.count('--gpu-headroom-mib 256') == 1; return v.replace('--gpu-headroom-mib 256', '--gpu-headroom-mib 288')
        if k == 'FXFLAGS': assert 'headroom' not in v; return v + ' --gpu-headroom-mib 288'
        return v
    write(os.path.join(K, 'env-xsp-agx-%s.sh' % node), [
        '# env-xsp-agx-%s.sh (dev1129 XPF round 2, lever XSP) = %s (%s\'s env-s19-prb0.sh, the handover\'s AgentX form) with ONLY:' % (node, orig, node),
        '# IMG / IMGID = the combined XPF image (ship-xpf.sh, fill-imgid.sh), SET_SWITCHES + "xpf_klist": 0 and ds41_wmk 80019 (= s19\'s 19 +',
        '# 80000: lever XSP OFF in force at start; the arms set 19 = on), PPENV + R4D_MXF_XSP=8, ALLOWDIFF + env R4D_MXF_XSP, and',
        '# --gpu-headroom-mib 288 on both nodes (s19: 256) -- the 26.0 MiB of slots + <= 3.2 MiB of larger tape blocks a card come out of the slab.'], L, ex)
    # the XKP files: only the image tag changes (the round-1 kit's form otherwise)
    for f in ('env-xkp-agx-%s.sh' % node, 'env-xkp-agx-kp-%s.sh' % node):
        p = os.path.join(K, f); X = load(p)
        head = [l for l in X if l.startswith('#')]
        head = [h for h in head if not h.startswith('# round 2:')] + ['# round 2: IMG = the combined XPF image %s (XKP core + XSP lib; R4D_MXF_XSP unset = the base lib\'s launches), shipped by ship-xpf.sh.' % IMG]
        write(p, head, X, lambda k, v: IMG if k == 'IMG' else v)
print('ok')
