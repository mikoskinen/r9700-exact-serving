#!/usr/bin/env python3
# mut-xsp.py SCRATCH (dev1129 XPF round 2): four mutations of lever XSP's kernel code (r4d_moe_mxf.hip), each in its own copy of
# the lib tree's libr4d / abi / tests/r4d_emu under SCRATCH, run by emu-xsp.sh at S 8 XB 8; each must FAIL r4d_emu_mxfxsp.
import os, shutil, subprocess, sys
SRC = os.path.expanduser('~/gpu/ds41/exl3/radiance-xpf-lib'); TOOLS = os.path.dirname(os.path.abspath(__file__))
S = sys.argv[1]
M = {
 'm1-copy-tail-lost': ('if (ch % x.xb != r) continue;\n                const uint64_t nb = len - o < 65536 ? len - o : 65536;',
                       'if (ch % x.xb != r) continue;\n                const uint64_t nb = (len - o < 65536 ? len - o : 65536) - (o + 65536 >= len ? 16 : 0);'),
 'm2-plan-one-more-in-A': ('return xsp_bsum(c, red) < x.S;', 'return xsp_bsum(c, red) <= x.S;'),
 'm3-d-plane-not-copied': ('if (j && (!dq || !xsp_in(x, (uint64_t)dq))) continue;', 'if (j) continue;'),
 'm4-rowless-candidate': ('if (e < 0 || e >= x.ne || cnt <= 0 || !w || !xsp_in(x, w)) return false;',
                          'if (e < 0 || e >= x.ne || !w || !xsp_in(x, w)) return false;'),
}
res = {}
for name, (old, new) in M.items():
    d = os.path.join(S, name); shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
    for sub in ('libr4d', 'abi', 'tests/r4d_emu'):
        shutil.copytree(os.path.join(SRC, sub), os.path.join(d, sub))
    p = os.path.join(d, 'libr4d/r4d_moe_mxf.hip'); s = open(p).read()
    assert s.count(old) == 1, name
    open(p, 'w').write(s.replace(old, new))
    o = os.path.join(d, 'build'); os.makedirs(o)
    r = subprocess.run(['bash', os.path.join(TOOLS, 'emu-xsp.sh'), d], env=dict(os.environ, O=o, RUNS='R4D_MXF_XSP=8 R4D_MXF_XSP_XB=8'),
                       capture_output=True, text=True)
    last = [l for l in r.stdout.splitlines() if l.startswith('run ')]
    res[name] = last[0] if last else r.stdout[-400:]
    print(name, '->', res[name], flush=True)
caught = sum(1 for v in res.values() if ' 0 failure(s)' not in v and 'failure(s)' in v)
print('mutations caught %d / %d' % (caught, len(M)))
