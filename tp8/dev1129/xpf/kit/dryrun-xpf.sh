#!/bin/bash
# dryrun-xpf.sh (dev1129 XPF round 2; = round 1's dryrun-xkp.sh (kit/r1/) + lever XSP's start): the kit's workstation DRYRUN -- no ssh,
# no docker. Checks: the ctx (ship-xpf.sh DRYRUN=1: bin + lib md5, FROM the base); each XKP env differs from its node's env-s19-prb0.sh
# ONLY in IMG / IMGID / SET_SWITCHES (+ PPENV / ALLOWDIFF for -kp) with SET_SWITCHES = s19 + xpf_klist 0; each XSP env ONLY in IMG /
# IMGID / SET_SWITCHES / PPENV / ALLOWDIFF / LXFLAGS / FXFLAGS with SET_SWITCHES = s19 + xpf_klist 0 and ds41_wmk 19 -> 80019, PPENV =
# s19's + R4D_MXF_XSP=8 (and s19's RADIANCE_DS41_DSPARK_WIL=1 kept: the drafter's routed experts are moe_gemm_mxil, never XSP's MXF
# calls), ALLOWDIFF + env R4D_MXF_XSP, both nodes' --gpu-headroom-mib 288; the s19 form kept (RADIANCE_PP_PRB=0); the arms are JSON the
# switches take (xpf_klist 0 .. 127; ds41_wmk by libr4d's accept rule with its + 80000 bit); fill-imgid.sh DRYRUN=1. Prints DRYRUN OK
# or the first failure.
set -uo pipefail
K=$(dirname "$(readlink -f "$0")"); cd $K; fail() { echo "DRYRUN FAIL: $*"; exit 1; }
TAG=radiance-local:ds41-xpf-c0076490-a3889d6d
DRYRUN=1 bash ship-xpf.sh gpu02 | sed 's/^/  /' | head -1 || fail "ship-xpf.sh gpu02"
DRYRUN=1 bash ship-xpf.sh gpu02 > /dev/null || fail "ship-xpf.sh gpu02"
DRYRUN=1 bash ship-xpf.sh gpu03 > /dev/null || fail "ship-xpf.sh gpu03"
for n in gpu02 gpu03; do
  o=env-s19-prb0.sh.orig; [ $n = gpu03 ] && o=env-s19-prb0.sh.orig-gpu03
  for f in env-xkp-agx-$n.sh env-xkp-agx-kp-$n.sh env-xsp-agx-$n.sh; do
    bash -n $f || fail "$f syntax"
    TAG=$TAG python3 -I - "$o" "$f" <<'PY' || exit 1
import json, os, subprocess, sys
o, f = sys.argv[1], sys.argv[2]
def env(p):
    out = subprocess.run(['bash', '-c', 'set -a; . "%s"; env -0' % p], capture_output=True, env={'PATH': '/usr/bin:/bin'}).stdout
    return dict(kv.split('=', 1) for kv in out.decode().split('\0') if '=' in kv)
def bad(m): print('DRYRUN FAIL: %s: %s' % (f, m)); sys.exit(1)
a, b = env(o), env(f)
kp, xsp = '-kp-' in f, 'xsp' in f
allowed = {'IMG', 'IMGID', 'SET_SWITCHES'} | ({'PPENV', 'ALLOWDIFF'} if kp or xsp else set()) | ({'LXFLAGS', 'FXFLAGS'} if xsp else set())
diff = {k for k in set(a) | set(b) if a.get(k) != b.get(k)} - {'_', 'SHLVL', 'PWD', 'OLDPWD'}
if diff - allowed: bad('differs from %s in %s' % (o, sorted(diff - allowed)))
if b['IMG'] != os.environ['TAG']: bad('IMG %s' % b['IMG'])
sa, sb = json.loads(a['SET_SWITCHES']), json.loads(b['SET_SWITCHES'])
if sb.pop('xpf_klist', None) != 0: bad('SET_SWITCHES without xpf_klist 0')
if xsp:
    if sa.get('ds41_wmk') != 19 or sb.get('ds41_wmk') != 80019: bad('ds41_wmk %s -> %s (want 19 -> 80019)' % (sa.get('ds41_wmk'), sb.get('ds41_wmk')))
    sb['ds41_wmk'] = 19
if sa != sb: bad('SET_SWITCHES is not s19 + xpf_klist 0%s' % (' with ds41_wmk 80019' if xsp else ''))
pa, pb = a['PPENV'].split(), b['PPENV'].split()
if 'RADIANCE_PP_PRB=0' not in pb: bad('lost RADIANCE_PP_PRB=0')
if xsp:
    if pb != pa + ['R4D_MXF_XSP=8']: bad('PPENV is not s19 + R4D_MXF_XSP=8')
    if 'RADIANCE_DS41_DSPARK_WIL=1' not in pb: bad('without RADIANCE_DS41_DSPARK_WIL=1 the drafter would run moe_gemm_ggml forms; s19 has WIL')
    if b['ALLOWDIFF'] != a['ALLOWDIFF'] + ',env R4D_MXF_XSP': bad('ALLOWDIFF is not s19 + env R4D_MXF_XSP')
    if b['LXFLAGS'] != a['LXFLAGS'].replace('--gpu-headroom-mib 256', '--gpu-headroom-mib 288') or b['LXFLAGS'].count('--gpu-headroom-mib') != 1: bad('LXFLAGS')
    if b['FXFLAGS'] != a['FXFLAGS'] + ' --gpu-headroom-mib 288': bad('FXFLAGS')
    if any(x.startswith('RADIANCE_XPF') for x in pb): bad('an XPF env in the XSP start')
elif kp:
    if 'RADIANCE_XPF_KPRIO=1' not in pb or 'env RADIANCE_XPF_KPRIO' not in b['ALLOWDIFF'].split(','): bad('KPRIO')
elif any(x.startswith('RADIANCE_XPF') or x.startswith('R4D_MXF_XSP') for x in pb): bad('has an XPF / XSP env')
print('  %s: = %s + %s; IMGID %s' % (f, o, sorted(diff), b['IMGID']))
PY
  done
done
python3 -I - arms-xkp.txt arms-xsp.txt <<'PY' || exit 1
import json, sys
def wmk_ok(v):   # libr4d r4d_ds41_ggml.hip rad_fn4_accepts ds41_wmk (ds41-xpf-lib a3889d6d: value / 10000 <= 15)
    return (0 <= v <= 20) or (1 <= v % 100 <= 20 and (v // 100) % 100 <= 15 and v // 10000 <= 15 and v > 100 and ((v // 100) % 100 >= 1 or v // 10000 >= 1))
for p in sys.argv[1:]:
    for a in open(p).read().split():
        lab, js = a.split('=', 1); j = json.loads(js)
        if 'xkp' in p:
            v = j.get('xpf_klist')
            if set(j) != {'xpf_klist'} or not (isinstance(v, int) and 0 <= v <= 127): print('DRYRUN FAIL: arm %s' % a); sys.exit(1)
            print('  XKP arm %s: xpf_klist %d = paths %d, %d workgroup(s)' % (lab, v, v % 8, 1 + v // 8))
        else:
            v = j.get('ds41_wmk')
            if set(j) != {'ds41_wmk'} or v not in (19, 80019) or not wmk_ok(v): print('DRYRUN FAIL: arm %s' % a); sys.exit(1)
            print('  XSP arm %s: ds41_wmk %d = s19\'s 19 with lever XSP %s' % (lab, v, 'OFF (+ 80000)' if v >= 80000 else 'ON'))
PY
DRYRUN=1 bash fill-imgid.sh gpu02 | sed 's/^/  /'; DRYRUN=1 bash fill-imgid.sh gpu03 | sed 's/^/  /'
echo "  md5: ship-xpf.sh $(md5sum ship-xpf.sh | cut -c1-8), fill-imgid.sh $(md5sum fill-imgid.sh | cut -c1-8), arms-xkp.txt $(md5sum arms-xkp.txt | cut -c1-8), arms-xsp.txt $(md5sum arms-xsp.txt | cut -c1-8), $(for f in env-x*-agx*.sh; do echo -n "$f $(md5sum $f | cut -c1-8), "; done)ctx bin $(md5sum ../ctx/opt/radiance/bin/radiance | cut -c1-8), ctx libr4d $(md5sum ../ctx/opt/radiance/share/radiance-a8/kernels/libr4d.so 2>/dev/null | cut -c1-8)"
echo "DRYRUN OK (IMGID filled only after the ship: fill-imgid.sh NODE)"
