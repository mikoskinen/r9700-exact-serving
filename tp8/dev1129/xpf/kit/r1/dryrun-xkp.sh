#!/bin/bash
# dryrun-xkp.sh (dev1129 XPF 29.11.): the XKP kit's workstation DRYRUN -- no ssh, no docker. Checks: the ctx (ship-xkp.sh DRYRUN=1), each
# env file parses and differs from its node's env-s19-prb0.sh ONLY in IMG / IMGID / SET_SWITCHES (+ PPENV / ALLOWDIFF for -kp), its
# SET_SWITCHES is JSON with xpf_klist 0 and every other key as s19's, the s19 form kept (RADIANCE_PP_PRB=0 in PPENV), the arms are JSON
# with xpf_klist values the switch takes (0 .. 127), fill-imgid.sh DRYRUN=1. Prints DRYRUN OK or the first failure.
set -uo pipefail
K=$(dirname "$(readlink -f "$0")"); cd $K; fail() { echo "DRYRUN FAIL: $*"; exit 1; }
DRYRUN=1 bash ship-xkp.sh gpu02 > /dev/null || fail "ship-xkp.sh gpu02"
DRYRUN=1 bash ship-xkp.sh gpu03 > /dev/null || fail "ship-xkp.sh gpu03"
for n in gpu02 gpu03; do
  o=env-s19-prb0.sh.orig; [ $n = gpu03 ] && o=env-s19-prb0.sh.orig-gpu03
  for f in env-xkp-agx-$n.sh env-xkp-agx-kp-$n.sh; do
    bash -n $f || fail "$f syntax"
    python3 -I - "$o" "$f" <<'PY' || exit 1
import json, shlex, subprocess, sys
o, f = sys.argv[1], sys.argv[2]
def env(p):
    out = subprocess.run(['bash', '-c', 'set -a; . "%s"; env -0' % p], capture_output=True, env={'PATH': '/usr/bin:/bin'}).stdout
    return dict(kv.split('=', 1) for kv in out.decode().split('\0') if '=' in kv)
a, b = env(o), env(f)
kp = '-kp-' in f
allowed = {'IMG', 'IMGID', 'SET_SWITCHES'} | ({'PPENV', 'ALLOWDIFF'} if kp else set())
diff = {k for k in set(a) | set(b) if a.get(k) != b.get(k)} - {'_', 'SHLVL', 'PWD', 'OLDPWD'}
if diff - allowed: print('DRYRUN FAIL: %s differs from %s in %s' % (f, o, sorted(diff - allowed))); sys.exit(1)
if b['IMG'] != 'radiance-local:ds41-xpf-xkp-c0076490': print('DRYRUN FAIL: %s IMG %s' % (f, b['IMG'])); sys.exit(1)
sa, sb = json.loads(a['SET_SWITCHES']), json.loads(b['SET_SWITCHES'])
if sb.pop('xpf_klist', None) != 0 or sa != sb: print('DRYRUN FAIL: %s SET_SWITCHES is not s19 + xpf_klist 0' % f); sys.exit(1)
pp = b['PPENV'].split()
if 'RADIANCE_PP_PRB=0' not in pp: print('DRYRUN FAIL: %s lost RADIANCE_PP_PRB=0' % f); sys.exit(1)
if kp and ('RADIANCE_XPF_KPRIO=1' not in pp or 'env RADIANCE_XPF_KPRIO' not in b['ALLOWDIFF'].split(',')): print('DRYRUN FAIL: %s KPRIO' % f); sys.exit(1)
if not kp and any(x.startswith('RADIANCE_XPF') for x in pp): print('DRYRUN FAIL: %s has an XPF env' % f); sys.exit(1)
print('  %s: = %s + %s; IMGID %s' % (f, o, sorted(diff), b['IMGID']))
PY
  done
done
python3 -I - arms-xkp.txt <<'PY' || exit 1
import json, sys
for a in open(sys.argv[1]).read().split():
    lab, js = a.split('=', 1); j = json.loads(js)
    v = j.get('xpf_klist')
    if set(j) != {'xpf_klist'} or not (isinstance(v, int) and 0 <= v <= 127): print('DRYRUN FAIL: arm %s' % a); sys.exit(1)
    print('  arm %s: xpf_klist %d = paths %d, %d workgroup(s)' % (lab, v, v % 8, 1 + v // 8))
PY
DRYRUN=1 bash fill-imgid.sh gpu02 | sed 's/^/  /'; DRYRUN=1 bash fill-imgid.sh gpu03 | sed 's/^/  /'
echo "  md5: ship-xkp.sh $(md5sum ship-xkp.sh | cut -c1-8), fill-imgid.sh $(md5sum fill-imgid.sh | cut -c1-8), arms-xkp.txt $(md5sum arms-xkp.txt | cut -c1-8), $(for f in env-xkp-agx*.sh; do echo -n "$f $(md5sum $f | cut -c1-8), "; done)ctx bin $(md5sum ../ctx/opt/radiance/bin/radiance | cut -c1-8)"
echo "DRYRUN OK (IMGID filled only after the ship: fill-imgid.sh NODE)"
