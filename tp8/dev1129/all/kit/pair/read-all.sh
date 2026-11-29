#!/bin/bash
# read-all.sh RUN (dev1129 ALL 29.11.; = prb/kit/readprb.sh + the KVS / XPF readings): the read of one agx-all.sh start, zero card: copies
# (read-only scp) the leader / follower engine logs, run.log, identity.txt, id/a1.jsonl and marks.jsonl into pair/runs/RUN/, then prints
#   identity: this start's a1 texts vs s19-prb0's a1 texts (the base image's program; the combined lib's 4 fused gate_up MXF kernels compile
#     differently with unchanged source -> IDENTICAL is required), the harness's a1-vs-ref / variant lines (H: k / x vs the start's a1)
#   power + budget: the cap line, 'vram split' / budget experts / kv cache / step staging a node (s19: leader experts 19.95 GiB, kv 3.60)
#   each lever's own quantity: PSR (start line, 'kvram at the stop' PSR part, decode rows not wholly resident), SBT / SBF / LLP (slabs,
#     'lever SBT at the stop', 'lever LLP-H ... over the run'), PLG / PHK (lines, memory healthy), XKP ('lever XKP ... link-copy kernels',
#     'prefill stager (lever XKP's reading)'), XSP ('libr4d: lever XSP' slot lines, 'leader node tapes ... refused' = the validity gate,
#     'cannot be recorded'), least free VRAM a card (NODE_IDLE lines)
#   per arm (marks agx-<arm>): the client's numbers (~/gpu/agentx/runs/RUN-<arm>/c32/artifacts/profile_export_console.txt) and
#     prb/tools/prbcost.py's PRB held %, residency and decode_tps by run count.
# References at 210 W / -50 mV only: s19 206.5 out tok/s / 473 req, ITL 93.5 ms, TTFT p50 / p90 1.91 / 16.55 s; s21 189.1 / 456 (the noise
# width); prbcost on s19: resident 60.4 %, decode_tps 164 (219 at run >= 25). At another cap: this cap's FORM B start.
set -uo pipefail
RUN=${1:?RUN}; K=$(cd "$(dirname "$0")" && pwd); L=$K/runs/$RUN; R=gpu/ds41/exl3-test/runs/xdsm/tp8loop/$RUN; S19=gpu/ds41/exl3-test/runs/xdsm/tp8loop/s19-prb0
mkdir -p $L/gpu02 $L/gpu03
for f in engine-deepseek-p1.log.gz run.log marks.jsonl identity.txt id/a1.jsonl; do scp -q gpu02:$R/$f $L/gpu02/ 2>/dev/null; done
for f in engine-deepseek-fol-p1.log.gz run.log; do scp -q gpu03:$R/$f $L/gpu03/ 2>/dev/null; done
[ -s $L/s19-a1.jsonl ] || scp -q gpu02:$S19/id/a1.jsonl $L/s19-a1.jsonl 2>/dev/null
LG=$L/gpu02/engine-deepseek-p1.log.gz; FG=$L/gpu03/engine-deepseek-fol-p1.log.gz
[ -s $LG ] || { echo "no leader log for $RUN"; exit 1; }
echo "== $RUN: identity"
python3 -I - $L/s19-a1.jsonl $L/gpu02/a1.jsonl <<'PY'
import json, sys
def rd(p):
    try: return {d['i']: d.get('text') for d in map(json.loads, open(p))}
    except Exception as e: return None
a, b = rd(sys.argv[1]), rd(sys.argv[2])
if not a or not b: print('  a1 vs s19-prb0: missing file'); sys.exit()
diff = [i for i in sorted(a) if a.get(i) != b.get(i)]
print('  a1 texts vs s19-prb0 (base image): %s' % ('IDENTICAL (%d / %d)' % (len(a), len(a)) if not diff else 'DIFFERENT: %d of %d (p%s)' % (len(diff), len(a), ', p'.join(map(str, diff[:8])))))
PY
grep -E 'a1-vs-ref|check answer|variant|vs-ref' $L/gpu02/identity.txt 2>/dev/null | cut -c1-200 | sed 's/^/  /'
echo "  power at start: $(grep -m1 -o 'power: [^|]*' $L/gpu02/run.log | cut -c1-200)"
echo "== levers' own quantities"
for n in gpu02 gpu03; do G=$LG; [ $n = gpu03 ] && G=$FG; [ -s $G ] || continue
  echo "  $n budget: $(zcat $G | grep -A16 'VRAM budget, per card' | grep -E 'step staging|  experts |kv cache' | awk '{$1=""; print}' | cut -c1-34 | head -3 | tr '\n' '|')"
  echo "  $n vram split: $(zcat $G | grep -m1 'vram split' | cut -c1-220)"
  echo "  $n PSR: $(zcat $G | grep -m1 'decode promotions off (lever PSR' | cut -c1-200)"
  echo "  $n kvram at the stop: $(zcat $G | grep -m1 'kvram at the stop' | cut -c1-600)"
  echo "  $n PRB keep: $(zcat $G | grep -m1 'keep a host copy' | cut -c32-230) | PHK: $(zcat $G | grep -m1 'lever PHK' | cut -c32-200)"
  echo "  $n refused steps: $(zcat $G | grep -c 'the step is refused'); SBF lines: $(zcat $G | grep -c 'lever SBF'); SBT at the stop:"
  zcat $G | grep 'lever SBT at the stop' | cut -c32-330 | sed 's/^/      /'
  echo "  $n slabs: $(zcat $G | grep -m1 "the lanes' step slabs" | grep -o '[0-9.]* MiB a card for .*' | cut -c1-200)"
  echo "  $n LLP-H: $(zcat $G | grep -m1 'lever LLP-H (RADIANCE_PP_LONG_LANE=[0-9]*) over the run' | cut -c32-330)"
  echo "  $n XKP: $(zcat $G | grep -m2 'lever XKP' | cut -c1-260 | tr '\n' ' ') $(zcat $G | grep -m1 "prefill stager (lever XKP" | cut -c1-200)"
  echo "  $n XSP: $(zcat $G | grep -c 'libr4d: lever XSP') slot lines ($(zcat $G | grep -c 'the card refused') refused cards); tapes: $(zcat $G | grep -m1 'node tapes' | cut -c1-200); 'cannot be recorded' $(zcat $G | grep -c 'cannot be recorded')"
  echo "  $n least free VRAM a card (NODE_IDLE): $(zcat $G | grep -o 'least free [0-9]* MiB' | sort -t' ' -k3 -n | head -1)"
  echo "  $n memory healthy: $(grep -m1 'memory healthy' $L/$n/run.log 2>/dev/null | grep -o 'used [0-9]*\|available [0-9]*' | tr '\n' ' ')"
done
echo "  leader PLG lines: $(zcat $LG | grep -c 'lever PLG'); first / last:"; zcat $LG | grep 'lever PLG' | sed -n '1p;$p' | cut -c1-300 | sed 's/^/      /'
python3 -I - $L/gpu02/marks.jsonl <<'PY' > $L/arms.txt
import json, sys
from datetime import datetime, timezone
st = {}
for l in open(sys.argv[1]):
    try: m = json.loads(l)
    except Exception: continue
    n = m.get('name', '')
    if not n.startswith('agx-'): continue
    st.setdefault(n[4:], {})[m['ev']] = m['t']
for a, d in st.items():
    if 'start' in d and 'end' in d:
        f = lambda t: datetime.fromtimestamp(t, timezone.utc).strftime('%Y-%m-%dT%H:%M:%S')
        print(a, f(d['start']), f(d['end']))
PY
while read -r arm t0 t1; do
  echo "== arm $arm ($t0 .. $t1 UTC)"
  echo "  client: $(grep -E 'Output Token Throughput \(tokens/sec\)|Request Count|Time to First Token|Inter Token Latency' $HOME/gpu/agentx/runs/$RUN-$arm/c32/artifacts/profile_export_console.txt 2>/dev/null | tr -s ' ' | cut -c1-90 | tr '\n' ' ')"
  python3 -I /home/mikoskinen/gpu/ds41/tp8/dev1129/prb/tools/prbcost.py $LG $t0 $t1 2>/dev/null | sed 's/^/  /'
done < $L/arms.txt
