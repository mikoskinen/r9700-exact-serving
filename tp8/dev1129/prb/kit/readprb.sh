#!/bin/bash
# readprb.sh RUN (PRB track dev1129 29.11.): the read of one prbagx.sh start, zero card: copies (read-only scp) the leader / follower
# engine logs, run.log and marks.jsonl into prb/logs/RUN/, then prints the levers' own quantities and, per arm (marks agx-<arm>
# start / end), tools/prbcost.py's PRB held %, residency and decode_tps by run count, plus the client's numbers
# (~/gpu/agentx/runs/RUN-<arm>/c32/artifacts/profile_export_console.txt). References: s19 206.5 out tok/s / 473 req (PRB 0),
# s21 189.1 / 456, s16 82.0 / 244 (PRB on); prbcost on s19: resident 60.4 %, decode_tps 164 (219 at run >= 25).
set -uo pipefail
RUN=${1:?RUN}; P=/home/mikoskinen/gpu/ds41/tp8/dev1129/prb; L=$P/logs/$RUN; R=gpu/ds41/exl3-test/runs/xdsm/tp8loop/$RUN
mkdir -p $L/gpu02 $L/gpu03
for f in engine-deepseek-p1.log.gz run.log marks.jsonl; do scp -q gpu02:$R/$f $L/gpu02/ 2>/dev/null; done
for f in engine-deepseek-fol-p1.log.gz run.log; do scp -q gpu03:$R/$f $L/gpu03/ 2>/dev/null; done
LG=$L/gpu02/engine-deepseek-p1.log.gz; FG=$L/gpu03/engine-deepseek-fol-p1.log.gz
[ -s $LG ] || { echo "no leader log for $RUN"; exit 1; }
echo "== $RUN: levers' own quantities"
for n in gpu02 gpu03; do G=$LG; [ $n = gpu03 ] && G=$FG; [ -s $G ] || continue
  echo "  $n budget: $(zcat $G | grep -A16 'VRAM budget, per card' | grep -E 'step staging|  experts |kv cache' | awk '{$1=""; print}' | cut -c1-34 | head -3 | tr '\n' '|')"
  echo "  $n PRB keep: $(zcat $G | grep -m1 'keep a host copy' | cut -c32-230)"
  echo "  $n PHK: $(zcat $G | grep -m1 'lever PHK' | cut -c32-200)"
  echo "  $n refused steps: $(zcat $G | grep -c 'the step is refused'); SBF lines: $(zcat $G | grep -c 'lever SBF'); SBT at the stop:"
  zcat $G | grep 'lever SBT at the stop' | cut -c32-330 | sed 's/^/      /'
  echo "  $n slabs (round 2, lever LLP-T): $(zcat $G | grep -m1 "the lanes' step slabs" | grep -o '[0-9.]* MiB a card for .*' | cut -c1-200)"
  zcat $G | grep -m4 'I step batch:' | grep -o '[0-9.]* MiB device slab a rank\|lever LLP-T[^;]*\|this lane.s T' | tr '\n' ' ' | sed 's/^/      /'; echo
  echo "  $n LLP-H: $(zcat $G | grep -m1 'lever LLP-H (RADIANCE_PP_LONG_LANE=[0-9]*) over the run' | cut -c32-330)"
  # LLP concentrates the long rows in lane 1's steps: the KV slot caches' residency at the stop (s19: 37.8 % of decode rows not wholly resident)
  echo "  $n kvram at the stop: $(zcat $G | grep -m1 'kvram at the stop' | grep -o 'decode rows [0-9]*, of them [0-9]* ([0-9.]* %) on a sequence not wholly resident\|KVIX (the strict class).*' | cut -c1-240 | tr '\n' ' ')"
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
  echo "  client: $(grep -E 'Output Token Throughput \(tokens/sec\)|Request Count|Time to First Token' $HOME/gpu/agentx/runs/$RUN-$arm/c32/artifacts/profile_export_console.txt 2>/dev/null | tr -s ' ' | cut -c1-90 | tr '\n' ' ')"
  python3 -I $P/tools/prbcost.py $LG $t0 $t1 2>/dev/null | sed 's/^/  /'
done < $L/arms.txt
