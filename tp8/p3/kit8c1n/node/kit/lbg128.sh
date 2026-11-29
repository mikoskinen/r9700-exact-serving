#!/bin/bash
# lbg128.sh RUN_DIR [ARMS] [CONCS] (TEST round 2, COORD 13:01 / 19:33 item (5)): lever LBG at ~128k prompts -- on a RUNNING pair (a HOLD start of the
# served stack; run on gpu02, kit dir = tp8-s4/kit): per arm (default il8 / lb2 / lb2b / il8b = fn4 {sched_interleave 8, pp_long_bg 0 / 2}) and conc
# (default "32 16"): POST + read back, prefix reset, loadid.py run --pf-tok 131072 (20 greedy probes one at a time beside N closed-loop streams, each
# probe with ONE fresh ~128k prefill 0.5 s after it) -> pf_ttft mean / min / max, probe texts vs RUN_DIR/ref-a1.jsonl (the start's a1); marks
# c<N>-lbg<arm> windows for admread / steps. Writes RUN_DIR/lbg128/. Switches put back at the end.
set -u
O=${1:?RUN_DIR}; ARMS=${2:-il8:0 lb2:2 lb2b:2 il8b:0}; CONCS=${3:-32 16}; PF=${PF:-131072}
URL=${DS41_URL:-http://127.0.0.1:8090}; T=$HOME/gpu/ds41/exl3-test; D=$HOME/gpu/ds41
GS=$T/queue/tools/greedyset.py; LD=$T/queue-ar/dsmain/stack4/loadid.py; MBP=$D/mb.py
R=$O/lbg128; mkdir -p $R; S=$R/lbg128.txt
say() { echo "$(date '+%F %T') $*" | tee -a $S; }
mark() { python3 -c 'import json,sys,time; print(json.dumps({"section": "mb", "name": sys.argv[1], "ev": sys.argv[2], "t": time.time()}))' "$1" "$2" >> $O/marks.jsonl; }
UNDO=$(curl -s -m 10 $URL/admin/fn4 | python3 -c 'import json,sys; g = json.load(sys.stdin).get("switches", {}); print(json.dumps({k: g.get(k, 0) for k in ("sched_interleave", "pp_long_bg")}))')
setsw() { local i; curl -s -m 30 -o $R/set.json -X POST $URL/admin/fn4 -H 'Content-Type: application/json' -d "$1"
  for i in $(seq 20); do curl -s -m 10 $URL/admin/fn4 > $R/get.json
    python3 -c 'import json,sys; w = json.loads(sys.argv[1]); g = json.load(open(sys.argv[2])).get("switches", {}); sys.exit(0 if all(g.get(k) == v for k, v in w.items()) else 1)' "$1" $R/get.json && return 0
    curl -s -m 30 -o /dev/null $URL/v1/completions -H 'Content-Type: application/json' -d '{"model": "deepseek-v4.1-flash", "prompt": "Hi", "max_tokens": 2, "temperature": 0}'; sleep 1
  done; say "setsw $1: NOT in force ($(head -c 300 $R/set.json))"; return 1; }
say "LBG128 on $URL: arms $ARMS, concs $CONCS, pf-tok $PF; undo $UNDO"
for c in $CONCS; do for a in $ARMS; do lb=${a%%:*}; v=${a#*:}; nm=c$c-lbg$lb
  setsw "{\"sched_interleave\": 8, \"pp_long_bg\": $v}" || break 2
  curl -s -m 60 -o /dev/null -X POST -d '' $URL/reset_prefix_cache
  mark $nm start
  (cd $D && timeout 2400 python3 -I $LD run --url $URL --gs $GS --mb $MBP --out $R/$nm.jsonl --conc $c --pf-tok $PF --timeout 600 > $R/$nm.txt 2>&1)
  mark $nm end
  l=$(grep -m1 '^LOADID ' $R/$nm.txt | cut -c8- | python3 -c 'import json,sys; d = json.loads(sys.stdin.read()); print("answered %s / %s, pf_cold %s, pf_prompt_mean %s, pf_ttft mean %s min %s max %s" % (d.get("answered"), d.get("of"), d.get("pf_cold"), d.get("pf_prompt_mean"), d.get("pf_ttft_mean"), d.get("pf_ttft_min"), d.get("pf_ttft_max")))' 2>&1)
  x=$(timeout 300 python3 -I $LD cmp --url $URL --label $nm $O/ref-a1.jsonl $R/$nm.jsonl 2>&1 | grep -m1 '^CMPLINE ' | cut -c9-)
  say "$nm (interleave 8, pp_long_bg $v): $l | texts vs the start's a1: ${x:-compare failed}"
  sleep 20
done; done
curl -s -m 30 -o /dev/null -X POST $URL/admin/fn4 -H 'Content-Type: application/json' -d "$UNDO"; say "switches back: $UNDO"
say LBG128-DONE
