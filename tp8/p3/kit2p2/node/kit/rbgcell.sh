#!/bin/bash
# rbgcell.sh RUN_DIR [ARMS] (tp8 loop P67, PREFILL round 74) -- lever RBG's A/B on a RUNNING pair (a HOLD start of the newest PREFILL tag, BEST's
# served start; run on gpu02 next to the kit, DS41_URL = the leader): Claude Code follow-up turns (kit/warmload.py: 4 sessions with 16k / 24k /
# 32k / 48k heads, each turn = the session's previous prompt + ~0.5-3k new rows -> a prefix hit with a snapshot restore) as a LOAD beside an mb
# c16 block, in process, A B B A over fn4 pp_bg_restore (default arms r0 / r1 / r1b / r0b = 0 / 1 / 1 / 0). Each arm: the switch POSTed and read
# back, the prefix cache reset, the heads primed on the idle pair (warmload prime: cold, BEFORE the block), then the c16 block (the kit's
# mb shape, --reset-per-block 0 so the heads stay) and the warm stream (warmload load, 2 threads back to back) together. After the arms:
# every turn's text equal across the arms (rule A), then a reset and the first 4 load turns of the last arm cold (t2 = t2c).
# Writes RUN_DIR/rbg/<arm>/ (turns.jsonl, mb files), appends the arms' windows to RUN_DIR/marks.jsonl (cell names c16-rbg-<arm>), prints
# one line an arm + the identity lines to RUN_DIR/rbg/rbg.txt. Read the leader log after the start with
#   kit/admread.py RUN_DIR c16-rbg-r0 c16-rbg-r1 c16-rbg-r1b c16-rbg-r0b --p67
# (the newcomers' wait at the scheduler a cell; every follow-up turn's line: kept home vs 'lent to a BG lane with the restore'; the BG
# line's RBG part: lent / committed / pinned now = 0 at the end). ~9 min.
set -u
# BASE (env, default '"pp_long_bg": 2'): switches every arm sets beside pp_bg_restore -- a follow-up turn whose rest is two chunks or more
# (most: the hit is the previous prompt's last chunk start, the rest that chunk + the new rows) reaches a BG lane only as LBG's first piece.
# REPLY=1: warmload's WL_REPLY shape (each turn carries the session's earlier replies: hits past the previous prompt's tail snapshot, a
# PSK-CR cone replay where no snapshot sits at the hit's grid point -- RBG does not lend those; the lanes lines count them); e.g. a second
# pass `REPLY=1 bash kit/rbgcell.sh RUN_DIR "q0:0 q1:1"` after the A B B A, to read how many agent turns are restores vs cone replays.
# SW (env, default pp_bg_restore; PREFILL round 76): the switch the arms vary -- e.g. lever SNH's A/B (QUEUE P70, READY 76):
#   SW=pp_snap_head BASE='"pp_long_bg": 2, "pp_bg_restore": 1' bash kit/rbgcell.sh RUN_DIR "s0:0 s1:1 s1b:1 s0b:0"
# then kit/admread.py RUN_DIR c16-rbg-s0 c16-rbg-s1 c16-rbg-s1b c16-rbg-s0b --p70 (warm turns' plan -> first token by held / not held,
# 'held for a snapshot's commit' plans + ms, 'saved by node part' counts). SW unset = the cell as before.
O=${1:?RUN_DIR}; ARMS=${2:-r0:0 r1:1 r1b:1 r0b:0}; BASE=${BASE:-'"pp_long_bg": 2'}; export WL_REPLY=${REPLY:-0}; export SW=${SW:-pp_bg_restore}
URL=${DS41_URL:-http://127.0.0.1:8090}; K=$(cd "$(dirname "$0")" && pwd)
T=$HOME/gpu/ds41/exl3-test; D=$HOME/gpu/ds41; MBP=$D/mb.py; NCMB=$T/queue-ar/dsmain/harness/ncmb3.py
R=$O/rbg; mkdir -p $R; S=$R/rbg.txt
say() { echo "$(date '+%F %T') $*" | tee -a $S; }
UNDO=$(curl -s -m 10 $URL/admin/fn4 | python3 -c 'import json,os,sys; g = json.load(sys.stdin).get("switches", {}); print(json.dumps({k: g.get(k, 0) for k in dict.fromkeys(("pp_bg_restore", "pp_long_bg", os.environ["SW"]))}))')
mark() { python3 -c 'import json,sys,time; print(json.dumps({"section": "mb", "name": sys.argv[1], "ev": sys.argv[2], "t": time.time()}))' "$1" "$2" >> $O/marks.jsonl; }
setsw() {   # setsw JSON: POST, then read until in force (<= 20 tries)
  local i; curl -s -m 30 -o $R/set.json -X POST $URL/admin/fn4 -H 'Content-Type: application/json' -d "$1"
  for i in $(seq 20); do curl -s -m 10 $URL/admin/fn4 > $R/get.json
    python3 -c 'import json,sys; w = json.loads(sys.argv[1]); g = json.load(open(sys.argv[2])).get("switches", {}); sys.exit(0 if all(g.get(k) == v for k, v in w.items()) else 1)' "$1" $R/get.json && return 0
    curl -s -m 30 -o /dev/null $URL/v1/completions -H 'Content-Type: application/json' -d '{"model": "deepseek-v4.1-flash", "prompt": "Hi", "max_tokens": 2, "temperature": 0}'; sleep 1
  done; say "setsw $1: NOT in force after 20 tries ($(head -c 300 $R/set.json))"; return 1; }
for a in $ARMS; do
  lb=${a%%:*}; v=${a#*:}; A=$R/$lb; mkdir -p $A/mb; nm=c16-rbg-$lb
  setsw "{\"$SW\": $v${BASE:+, $BASE}}" || exit 1
  curl -s -m 60 -o /dev/null -X POST -d '' $URL/reset_prefix_cache
  p=$(WL_TAG=$lb timeout 600 python3 -I $K/warmload.py $A prime 2>&1 | grep -m1 '^WARMLOAD ' | cut -c10-)
  say "arm $lb ($SW $v${BASE:+, $BASE}): primed $p"
  mark $nm start
  ( WL_TAG=$lb timeout 300 python3 -I $K/warmload.py $A load 55 2 > $A/load.out 2>&1 ) &
  (cd $D && timeout 1600 python3 -I -B $NCMB --mb $MBP --mode phase --n 16 --temperature 0 --tag tp8s4hw-$nm --dur 45 --warm 10 \
     --reqs $A/mb/$nm-reqs.jsonl --stats-prefix $A/mb/$nm-st --samples $A/mb/$nm-samp.jsonl --sched fixed --pattern 1x16 --seed 1 \
     --window gens --gens 1 --edge 0.5 --ignore-eos 1 --prompt-set fixed --reset-per-block 0 > $A/mb/$nm.txt 2>&1)
  wait
  mark $nm end
  m=$(grep -m1 '^MB ' $A/mb/$nm.txt | python3 -c 'import json,sys; d = json.loads(sys.stdin.read()[3:]); print("c16 agg %s tok/s, window %s s, ms a decode step %s, tokens a step %s, ttft p50 %s s, errors %s" % (d.get("agg_dec_tps"), d.get("window_s"), d.get("ms_decode_step"), d.get("tok_per_decode_step"), d.get("ttft_p50"), d.get("errors")))' 2>&1)
  say "arm $lb ($SW $v): $m | warm turns $(grep -m1 '^WARMLOAD ' $A/load.out | cut -c10-)"
  sleep 20   # cool between arms
done
setsw "$UNDO"; say "switches back: $UNDO"
# rule A: every (session, turn) the arms share, its text in each arm
python3 - $R $ARMS <<'PEOF' | tee -a $S
import json, sys, os
R, arms = sys.argv[1], [a.split(':')[0] for a in sys.argv[2:]]
md = {}
for a in arms:
    for l in open(os.path.join(R, a, 'turns.jsonl')):
        r = json.loads(l)
        if r['mode'] == 'load' and r['status'] == 200: md.setdefault((r['session'], r['turn']), {})[a] = r['md5']
common = [k for k, v in md.items() if len(v) == len(arms)]
diff = [k for k in common if len(set(md[k].values())) > 1]
print("identity across the arms (%s): %d turns in every arm, %d differ%s" % (' / '.join(arms), len(common), len(diff), (': ' + str(diff[:8])) if diff else ''))
PEOF
last=$(echo $ARMS | awk '{print $NF}'); last=${last%%:*}
curl -s -m 60 -o /dev/null -X POST -d '' $URL/reset_prefix_cache
say "t2 = t2c (arm $last's first 4 load turns cold after a reset): $(timeout 900 python3 -I $K/warmload.py $R/$last cold 4 2>&1 | grep -m1 '^WARMLOAD ' | cut -c10-)"
say RBGCELL-DONE
