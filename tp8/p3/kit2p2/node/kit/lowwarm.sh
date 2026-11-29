#!/bin/bash
# lowwarm.sh RUN_DIR [ARMS] (tp8 loop PREFILL round 82, QUEUE R82 (b)) -- THE OWNER'S 1-4 USERS WITH CLAUDE CODE FOLLOW-UP TURNS and nothing
# else on the pair (COORD 22:43: DeepSeek is optimised for 2-6 users; every follow-up cell so far ran beside an mb c16 block): a follow-up turn's
# TTFT at low load and where it goes. On a RUNNING pair (a HOLD start of BEST's served form; run on gpu02 next to the kit, DS41_URL = the leader).
# Per arm LABEL:W[:r] (default w1:1 w2:2 w4:4 w2r:2:r): the prefix cache reset, the 4 session heads primed cold one after another
# (kit/warmload.py prime: 16k / 24k / 32k / 48k), then `warmload.py load 60 W` alone = W users, each cycling over its sessions' next turns
# back to back (turn = the session's previous prompt + one new part of 0.5-3k rows = a prefix hit at the previous prompt's tail snapshot;
# ':r' = WL_REPLY=1, the agent shape with the replies: hits past the tail snapshot, PSK-CR cone replays). 64 tokens a turn, greedy.
# Marks lw-LABEL in RUN_DIR/marks.jsonl, files in RUN_DIR/lowwarm/LABEL/. After the arms: every (session, turn) the same-shape arms share
# has one text (rule A), and a reset + the first 4 load turns of the last arm cold (t2 = t2c). ~6 min. No switch is changed.
# Read (zero card) after the start, per arm:
#   python3 -I kit/wtsplit.py RUN_DIR FOLLOWER_LOG_GZ lw-w1 lw-w2 lw-w4 lw-w2r   (follow-up turns by chunk count: plan -> first token =
#     heads + the follower's span (own / X1 wait / passes between) + last tail + coll + open; at the scheduler)
#   python3 -I kit/admread.py RUN_DIR lw-w1 lw-w2 lw-w4 lw-w2r --p67 --p70     (restores lent vs kept home, snapshot-commit holds)
#   RUN_DIR/lowwarm/lowwarm.txt: one line an arm (TTFT mean / p50 / max, new rows / cached mean a turn) + the identity lines
set -u
O=${1:?RUN_DIR}; ARMS=${2:-w1:1 w2:2 w4:4 w2r:2:r}; DUR=${DUR:-60}
URL=${DS41_URL:-http://127.0.0.1:8090}; K=$(cd "$(dirname "$0")" && pwd)
R=$O/lowwarm; mkdir -p $R; S=$R/lowwarm.txt
say() { echo "$(date '+%F %T') $*" | tee -a $S; }
mark() { python3 -c 'import json,sys,time; print(json.dumps({"section": "mb", "name": sys.argv[1], "ev": sys.argv[2], "t": time.time()}))' "$1" "$2" >> $O/marks.jsonl; }
say "lowwarm: arms $ARMS, DUR $DUR s, URL $URL, switches in force: $(curl -s -m 10 $URL/admin/fn4 | python3 -c 'import json,sys; g = json.load(sys.stdin).get("switches", {}); print(json.dumps({k: g.get(k) for k in ("pp_long_bg", "pp_bg_restore", "pp_snap_head", "pp_wait_steal", "pp_seg_set", "draft_dcap_n")}))' 2>&1)"
for a in $ARMS; do
  IFS=: read -r lb w rp <<< "$a"; A=$R/$lb; mkdir -p $A
  export WL_REPLY=$([ "$rp" = r ] && echo 1 || echo 0)
  curl -s -m 60 -o /dev/null -X POST -d '' $URL/reset_prefix_cache
  p=$(WL_TAG=$lb timeout 600 python3 -I $K/warmload.py $A prime 2>&1 | grep -m1 '^WARMLOAD ' | cut -c10-)
  say "arm $lb (W $w, reply $WL_REPLY): primed $p"
  sleep 3
  mark lw-$lb start
  WL_TAG=$lb timeout $((DUR + 240)) python3 -I $K/warmload.py $A load $DUR $w > $A/load.out 2>&1
  mark lw-$lb end
  say "arm $lb (W $w, reply $WL_REPLY): load $(grep -m1 '^WARMLOAD ' $A/load.out | cut -c10-)"
  python3 - $A <<'PEOF' | tee -a $S
import json, os, sys
rs = [json.loads(l) for l in open(os.path.join(sys.argv[1], 'turns.jsonl')) if l.strip()]
rs = [r for r in rs if r['mode'] == 'load' and r['status'] == 200 and r['ttft'] >= 0]
def row(name, g):
    if not g: return '%s: 0' % name
    t = sorted(r['ttft'] for r in g); new = [(r['prompt_tokens'] or 0) - (r['cached'] or 0) for r in g]
    ctx = [r['prompt_tokens'] or 0 for r in g]
    return '%s: n %d, ttft mean %.3f / p50 %.3f / max %.3f s, new rows mean %.0f, prompt mean %.0f' % (name, len(g), sum(t) / len(t), t[len(t) // 2], t[-1], sum(new) / len(new), sum(ctx) / len(ctx))
print('  by new rows: ' + ' | '.join(row(n, [r for r in rs if lo <= (r['prompt_tokens'] or 0) - (r['cached'] or 0) < hi]) for n, lo, hi in (('< 1k', 0, 1024), ('1-2k', 1024, 2048), ('2-4k', 2048, 4096), ('>= 4k', 4096, 1 << 30))))
PEOF
  sleep 10
done
# rule A: every (session, turn) the same-shape arms share has one text
python3 - $R $ARMS <<'PEOF' | tee -a $S
import json, os, sys
R = sys.argv[1]; arms = [a.split(':') for a in sys.argv[2:]]
for shape in ('', 'r'):
    names = [a[0] for a in arms if (a[2] if len(a) > 2 else '') == shape]
    md = {}
    for a in names:
        for l in open(os.path.join(R, a, 'turns.jsonl')):
            r = json.loads(l)
            if r['mode'] == 'load' and r['status'] == 200: md.setdefault((r['session'], r['turn']), {})[a] = r['md5']
    common = [k for k, v in md.items() if len(v) >= 2]
    diff = [k for k in common if len(set(md[k].values())) > 1]
    print("identity, %s shape, arms %s: %d turns in two or more arms, %d differ%s" % ('reply' if shape else 'plain', ' / '.join(names) or '-',
          len(common), len(diff), (': ' + str(diff[:8])) if diff else ''))
PEOF
last=$(echo $ARMS | awk '{print $NF}'); IFS=: read -r llb lw lrp <<< "$last"; export WL_REPLY=$([ "$lrp" = r ] && echo 1 || echo 0)
curl -s -m 60 -o /dev/null -X POST -d '' $URL/reset_prefix_cache
say "t2 = t2c (arm $llb's first 4 load turns cold after a reset): $(timeout 900 python3 -I $K/warmload.py $R/$llb cold 4 2>&1 | grep -m1 '^WARMLOAD ' | cut -c10-)"
say LOWWARM-DONE
