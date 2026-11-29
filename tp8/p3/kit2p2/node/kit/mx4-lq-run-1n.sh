#!/bin/bash
# mx4-lq-run-1n.sh (P3 builder 28.11.2026, the owner's 8-cards-one-node vs 8-cards-two-nodes test) = gpu03's mx4-lq-run.sh (md5 ac88c27b)
# with ONE added arm, everything else word for word:
#   x1   EIGHT cards, ONE node (gpu03): the kept form's two stages as two processes on this host -- the follower (--pp-rank 1, layers
#        [10, 31)) on FCARDS_1N, the leader (--pp-rank 0) on LCARDS_1N, joined by --node-link verbs over the host's own ConnectX-6 (RoCE
#        loopback, control on 10.200.0.3: the S4 bring-up's ppv arm at TP4 + TP4); x8l's cells / HOLD / identity path for the rest. Per
#        stage: HPM_1L / HPM_1F (--host-pool-mib), LPPENV / FPPENV (the pair's leader / follower PPENV), LXFLAGS / FXFLAGS. The kit's card
#        checks see all 8 cards (KIT_BUSES / KIT_NCARDS=8, lq-lib.sh). KIT = this staged copy (its ref/ov1 = gpu02's: cold texts + a1).
# mx4-lq-run.sh (26.11.2026, MXFP4 TP8 agent; tp8/mx4tp8) = gpu02's lq-run.sh (md5 0ddfe8a3) with, unset = word for word:
#   HPM_X8_<host> (a per-node --host-pool-mib on x8l / x8f), MNBT (--max-num-batched-tokens, 4160), PSPAN / PINTER (--prefill-span 2 /
#   --prefill-interleave 8), HEADROOM (--gpu-headroom-mib 256), PCM (--prefix-cache-mib 86016), CKI (--checkpoint-interval 2048),
#   NSPECX (--num-speculative-tokens, 5), ENVSET / ENVSET_<host> = 'K=V ...' written into the run's deepseek.env (a K= line replaced).
# lq-run.sh NAME ARM (17.11.2026, tp8 dev+test loop, test side; tp8/loop/README.md) = tp8/m56/kit/m56hw-run.sh with:
#   lq-lib.sh (= s4hw-lib.sh + a NIC >= 95 C stop rule), output runs/xdsm/tp8loop/NAME, and on x8l CELLS=vq:
#   after the quick screen (check, a1, c8, c32, cold 16k) the switch variants of SWX (file of lines 'LABEL JSON': each one
#   POSTed on the running pair, a1 + c8 + c32 + cold 16k, then the keys put back to their earlier values), then HOLD=1 polls
#   $O/cmd/*.var (same line format, name order; END file ends) for up to HOLDMIN minutes; CELLS=ms: the milestone set
#   (check, a1, c4 / c8 / c16 / c24 / c32 one block each, c1 + 1u essay / code, cold 16k / 64k / 130k texts vs ov1).
#   18.11.: CELLS=pf + PFREP=1 runs each cold depth once more without the prefix reset (NORESET=1; READY 09:21 P21).
# m56hw-run.sh NAME ARM (17.11.2026, tp8 M56; ~/gpu/ds41/tp8/M56-MERGE.md) -- the merged S5 lanes + S6 cut image on cards:
# tp8/s4hw/kit/s4hw-run.sh as of 19:50 (its CELLS=vq quick screen, SET_SWITCHES, LINK) with S6's two settings:
# CUT=h,t (default 10,32) in --pp-cut, and the published ds41_bi / ds41_psk* values kept (BI / PSK run per node now;
# PSKBI=0 zeroes them as S4 did, a like-for-like arm). Output runs/xdsm/tp8m56hw/NAME. Lanes: XFLAGS="--pp-lanes 2".
# The KV-copy check: PPENV="RADIANCE_PP_KV_CHECK=64" (the follower logs "KV-copy check ... on both nodes" or "NOT the
# owner's bytes" per copied layer per check). The S4 kit's own header follows.
# s4hw-run.sh NAME ARM (17.11.2026, tp8 S4 hardware bring-up; ~/gpu/ds41/tp8/S4-HARDWARE.md) -- the two-node pipeline W(0,20)
# of branch ds41-pp on cards. = tp8/s4/scripts/s4-run.sh (the S4 run kit after review-apply: its docker line, switch probe,
# read-back with the follower's values, a1 / cold / 1-user / kill helpers) with:
#   - the S3 hardware run's machine rules (s4hw-lib.sh = s3hw-lib.sh: memory >= 100 C or hotspot >= 105 C, a new AER count on the
#     03:00 / 48:00 riser paths, an amdgpu fault / reset line, a GPU fault line in either engine log -> both containers stopped,
#     STOP-* file; preflight: 0 containers, 210 W / -50 mV, fan curves = fan-state.txt, fanguard running);
#   - each machine's own model paths (~/models/ds41-exl3: gpu02 the published -official-vis.rad + dspark-dlw-q8_0-vis.rad,
#     gpu03 the README-name hard links + dspark-dlw-q8_0.rad); KIT ~/gpu/ds41/tp8-s4/kit (ref/ov1: gpu02 = S1's ov1 with cold / u1,
#     gpu03 = the S3 hardware kit's ref: ov1 with gpu03's sidecar name; ref/tp2/a1.jsonl = gpu03's published TP2 a1, 16.11. t1);
#   - arms:
#     tp2ref  ONE process --tp 2 on cards 0,1, this image with --pp-nodes 1 (= the published engine), psk / bi 0: a1 (only if pp's
#             a1 differs from the stored TP2 a1, to separate the pipeline from the PSK / BI levers)
#     pp      gpu03 alone: follower --tp 2 on cards 2,3, leader --tp 2 on cards 0,1, kernel TCP on 127.0.0.1: check answer, a1 vs
#             REFA1 (default ref/tp2/a1.jsonl), mb c1 g1 / c4 b1 / c8 b1 (information), cold 16000; the clean stop of the follower
#             (docker stop: the follower exits 0, the leader ends naming it), a new pair (a1r vs a1), the kill test (c4 load, the
#             follower SIGKILLed: the leader exits non-0, every request ends; PASS within 3 s = PLAN 5 S8's bound)
#     ppv     as pp's first part (no stop / kill) over --node-link verbs on gpu03's own RoCE loopback (control on 10.200.0.3)
#     frz     gpu03 alone, TCP, RADIANCE_PP_RECV_DEADLINE_MS 60000: a pair a call of hw-freeze.sh (follower pause, leader pause,
#             kill-leader), each in a ~12k-word prefill; PASS: the other node down within 3 s; then a new pair's check answer
#     x8f     EIGHT cards, gpu03: the follower --tp 4 on 0,1,2,3 listening for 10.200.0.2; ends when the leader ends (or 5 h)
#     x8l     EIGHT cards, gpu02: the leader --tp 4, peer 10.200.0.3: a1 vs ov1, cold 130000 / 64000 / 16000 texts vs ov1, 1-user
#             essay / code (md5 vs ov1, tok/s vs 99.6 / 171.8), the README's mb cells (c1 g1, c4 w b1 b2, c8 b1 b2, c16 / c24 / c32
#             b1 b2 = g3tp4-ds.sh's), then STAMP>0: the AQL stamps of both nodes are in the containers' /tmp (copied out)
# Env: IMG, IMGID (required); LINK tcp | verbs (x8); HPM (pp / ppv / frz / tp2ref, default 19456), HPM_X8 (default 0); REFA1;
#   PPENV="K=V ..." extra env on both nodes; ALLOWDIFF (RADIANCE_PP_ALLOW_DIFF, may hold spaces); STAMP=N (RADIANCE_AQL_STAMP on both); CELLS (x8l: "full" default | "id" | "speed");
#   LXFLAGS / FXFLAGS (18.11. D3 / READY 17:05): leader-only / follower-only node-own flags (e.g. --profile-ops); VG16 / VG32: gens of a variant's c16 / c32 cell (default 1).
#   DRYRUN=1 (checks + docker lines). Output ~/gpu/ds41/exl3-test/runs/xdsm/tp8m56hw/NAME. Never touches runs/sweep.stop.
set -u
NAME=${1:?NAME}; ARM=${2:?ARM tp2ref pp ppv frz x8f x8l}
case $ARM in tp2ref|tp4ref|pp|ppv|frz|x8f|x8l|x1) ;; *) echo "ARM tp2ref, tp4ref, pp, ppv, frz, x8f, x8l or x1"; exit 1 ;; esac
IMG=${IMG:?IMG (radiance-local:ds41-s4-XXXXXXXX)}; IMGID=${IMGID:?IMGID (its 12-char id on this machine)}
HOSTN=$(hostname -s)
MML=${MML:-1048576}; HPM=${HPM:-19456}; MAXSEQS=${MAXSEQS:-32}; NSPEC=${NSPEC:-5}
KIT=${KIT:-$(cd "$(dirname "$0")" && pwd)}; REF=$KIT/ref/ov1   # x1: this staged copy
MDIR=${MDIR:-$HOME/models/ds41-exl3}
eval "MDH=\${MDIR_$HOSTN:-}"; [ -n "$MDH" ] && MDIR=$MDH   # 18.11. round 7 (COORD 20:59, EXL3 2.9): MDIR_gpu02 / MDIR_gpu03 = a per-node model dir
case $HOSTN in
  gpu02) MFILE=${MFILE:-deepseek-v4.1-flash-1017-exl3-2.25bpw-official-vis.rad} ;;
  *)     MFILE=${MFILE:-deepseek-v4.1-flash-1017-exl3-2.25bpw.rad} ;;
esac
SIDE=$(grep '^RADIANCE_WEIGHT_SIDECAR=' $REF/run-used/deepseek/deepseek.env | cut -d= -f2 | sed 's#^/models/##')
[ -n "${SIDECAR:-}" ] && SIDE=$SIDECAR   # 18.11. round 7: the model's own sidecar file name (in MDIR); written into the run's env file below
T=$HOME/gpu/ds41/exl3-test; QA=$T/queue-ar; D=$HOME/gpu/ds41
O=$T/runs/xdsm/tp8loop/$NAME; REPO=$O/repo; URL=http://127.0.0.1:8090; CN=deepseek; CNF=deepseek-fol
GS=$T/queue/tools/greedyset.py; LD=$QA/dsmain/stack4/loadid.py; MBP=$D/mb.py; NCMB=$QA/dsmain/harness/ncmb3.py
DQ=$QA/deepq.py; SPB=$QA/dsmain/yswl/resprobe.py
LOG=$O/run.log
PPPORT=${PPPORT:-29517}
ESSAY_MD5=25731f865438; CODE_MD5=966cb41d6718   # ov1 u1.jsonl text_md5 (gpu02, published start; S1's g3tp4-ds.sh)
TPN=2; LCARDS=0,1; FCARDS=2,3; PEER=""; LINK=${LINK:-tcp}
case $ARM in
  tp2ref)  LINK="" ;;
  tp4ref)  LINK=""; TPN=4; LCARDS=0,1,2,3 ;;
  pp|frz)  PEER=127.0.0.1; LINK=tcp ;;
  ppv)     PEER=10.200.0.3; LINK=verbs ;;
  x8f)     PEER=10.200.0.2; TPN=4; FCARDS=${FCARDS_X8:-0,5,6,7}; HPM=${HPM_X8:-0} ;;   # 26.11. 22:0x: gpu03 8 cards, the pair = ROCR 0,5,6,7 (c4 9d 48 03)
  x8l)     PEER=10.200.0.3; TPN=4; LCARDS=0,1,2,3; HPM=${HPM_X8:-0} ;;
  x1)      PEER=10.200.0.3; TPN=${TPN_1N:-4}; LINK=${LINK:-verbs};   # 2P2 (28.11.): TPN_1N=2 = two TP2 stages on four cards
            LCARDS=${LCARDS_1N:?LCARDS_1N}; FCARDS=${FCARDS_1N:?FCARDS_1N}
           HPM=${HPM_1L:?HPM_1L}; HPMF=${HPM_1F:?HPM_1F} ;;
esac
eval "HPH=\${HPM_X8_$HOSTN:-}"; case $ARM in x8l|x8f) [ -n "$HPH" ] && HPM=$HPH ;; esac   # mx4: per-node host pool
case $ARM in
  pp|ppv)  XREF=${REFA1:-$KIT/ref/tp2/a1.jsonl}; [ -s $XREF ] || { echo "no $XREF"; exit 1; } ;;
  x8l|x1)  XREF=$REF/id/a1.jsonl; [ -s $XREF ] || { echo "no $XREF"; exit 1; }
           for d in 130000 64000 16000; do [ -s $REF/cold/cold-$d.txt ] || { echo "no $REF/cold/cold-$d.txt"; exit 1; }; done ;;
esac
[ -e $T/runs/sweep.stop ] && { echo "runs/sweep.stop exists: not starting"; exit 1; }
[ -e $O ] && { echo "$O exists: not starting"; exit 1; }
[ "$(docker image inspect -f '{{.Id}}' $IMG 2>/dev/null | cut -c8-19)" = $IMGID ] || { echo "$IMG is not $IMGID"; exit 1; }
(cd $REF && md5sum -c --quiet MD5SUMS) || { echo "$REF files differ from MD5SUMS"; exit 1; }
for f in $GS $LD $MBP $NCMB $DQ $SPB $REF/run-used/switches.sh $REF/run-used/deepseek/deepseek.env $REF/run-used/deepseek/switches.json \
         $REF/run-used/deepseek/m16-forms.txt $REF/want-switches.json $MDIR/$MFILE $MDIR/$SIDE $MDIR/dspark-conf.f32; do
  [ -s $f ] || { echo "missing $f"; exit 1; }; done
[ $ARM = x1 ] && [ -n "${MDIR_1L:-}" ] && for f in $MDIR_1L/$MFILE $MDIR_1L/$SIDE $MDIR_1L/dspark-conf.f32; do [ -s $f ] || { echo "STOP: the leader's $f missing"; exit 1; }; done
[ $(df -BM --output=avail $HOME | tail -1 | tr -dc 0-9) -ge 4000 ] || { echo "less than 4 GB free on /"; exit 1; }
. $KIT/lq-lib.sh
COMMON="--model /models/$MFILE --mm-max-patches 0 --served-model-name deepseek-v4.1-flash --tp $TPN --tp-wire exact --placement expert_tiered --host-pool-mib $HPM --ngram-placement ram=/ngram --max-num-seqs $MAXSEQS --max-model-len $MML --max-num-batched-tokens ${MNBT:-4160} --kv-cache-dtype bf16 --checkpoint-interval ${CKI:-2048} --num-speculative-tokens ${NSPECX:-$NSPEC} --prefix-cache-mib ${PCM:-86016} --prefix-cache-ttl 28800 --checkpoint-slots 512 --checkpoint-policy keep-all --prefill-span ${PSPAN:-2} --prefill-interleave ${PINTER:-8} --live --draft-window adaptive --draft-coupling on --gpu-headroom-mib ${HEADROOM:-256} ${XFLAGS:-}"
CUT=${CUT:-10,32}; PSKBI=${PSKBI:-1}
PPF="--pp-nodes 2 --pp-cut $CUT --pp-peer $PEER:$PPPORT --node-link $LINK"
why=$(preflight) || { [ "${DRYRUN:-0}" = 1 ] && echo "DRYRUN note: preflight says: $why" || { echo "preflight: $why"; exit 1; }; }
if [ "${DRYRUN:-0}" = 1 ]; then
  echo "DRYRUN $NAME ARM $ARM on $HOSTN: checks passed; model $MDIR/$MFILE, sidecar $SIDE, ref $REF, a1 ref ${XREF:-none}; would write $O"
  case $ARM in tp2ref|tp4ref|x8l) ;; *) echo "  follower: docker run --name $CNF -e ROCR_VISIBLE_DEVICES=$FCARDS ... $IMG $COMMON $PPF --pp-rank 1 ${FXFLAGS:-} --host 127.0.0.1 --port 8091" ;; esac
  case $ARM in x8f) ;; tp2ref|tp4ref) echo "  server:   docker run --name $CN -e ROCR_VISIBLE_DEVICES=$LCARDS ... $IMG $COMMON --host 127.0.0.1 --port 8090" ;;
    *) echo "  leader:   docker run --name $CN -e ROCR_VISIBLE_DEVICES=$LCARDS ... $IMG $COMMON $PPF --pp-rank 0 ${LXFLAGS:-} --host 127.0.0.1 --port 8090" ;; esac
  exit 0
fi
mkdir -p $O/mb $O/cold $O/id $O/fn $O/kill $O/u1 $REPO
[ -n "${XREF:-}" ] && cp $XREF $O/ref-a1.jsonl
cp -r $REF/run-used $REPO/run
grep -q RADIANCE_DEBUG $REPO/run/deepseek/deepseek.env && { echo "a RADIANCE_DEBUG line is in the env file: not starting"; exit 1; }
[ -n "${SIDECAR:-}" ] && sed -i "s#^RADIANCE_WEIGHT_SIDECAR=.*#RADIANCE_WEIGHT_SIDECAR=/models/$SIDECAR#" $REPO/run/deepseek/deepseek.env
eval "ESH=\${ENVSET_$HOSTN:-}"   # mx4: env-file lines (a K= line replaced, else appended)
for kv in ${ENVSET:-} $ESH; do k=${kv%%=*}; sed -i "/^$k=/d" $REPO/run/deepseek/deepseek.env; echo "$kv" >> $REPO/run/deepseek/deepseek.env; done
# This build's pipeline runs no BI segments or PSK passes (deepseek41 refuses them on a pipeline node): ds41_psk* / ds41_bi* 0 in
# the file every arm sends and in the want file (s4-run.sh's rule); DROP_SWITCHES=k1,k2 drops more, on every arm alike.
PSKBI=$PSKBI python3 - $REPO/run/deepseek/switches.json $REF/want-switches.json $O/want-switches.json <<'P'
import json, os, re, sys
f, w, wo = sys.argv[1:4]
d = json.load(open(f)); want = json.load(open(w)); off = []
drop = [k for k in os.environ.get("DROP_SWITCHES", "").split(",") if k]
for k, v in json.loads(os.environ.get("SET_SWITCHES", "{}") or "{}").items(): d[k] = v; want[k] = v   # e.g. the published pf2 values
pskbi = os.environ.get("PSKBI", "1") == "0"   # tp8 S6 / M56: BI / PSK run per node; PSKBI=0 zeroes them as S4 did
for k in list(d):
    if ((pskbi and re.match(r"ds41_(psk|bi)", k) and k != "ds41_psk_k") or k in drop) and d[k] != 0: d[k] = 0; off.append(k)
for k in list(want):
    if (pskbi and re.match(r"ds41_(psk|bi)", k) and k != "ds41_psk_k") or k in drop: want[k] = 0
json.dump(d, open(f, "w")); json.dump(want, open(wo, "w"))
print("switches set to 0 for the pipeline: " + ", ".join(off))
P
NWANT=$(python3 -c 'import json,sys; print(len(json.load(open(sys.argv[1]))))' $O/want-switches.json)
diff $REF/run-used/deepseek/switches.json $REPO/run/deepseek/switches.json > $O/switches-diff.txt
cp -r $REPO/run $O/run-used
md5sum $0 $KIT/lq-lib.sh $GS $LD $MBP $NCMB $DQ $SPB $O/run-used/switches.sh $O/run-used/deepseek/* $O/want-switches.json > $O/md5.txt

# the S3 hardware run's measurement helpers (s3hw-stage.sh's tgd / stats / pcreset / cmpid / mb / cold / gs, verbatim but the tag)
tgd() { curl -s -m 10 $URL/admin/fn4 | python3 -c 'import json,sys; g = json.load(sys.stdin); print("tailgrid %s | dcap %s" % (json.dumps(g.get("tailgrid")), json.dumps(g.get("dcap"))))' 2>&1; }
stats() { curl -s -m 20 $URL/stats > $O/fn/stats-$1.json 2>/dev/null; }
pcreset() { curl -s -m 60 -o $O/fn/reset-$1.json -w '%{http_code}' -X POST -d '' $URL/reset_prefix_cache 2>/dev/null; }
cmpid() {
  local r; r=$(timeout 300 python3 -I $LD cmp --url $URL --json $O/id/cmp-$1.json --label "$1" "$2" "$3" 2>&1 | grep -m1 '^CMPLINE ' | cut -c9-)
  echo "$1: ${r:-compare failed} ($(basename $2) vs $(basename $3))" | tee -a $O/identity.txt >> $LOG; }
mb() {   # mb N GENS LABEL [PATTERN] (19.11. TEST round 14, TESTQUEUE 22 / IDEAS #1: PATTERN e.g. 2x16 = newcomers released in pairs; default 1xN)
  local n=$1 g=$2 nm=c$1-$3 warm=10 spx="" pat=${4:-1x$1}
  case $n in 1) warm=6 ;; 4) warm=8 ;; esac
  [ -z "${4:-}" ] && [ $(( 512 - (512 / n) * (n - 1) )) -lt 16 ] && spx="--spacing $(( (512 - 16) / (n - 1) ))"   # 18.11. c64: gen // 64 = 8 leaves group 63's first request 8 tokens (mbt3 refuses)
  cool $nm
  say "mb $nm: switches $(fn4 mb-$nm) | $(tgd)"
  mark mb $nm start
  (cd $D && timeout $((warm + 35 + 1500)) python3 -I -B $NCMB --mb $MBP --mode phase --n $n --temperature 0 --tag tp8s4hw-$nm --dur $((warm + 35)) \
     --warm $warm --reqs $O/mb/$nm-reqs.jsonl --stats-prefix $O/mb/$nm-st --samples $O/mb/$nm-samp.jsonl --sched fixed --pattern $pat \
     --seed 1 $spx --window gens --gens $g --edge 0.5 --ignore-eos 1 --prompt-set fixed --reset-per-block 1 > $O/mb/$nm.txt 2>&1)
  mark mb $nm end
  local j; j=$(grep -m1 '^MB ' $O/mb/$nm.txt | cut -c4-)
  [ -n "$j" ] && python3 -c 'import json,sys; d = json.loads(sys.argv[1]); d.update(name=sys.argv[2], n=int(sys.argv[3]), gens=int(sys.argv[4])); print(json.dumps(d))' "$j" $nm $n $g >> $O/mb.jsonl
  say "mb $nm (c$n, gens $g): $(echo "${j:-NO MB LINE: $(tail -2 $O/mb/$nm.txt | tr '\n' ' ')}" | python3 -c 'import json,sys
s = sys.stdin.read()
try:
    d = json.loads(s); print("agg %s tok/s, %s tok / %s ms a decode step, acceptance %s, TTFT p50 %s s, per-stream p50 %s, %s requests, %s errors" % (d.get("agg_dec_tps"), d.get("tok_per_decode_step"), d.get("ms_decode_step"), d.get("acceptance"), d.get("ttft_p50"), d.get("per_stream_dec_p50"), d.get("requests"), d.get("errors")))
except Exception: print("VIRHE " + s[:300])')"; }
cold() {   # cold DEPTH
  local c n=$1; cool cold-$n; say "cold $n: switches $(fn4 cold-$n)"; if [ "${NORESET:-0}" = 1 ]; then c=skipped; else c=$(pcreset cold-$n); fi
  stats cold-$n-w0; mark cold $n start
  (cd $D && timeout 2400 python3 $DQ $O/cold/cold-$n.txt $1 64 > $O/cold/cold-$n.out 2>&1)
  mark cold $n end; stats cold-$n-w1
  local j; j=$(grep -m1 '^DEEPQ ' $O/cold/cold-$n.out | cut -c7-)
  [ -n "$j" ] && python3 -c 'import json,sys; d = json.loads(sys.argv[1]); d.update(depth=int(sys.argv[2])); print(json.dumps(d))' "$j" $1 >> $O/cold.jsonl
  say "cold $n (reset HTTP $c): ${j:-VIRHE no DEEPQ line: $(tail -2 $O/cold/cold-$n.out | tr '\n' ' ' | cut -c1-300)}"; }
gs() { mark id $2 start; pcreset $2 > /dev/null
  (cd $D && timeout 1800 python3 $GS $URL $O/id/$2.jsonl --conc $1 --max-tokens 192 > $O/id/$2.txt 2>&1); mark id $2 end; }
# the leader's GET also reports the follower's applied values ("peer"): a lever whose layers only the follower holds
# (ds41_e2 / ds41_engdd: Engram layers 1 and 14) reads 0 on the leader and want on the follower (s4-run.sh's read-back)
fn4() { local i; for i in 1 2 3 4 5 6; do curl -s -m 20 $URL/admin/fn4 > $O/fn/fn-$1.json 2>/dev/null
    python3 -c 'import json,sys; json.load(open(sys.argv[1]))' $O/fn/fn-$1.json 2>/dev/null && break; sleep 5; done
  python3 -c '
import json, sys
want = json.load(open(sys.argv[1])); got = json.load(open(sys.argv[2])); now = got.get("switches", {})
peer = got.get("peer", {}).get("switches", {})
fol = sorted(k for k, v in want.items() if now.get(k) != v and peer.get(k) == v)
off = {k: [v, now.get(k)] + ([peer[k]] if k in peer else []) for k, v in want.items() if now.get(k) != v and peer.get(k) != v}
extra = {k: now[k] for k in now if k not in want}
print("%d of %d switches = want%s%s%s%s" % (len(want) - len(off), len(want), "" if not fol else " (%d on the follower: %s)" % (len(fol), ",".join(fol)),
      "" if not off else " -- DIFFERENT (want, leader[, follower]): " + json.dumps(off),
      "" if not extra else " | not in want: " + json.dumps(extra), "" if not got.get("pending") else " | pending " + json.dumps(got.get("pending"))))' \
  $O/want-switches.json $O/fn/fn-$1.json 2>&1; }
alive() { ! stopped && case $ARM in
  tp2ref|tp4ref|x8l) [ -n "$(docker ps -q -f name=^/$CN$)" ] ;;
  x8f)        [ -n "$(docker ps -q -f name=^/$CNF$)" ] ;;
  *)          [ -n "$(docker ps -q -f name=^/$CN$)" ] && [ -n "$(docker ps -q -f name=^/$CNF$)" ] ;; esac; }
u1() {   # u1 PROMPT LABEL: one 1-user read (resprobe, 512 tokens; = g3tp4-ds.sh's)
  mark u1 $2 start
  (cd $D && timeout 900 python3 $SPB $1 512 $O/u1/$2-text.json > $O/u1/$2.txt 2>&1)
  mark u1 $2 end
  local j; j=$(grep -m1 '^J ' $O/u1/$2.txt | cut -c3-)
  [ -n "$j" ] && python3 -c 'import json,sys; d = json.loads(sys.argv[1]); d.update(label=sys.argv[2]); print(json.dumps(d))' "$j" $2 >> $O/u1.jsonl
  say "1u $2: ${j:-VIRHE no J line: $(tail -2 $O/u1/$2.txt | tr '\n' ' ' | cut -c1-300)}"; }
keeplogs() {   # keeplogs TAG: both containers' logs + their /tmp (AQL stamps), then remove them
  local c
  for c in $CN $CNF; do
    docker ps -a -q -f name=^/$c$ | grep -q . || continue
    docker stop -t 60 $c > /dev/null 2>&1
    docker logs -t $c 2>&1 | gzip -1 > $O/engine-$c-$1.log.gz
    docker inspect -f '{{.State.ExitCode}} {{.State.FinishedAt}}' $c > $O/exit-$c-$1.txt 2>&1
    mkdir -p $O/ctmp-$c-$1; docker cp $c:/tmp/. $O/ctmp-$c-$1/ > /dev/null 2>&1
    docker rm $c > /dev/null 2>&1
  done; }

SAMP=""; WATCH=""; TS0=$(date '+%F %T'); PAIR=1
fin() {
  local rc=$?
  trap - EXIT INT TERM HUP
  say "END (exit $rc): stopping the containers"
  keeplogs p$PAIR
  [ -n "$SAMP" ] && stopbg
  say "/dev/shm/ds41ng: $(ls /dev/shm/ds41ng 2> /dev/null | wc -l) file(s), $(du -sh /dev/shm/ds41ng 2> /dev/null | cut -f1)"
  say "NIC at the end: $(nicshow) | RoCE counters $(nicctr)"
  finlines
  say "DONE $NAME (exit $rc)"
  echo $rc > $O/EXIT; touch $O/DONE
}
trap fin EXIT
trap 'exit 130' INT TERM HUP

say "START $NAME on $HOSTN: ARM $ARM, image $IMG ($IMGID), TP$TPN a node, host pool $HPM MiB a rank, link ${LINK:-none}, peer ${PEER:-none}, model $MDIR/$MFILE ($(stat -c '%s B, inode %i' $MDIR/$MFILE)), sidecar $SIDE, a1 ref ${XREF:-none}, PPENV [${PPENV:-}], STAMP ${STAMP:-0} | switches: $(cat $O/switches-diff.txt | wc -l) diff lines | power: $(capshow) | fans: $(fanshow) | AER before: $(aershow) | $(nicshow) | RoCE counters $(nicctr) | host: governor $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null) numa_balancing $(cat /proc/sys/kernel/numa_balancing)"
startbg
# mx4: the task's host-memory stop rule (MemAvailable < MEMSTOP_GIB, default 40 GiB) beside lq-lib's heat / AER / fault rules
memwatch() { local a; while [ ! -e $O/TEMPS.stop ]; do sleep 10; a=$(awk '/^MemAvailable:/ {print int($2 / 1048576)}' /proc/meminfo)
  [ "$a" -lt ${MEMSTOP_GIB:-40} ] && { [ -e $O/STOP-MEM ] || stopsrv MEM "host MemAvailable $a GiB < ${MEMSTOP_GIB:-40} GiB"; }; done; }
memwatch &
memline pre-start
cool pre-start
cd $REPO || exit 1
mkdir -p /dev/shm/ds41ng
EXTRA=(); for e in ${PPENV:-}; do EXTRA+=(-e "$e"); done
[ "${STAMP:-0}" != 0 ] && EXTRA+=(-e RADIANCE_AQL_STAMP=$STAMP)
[ -n "${ALLOWDIFF:-}" ] && EXTRA+=(-e "RADIANCE_PP_ALLOW_DIFF=$ALLOWDIFF")   # e.g. "env RADIANCE_WEIGHT_SIDECAR" (the two machines' sidecar names)
# x1: each stage's own env (the pair's PPENV of its node) and host pool
if [ $ARM = x1 ]; then
  EXTRA_L=(); for e in ${LPPENV:-}; do EXTRA_L+=(-e "$e"); done
  EXTRA_F=(); for e in ${FPPENV:-}; do EXTRA_F+=(-e "$e"); done
  for a in EXTRA_L EXTRA_F; do
    [ "${STAMP:-0}" != 0 ] && eval "$a+=(-e RADIANCE_AQL_STAMP=$STAMP)"
    [ -n "${ALLOWDIFF:-}" ] && eval "$a+=(-e \"RADIANCE_PP_ALLOW_DIFF=\$ALLOWDIFF\")"
  done
  COMMON_F=${COMMON/--host-pool-mib $HPM /--host-pool-mib $HPMF }
fi
run_node() {   # run_node NAME CARDS PORT ARGS...
  local nm=$1 cards=$2 port=$3; shift 3
  if [ $ARM = x1 ]; then   # x1: the stage's env and host pool (the leader = $CN)
    local -a ex; local cm
    local md=$MDIR   # 28.11. (8C1N fix): the leader stage reads its own model dir (gpu02's ds41-mx4-lead sidecar), MDIR_1L
    if [ $nm = $CN ]; then ex=("${EXTRA_L[@]}"); cm=$COMMON; md=${MDIR_1L:-$MDIR}; else ex=("${EXTRA_F[@]}"); cm=$COMMON_F; fi
    docker run -d --name $nm --init --network host \
      --device /dev/kfd --device /dev/dri $( [ "$LINK" = verbs ] && echo --device /dev/infiniband ) \
      --group-add $(getent group render | cut -d: -f3) --group-add $(getent group video | cut -d: -f3) \
      --security-opt seccomp=unconfined --ulimit memlock=-1:-1 --user $(id -u):$(id -g) \
      -v $md:/models:ro -v /dev/shm/ds41ng:/ngram -v "$REPO/run/deepseek":/cfg:ro \
      --env-file $REPO/run/deepseek/deepseek.env -e ROCR_VISIBLE_DEVICES=$cards -e RADIANCE_IMAGE_ID=$IMGID \
      -e RADIANCE_PP_CONNECT_MS=3600000 "${ex[@]}" \
      $IMG $cm --host 127.0.0.1 --port $port "$@" > $O/docker-run-$nm-p$PAIR.txt 2>&1
    return
  fi
  docker run -d --name $nm --init --network host \
    --device /dev/kfd --device /dev/dri $( [ "$LINK" = verbs ] && echo --device /dev/infiniband ) \
    --group-add $(getent group render | cut -d: -f3) --group-add $(getent group video | cut -d: -f3) \
    --security-opt seccomp=unconfined --ulimit memlock=-1:-1 --user $(id -u):$(id -g) \
    -v $MDIR:/models:ro -v /dev/shm/ds41ng:/ngram -v "$REPO/run/deepseek":/cfg:ro \
    --env-file $REPO/run/deepseek/deepseek.env -e ROCR_VISIBLE_DEVICES=$cards -e RADIANCE_IMAGE_ID=$IMGID \
    -e RADIANCE_PP_CONNECT_MS=3600000 "${EXTRA[@]}" \
    $IMG $COMMON --host 127.0.0.1 --port $port "$@" > $O/docker-run-$nm-p$PAIR.txt 2>&1
}
startpair() {   # start the nodes of this arm; wait for /health on the leader (not for x8f)
  local t0=$(date +%s)
  case $ARM in
    tp2ref|tp4ref) run_node $CN $LCARDS 8090 || { say "VIRHE: the server did not start: $(cat $O/docker-run-$CN-p$PAIR.txt)"; return 1; } ;;
    x8l)    run_node $CN $LCARDS 8090 $PPF --pp-rank 0 ${LXFLAGS:-} || { say "VIRHE: the leader did not start: $(cat $O/docker-run-$CN-p$PAIR.txt)"; return 1; } ;;
    x1)     run_node $CNF $FCARDS 8091 $PPF --pp-rank 1 ${FXFLAGS:-} || { say "VIRHE: the follower did not start: $(cat $O/docker-run-$CNF-p$PAIR.txt)"; return 1; }
            sleep 5
            run_node $CN $LCARDS 8090 $PPF --pp-rank 0 ${LXFLAGS:-} || { say "VIRHE: the leader did not start: $(cat $O/docker-run-$CN-p$PAIR.txt)"; return 1; } ;;
    x8f)    run_node $CNF $FCARDS 8091 $PPF --pp-rank 1 ${FXFLAGS:-} || { say "VIRHE: the follower did not start: $(cat $O/docker-run-$CNF-p$PAIR.txt)"; return 1; }
            say "pair $PAIR: follower $(head -c 12 $O/docker-run-$CNF-p$PAIR.txt) started on cards $FCARDS, waiting for the leader"; return 0 ;;
    *)      run_node $CNF $FCARDS 8091 $PPF --pp-rank 1 || { say "VIRHE: the follower did not start: $(cat $O/docker-run-$CNF-p$PAIR.txt)"; return 1; }
            run_node $CN $LCARDS 8090 $PPF --pp-rank 0 || { say "VIRHE: the leader did not start: $(cat $O/docker-run-$CN-p$PAIR.txt)"; return 1; } ;;
  esac
  say "pair $PAIR: started (leader cards $LCARDS${PEER:+, follower cards $FCARDS}); waiting for /health"
  until curl -sf $URL/health > /dev/null; do
    sleep 5
    stopped && { say "VIRHE: a stop rule fired during the start: $(cat $O/STOP-* | tr '\n' ' ')"; return 1; }
    alive || { say "VIRHE: a container exited before /health: leader [$(docker logs $CN 2>&1 | grep -E '^E |two-node|node link|refus' | head -8 | tr '\n' ' ' | cut -c1-1500)] | follower [$(docker logs $CNF 2>&1 | grep -E '^E |two-node|node link|refus' | head -8 | tr '\n' ' ' | cut -c1-1500)]"; return 1; }
    [ $(( $(date +%s) - t0 )) -ge 3600 ] && { say "VIRHE: no /health after 3600 s"; return 1; }
  done
  say "pair $PAIR: HEALTHY after $(( $(date +%s) - t0 )) s"
  local c; for c in $CN $CNF; do docker logs $c 2>&1 | grep -E 'two-node|node link|rendezvous|deepseek41: (layer ranges|two-node)|kv cache|KV capped|weights by tier|step batch|coupling|not taken|verbs' | cut -c1-900 > $O/start-$c-p$PAIR.txt 2>/dev/null; done
  say "pair $PAIR: pipeline lines: $(grep -h 'two-node pipeline: the\|KV capped\|coupling is\|verbs .* QP' $O/start-*-p$PAIR.txt | tr '\n' '|' | cut -c1-2500)"
  memline healthy-p$PAIR
  return 0; }
switches() {   # the run's switch file: POST, per-switch probe of a refusal, switches.sh, read-back
  local code R
  code=$(curl -s -m 60 -o $O/fn/post-all-p$PAIR.json -w '%{http_code}' -X POST -H 'Content-Type: application/json' -d @$REPO/run/deepseek/switches.json $URL/admin/fn4)
  say "POST of the switches file: HTTP $code $(head -c 500 $O/fn/post-all-p$PAIR.json)"
  if [ "$code" != 200 ]; then
    python3 - $REPO/run/deepseek/switches.json $O/want-switches.json $URL $O/switches-refused-p$PAIR.json <<'P'
import json, sys, urllib.request, urllib.error
f, wf, url, out = sys.argv[1:5]
d = json.load(open(f)); want = json.load(open(wf)); bad = {}
for k, v in list(d.items()):
    if k == "epoch_bump": continue
    r = urllib.request.Request(url + "/admin/fn4", json.dumps({k: v}).encode(), {"Content-Type": "application/json"})
    try: urllib.request.urlopen(r, timeout=60).read()
    except urllib.error.HTTPError as e: bad[k] = [v, e.code, e.read().decode(errors="replace")[:400]]
for k in bad: d.pop(k, None); want.pop(k, None)
json.dump(d, open(f, "w")); json.dump(want, open(wf, "w")); json.dump(bad, open(out, "w"), indent=1)
P
    say "per-switch probe: $(python3 -c 'import json,sys; b=json.load(open(sys.argv[1])); print(len(b), "refused:", json.dumps({k: v[2][:200] for k, v in b.items()}))' $O/switches-refused-p$PAIR.json | cut -c1-2500)"
    cp $REPO/run/deepseek/switches.json $O/run-used/deepseek/switches-node.json
    NWANT=$(python3 -c 'import json,sys; print(len(json.load(open(sys.argv[1]))))' $O/want-switches.json)
  fi
  $REPO/run/switches.sh $REPO/run/deepseek/switches.json > $O/switches-sh-p$PAIR.txt 2>&1
  R=$(fn4 applied-p$PAIR); say "switches after switches.sh: $R"
  case "$R" in "$NWANT of $NWANT switches = want"*) return 0 ;; *) say "VIRHE: the switches are not the run's: no reading"; return 1 ;; esac; }
check() {   # check TAG: the two-sentence check answer
  curl -s -m 600 $URL/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "deepseek-v4.1-flash", "temperature": 0, "max_tokens": 600, "reasoning_effort": "none",
  "messages": [{"role": "user", "content": "What is the capital of Australia, and in which year did it officially become the capital? Answer in two sentences."}]}' > $O/check-answer-$1.json
  say "check answer $1: $(python3 -c 'import json,sys; d = json.load(open(sys.argv[1])); print(json.dumps(d["choices"][0]["message"].get("content")))' $O/check-answer-$1.json 2>&1 | cut -c1-400)"; }
stoppair() { keeplogs p$PAIR; PAIR=$((PAIR + 1)); }
errlines() { local c n s=""; for c in $CN $CNF; do n=$(docker logs $c 2>&1 | grep -ciE '^E |device error|hipError|HSA_STATUS_ERROR|memory access fault|page fault|illegal|aborted|segfault'); s="$s $c: $n"; done; echo "engine error lines:${s}"; }

# ---------------------------------------------------------------- x8f: the follower alone on this machine
if [ $ARM = x8f ]; then
  startpair || exit 1
  T0=$(date +%s)
  until [ -z "$(docker ps -q -f name=^/$CNF$)" ]; do
    sleep 10
    stopped && { say "VIRHE: a stop rule fired: $(cat $O/STOP-* | tr '\n' ' ')"; break; }
    [ $(( $(date +%s) - T0 )) -ge 18000 ] && { say "the follower ran 5 h: stopping it"; break; }
  done
  say "the follower exited $(docker inspect -f '{{.State.ExitCode}}' $CNF 2>/dev/null): $(docker logs $CNF 2>&1 | grep -E 'two-node|follower:|node link' | tail -5 | tr '\n' ' ' | cut -c1-1500)"
  touch $O/S4-DONE
  exit 0
fi

startpair || exit 1
switches || exit 1
cd $O
check p1
if [ -n "${ONLYCOLD:-}" ]; then cold $ONLYCOLD; say "$(errlines)"; touch $O/S4-DONE; exit 0; fi   # a bisect start: one cold prefill only
if [ "${FIRSTCOLD:-0}" = 1 ] && [[ $ARM = x8l || $ARM = x1 ]]; then   # tp8 loop: the cold 16k as the first request after the check answer, NO reset
  NORESET=1 cold 16000; alive || exit 1; cp $O/cold/cold-16000.txt $O/cold/cold-16000-first.txt
  if cmp -s $O/cold/cold-16000.txt $REF/cold/cold-16000.txt; then echo "first cold-16000 (no reset) text vs ov1: IDENTICAL" | tee -a $O/identity.txt >> $LOG; else echo "first cold-16000 (no reset) text vs ov1: DIFFERENT" | tee -a $O/identity.txt >> $LOG; fi
fi
cool id; say "identity: switches $(fn4 id)"
[ "${SKIPA1:-0}" = 1 ] || gs 1 a1   # SKIPA1=1 (tp8 loop F15 profile): no a1 probes in this start
if [ $ARM = tp2ref ]; then touch $O/REF-DONE; exit 0; fi
orc() { cool $1; mark oracle $1 start; (cd $D && timeout 900 python3 $KIT/oracle.py $2 $3 $4 $5 $6 $1 $O > $O/mb/$1.txt 2>&1); mark oracle $1 end   # orc NAME N GEN CTX WARM DUR (kit oracle.py)
  say "oracle $1: $(grep -m1 '^ORACLE ' $O/mb/$1.txt | cut -c1-900)"; }
xcells() { local xc; for xc in ${XN:-}; do cool c${xc%%:*}; mb ${xc%%:*} ${xc#*:} b1; alive || exit 1; done   # 18.11. COORD 17:48: XN="48:3 64:2" = extra cells N:GENS
  local xp xr; for xp in ${XP:-}; do xr=${xp#*:}; mb ${xp%%:*} ${xr#*:} p${xr%%:*} ${xr%%:*}; alive || exit 1; done   # 19.11. TESTQUEUE 22: XP="16:2x8:3 32:2x16:3" = extra cells N:PATTERN:GENS (name cN-pPATTERN)
  [ -n "${XORC:-}" ] && { orc $XORC; alive || exit 1; }; return 0; }   # XORC="o1-c64 64 4000 1000 20 50" = one oracle window after them
if [ $ARM = tp4ref ]; then
  setsw() {   # setsw JSON TAG: POST one switch set, then read until it is in force (<= 20 tries; s3hw-stage.sh's)
    local i code; code=$(curl -s -m 30 -o $O/fn/set-$2.json -w '%{http_code}' -X POST -H 'Content-Type: application/json' -d "$1" $URL/admin/fn4)
    for i in $(seq 20); do curl -s -m 10 $URL/admin/fn4 > $O/fn/get-$2.json; python3 -c 'import json,sys; w = json.loads(sys.argv[1]); g = json.load(open(sys.argv[2])).get("switches", {}); sys.exit(0 if all(g.get(k) == v for k, v in w.items()) else 1)' "$1" $O/fn/get-$2.json && break
      curl -s -m 30 -o /dev/null $URL/v1/completions -H 'Content-Type: application/json' -d '{"model": "deepseek-v4.1-flash", "prompt": "Hi", "max_tokens": 2, "temperature": 0}'; sleep 1; done
    say "setsw $2 $1: HTTP $code, in force after $i tries"; }
  cmpt() {   # cmpt LABEL FILE: the cold text vs ov1's and vs the pipeline run's (CMPDIR)
    local d=$3
    echo "$1: vs ov1 $(cmp -s $2 $REF/cold/cold-$d.txt && echo IDENTICAL || echo DIFFERENT)$( [ -n "${CMPDIR:-}" ] && echo ", vs the pipeline's $(cmp -s $2 $CMPDIR/cold-$d.txt && echo IDENTICAL || echo DIFFERENT)")" | tee -a $O/identity.txt >> $LOG; }
  cmpid a1-vs-ov1 $REF/id/a1.jsonl $O/id/a1.jsonl
  if [ -n "${PRECELL:-}" ]; then for pc in $PRECELL; do cool c${pc%%:*}; mb ${pc%%:*} ${pc#*:} pre; alive || exit 1; done; fi   # 20.11. TEST (COORD 13:38): PRECELL="24:1" = sanity cells (label pre) before the hold
  if [ "${TP4HOLD:-0}" = 1 ]; then   # 20.11. TEST (COORD 12:46): hold the one-machine server for hand tests (fn4 / single requests) until $O/cmd/GO, then go on
    mkdir -p $O/cmd; say "TP4HOLD: waiting for $O/cmd/GO (60 min max)"; th0=$(date +%s)
    until [ -e $O/cmd/GO ]; do sleep 3; alive || exit 1; [ $(( $(date +%s) - th0 )) -ge 3600 ] && { say "TP4HOLD: 60 min"; exit 1; }; done; say "TP4HOLD: GO, switches now $(curl -s -m 10 $URL/admin/fn4 | head -c 300)"
  fi
  if [ -n "${ARMS:-}" ]; then   # 20.11. TEST round 3 (COORD 14:26, lq-hero300-tp4f): in-process arms, file lines 'LABEL N GENS JSON' (JSON POSTed + read back in force, then mb N GENS LABEL,
    runarms() { local ln lb n g js arr; mapfile -t arr < $1   # then fn4 GET to fn/after-cN-LABEL.json); then $O/cmd/*.arms in name order until $O/cmd/END or HOLDMIN minutes
      for ln in "${arr[@]}"; do read -r lb n g js <<< "$ln"; case "$lb" in ''|'#'*) continue ;; esac
        [ "$js" != "{}" ] && setsw "$js" $lb; cool c$n; mb $n $g $lb; curl -s -m 10 $URL/admin/fn4 > $O/fn/after-c$n-$lb.json; alive || exit 1; done; }
    mkdir -p $O/cmd; runarms $ARMS; th0=$(date +%s); say "ARMS: $ARMS done; polling $O/cmd/*.arms until $O/cmd/END (${HOLDMIN:-45} min)"
    until [ -e $O/cmd/END ]; do for af in $(ls $O/cmd/*.arms 2> /dev/null | sort); do say "ARMS: $af"; runarms $af; mv $af $af.done; done
      sleep 5; alive || exit 1; [ $(( $(date +%s) - th0 )) -ge $(( ${HOLDMIN:-45} * 60 )) ] && break; done
    say "ARMS: END"; say "$(errlines)"; touch $O/REF-DONE; exit 0
  fi
  if [ "${CELLS:-}" = ms ]; then   # 20.11. TEST (COORD 12:19, the tp4 hero): x8l's milestone set on one machine, decode cells MSREP times (b1 / b2), 1u, colds; texts vs ov1 reported, not gated
    for msr in $(seq ${MSREP:-1}); do cool c4; mb 4 3 b$msr; alive || exit 1
      for n in 8 16 24 32; do cool c$n; mb $n $([ $n = 8 ] && echo 2 || echo 1) b$msr; alive || exit 1; done
      cool c1; mb 1 1 g$msr; alive || exit 1; done
    cool u1; u1 essay essay-w; u1 essay essay-r1; u1 code code-w; u1 code code-r1; alive || exit 1
    for dep in 16000 64000 130000; do cold $dep; alive || exit 1; cmpt "tp4ref cold-$dep" $O/cold/cold-$dep.txt $dep; done
    say "$(errlines)"; touch $O/MS-DONE
    if [ "${TP4HOLD:-0}" = 1 ]; then say "TP4HOLD: cells done, holding the server for BetterBench until $O/cmd/END (90 min max)"; th0=$(date +%s)
      until [ -e $O/cmd/END ]; do sleep 5; alive || exit 1; [ $(( $(date +%s) - th0 )) -ge 5400 ] && break; done; say "TP4HOLD: END"; fi
    touch $O/REF-DONE; exit 0
  fi
  if [ "${MBCELLS:-0}" = 1 ]; then   # 18.11. REPORT item 4 step 1 (READY 15:45 X7 capture): mb cells only, then the normal stop. MBSW='JSON' = fn4 set first
    [ -n "${MBSW:-}" ] && setsw "$MBSW" mbsw   # (READY 17:23 D17: '{"draft_occ": 17}'); MBN = the cells' N list (default "16 32"), gens MBG (default 1)
    for mbn in ${MBN:-16 32}; do mg=${MBG:-1}; case $mbn in *:*) mg=${mbn#*:}; mbn=${mbn%%:*} ;; esac; cool c$mbn; mb $mbn $mg b1; alive || exit 1; done   # MBN entries N or N:GENS
    xcells
    for dep in ${MBCOLD:-}; do cold $dep; alive || exit 1; done   # 19.11. TESTQUEUE 33t (owner 16:55): MBCOLD="16000 64000 130000" = cold cells after the mb cells, speed only (no text compare)
    say "$(errlines)"; touch $O/REF-DONE; exit 0
  fi
  if [ "${D2CELLS:-0}" = 1 ]; then   # 18.11. audit D2 (audit-1118/REPORT.md section 5 item 2): one machine, O1 + O2 (kit oracle.py) + mb c16 / c32 gens G16 / G32
    orc o1-c32 32 4000 1000 25 65; alive || exit 1; orc o1-c16 16 4000 1000 20 55; alive || exit 1
    orc o2-c32 32 512 4 20 60; alive || exit 1; orc o2-c16 16 512 4 20 55; alive || exit 1
    cool c16; mb 16 ${G16:-3} b1; alive || exit 1
    cool c32; mb 32 ${G32:-3} b1; alive || exit 1
    say "$(errlines)"; touch $O/REF-DONE; exit 0
  fi
  if [ "${PFREP:-0}" = 1 ]; then   # 18.11. FINDINGS F43 D2: one node, cold 16k + its NORESET repeat at sched_tail_inner 1 (the kit's) and 0
    for tiv in 1 0; do
      [ $tiv = 0 ] && setsw '{"sched_tail_inner": 0}' ti0
      cold 16000; alive || exit 1; cmpt "tp4ref ti$tiv cold-16000" $O/cold/cold-16000.txt 16000; cp $O/cold/cold-16000.txt $O/cold/cold-16000-ti$tiv-reset.txt
      NORESET=1 cold 16000; alive || exit 1; cmpt "tp4ref ti$tiv cold-16000 NORESET repeat ($(grep -m1 '^DEEPQ ' $O/cold/cold-16000.out | grep -o '"cached": [0-9]*'))" $O/cold/cold-16000.txt 16000; cp $O/cold/cold-16000.txt $O/cold/cold-16000-ti$tiv-noreset.txt
    done
    touch $O/REF-DONE; exit 0
  fi
  for dep in 16000 64000; do cold $dep; alive || exit 1; cmpt "tp4ref cold-$dep (the pipeline's switches)" $O/cold/cold-$dep.txt $dep; done
  setsw '{"ds41_bi": 6}' bi6; cp $O/cold/cold-16000.txt $O/cold/cold-16000-base.txt
  cold 16000; alive || exit 1; cmpt "tp4ref cold-16000 + ds41_bi 6" $O/cold/cold-16000.txt 16000; cp $O/cold/cold-16000.txt $O/cold/cold-16000-bi6.txt
  setsw '{"ds41_bi": 0, "exl3_xr": 3}' xr3
  cold 16000; alive || exit 1; cmpt "tp4ref cold-16000 + exl3_xr 3 (ds41_bi 0)" $O/cold/cold-16000.txt 16000; cp $O/cold/cold-16000.txt $O/cold/cold-16000-xr3.txt
  setsw '{"ds41_bi": 6, "exl3_xr": 3}' bi6xr3
  cold 16000; alive || exit 1; cmpt "tp4ref cold-16000 + ds41_bi 6 + exl3_xr 3" $O/cold/cold-16000.txt 16000; cp $O/cold/cold-16000.txt $O/cold/cold-16000-bi6xr3.txt
  touch $O/REF-DONE; exit 0
fi
if [ $ARM = frz ] || [ "${SKIPA1:-0}" = 1 ]; then :; else cmpid a1-vs-ref $O/ref-a1.jsonl $O/id/a1.jsonl; fi
if [ "${SELFREF:-0}" = 1 ] && [ -s $O/id/a1.jsonl ]; then   # 18.11. round 7 (another quantisation, rule B): later a1 / loadid compare against THIS start's a1
  cp $O/ref-a1.jsonl $O/ref-a1-ov1.jsonl; cp $O/id/a1.jsonl $O/ref-a1.jsonl; say "SELFREF: the variants' a1 / loadid compare against this start's own a1 (ov1's kept as ref-a1-ov1.jsonl)"; fi
say "$(errlines)"
alive || exit 1

if [[ $ARM = x8l || $ARM = x1 ]]; then
  idline() { echo "$*" | tee -a $O/identity.txt >> $LOG; }
    setsw() {   # setsw JSON TAG: POST one switch set (want file updated), then read until it is in force on the leader (<= 20 tries)
      local i code; code=$(curl -s -m 30 -o $O/fn/set-$2.json -w '%{http_code}' -X POST -H 'Content-Type: application/json' -d "$1" $URL/admin/fn4)
      [ "$code" = 200 ] || { say "setsw $2 $1: HTTP $code $(head -c 600 $O/fn/set-$2.json)"; return 1; }
      python3 -c 'import json,sys; w = json.load(open(sys.argv[1])); w.update(json.loads(sys.argv[2])); json.dump(w, open(sys.argv[1], "w"))' $O/want-switches.json "$1"
      for i in $(seq 20); do curl -s -m 10 $URL/admin/fn4 > $O/fn/get-$2.json; python3 -c 'import json,sys; w = json.loads(sys.argv[1]); g = json.load(open(sys.argv[2])).get("switches", {}); sys.exit(0 if all(g.get(k) == v for k, v in w.items()) else 1)' "$1" $O/fn/get-$2.json && break
        curl -s -m 30 -o /dev/null $URL/v1/completions -H 'Content-Type: application/json' -d '{"model": "deepseek-v4.1-flash", "prompt": "Hi", "max_tokens": 2, "temperature": 0}'; sleep 1; done
      say "setsw $2 $1: HTTP $code, in force after $i tries; peer $(python3 -c 'import json,sys; w = json.loads(sys.argv[1]); g = json.load(open(sys.argv[2])).get("peer", {}).get("switches", {}); print(json.dumps({k: g.get(k) for k in w}))' "$1" $O/fn/get-$2.json 2>&1)"; }
    repc() {   # repc DEPTH LABEL (18.11. READY 09:21 P21; a variant's CELLS with ',rep'): the depth once more WITHOUT the prefix reset
      NORESET=1 cold $1; alive || return 1; cp $O/cold/cold-$1.txt $O/cold/cold-$1-$2-noreset.txt
      local cq; cq=$(grep -m1 '^DEEPQ ' $O/cold/cold-$1.out | grep -o '"cached": [0-9]*')
      if cmp -s $O/cold/cold-$1.txt $REF/cold/cold-$1.txt; then idline "variant $2 cold-$1 NORESET repeat text vs ov1: IDENTICAL ($cq)"
      else idline "variant $2 cold-$1 NORESET repeat text vs ov1: DIFFERENT ($cq; $(cmp $O/cold/cold-$1.txt $REF/cold/cold-$1.txt 2>&1 | head -1))"; fi; }
    runvar() {   # runvar LABEL CELLS JSON: CELLS = comma list of a1,c8,c16,c32,cold (one block each) on the running pair, then the keys back
      local lb=$1 cl=",$2," js=$3 undo
      undo=$(curl -s -m 10 $URL/admin/fn4 | python3 -c 'import json,sys; g = json.load(sys.stdin).get("switches", {}); w = json.loads(sys.argv[1]); print(json.dumps({k: g.get(k, 0) for k in w}))' "$js")
      say "VARIANT $lb: $js (undo $undo)"
      setsw "$js" v-$lb || { idline "variant $lb: REFUSED $(head -c 400 $O/fn/set-v-$lb.json)"; return 0; }
      case $cl in *,a1,*) gs 1 a1-$lb; cmpid a1-$lb-vs-ref $O/ref-a1.jsonl $O/id/a1-$lb.jsonl; alive || return 1 ;; esac
      case $cl in *,c8,*) cool c8; mb 8 ${VG8:-2} $lb; alive || return 1 ;; esac   # VG8 (n9r9 23.11., COORD 22:43 low-load hunt): gens of a variant c8, default 2 as before
      case $cl in *,c4,*) cool c4; mb 4 ${VG4:-3} $lb; alive || return 1 ;; esac   # n9r9 23.11. (COORD 22:43): c4 in a variant, VG4 gens (default 3 = the milestone c4)
      case $cl in *,c1,*) cool c1; mb 1 ${VG1:-1} $lb; alive || return 1 ;; esac   # t4r4 22.11. (COORD 21:37 c1 read): c1 + 1u essay / code in a variant
      case $cl in *,u1,*) cool u1; u1 essay essay-$lb; u1 code code-$lb; alive || return 1 ;; esac
      case $cl in *,c16,*) cool c16; mb 16 ${VG16:-1} $lb; alive || return 1 ;; esac   # VG16 / VG32 (18.11. D3): gens of a variant's cell
      case $cl in *,c32,*) cool c32; mb 32 ${VG32:-1} $lb; alive || return 1 ;; esac
      local lc; for lc in 4 16 32; do case $cl in *,loadid$lc,*) cool loadid$lc; mark id loadid$lc-$lb start
        (cd $D && timeout 1800 python3 -I $LD run --url $URL --gs $GS --mb $MBP --out $O/id/loadid$lc-$lb.jsonl --conc $lc > $O/id/loadid$lc-$lb.txt 2>&1)
        mark id loadid$lc-$lb end; say "loadid c$lc $lb: $(grep -m1 '^LOADID ' $O/id/loadid$lc-$lb.txt | cut -c1-900)"
        cmpid loadid$lc-$lb-vs-ref $O/ref-a1.jsonl $O/id/loadid$lc-$lb.jsonl; alive || return 1 ;; esac; done
      case $cl in *,cold,*) cold 16000; alive || return 1; cp $O/cold/cold-16000.txt $O/cold/cold-16000-$lb.txt
        if cmp -s $O/cold/cold-16000.txt $REF/cold/cold-16000.txt; then idline "variant $lb cold-16000 text vs ov1: IDENTICAL"; else idline "variant $lb cold-16000 text vs ov1: DIFFERENT"; fi
        case $cl in *,rep,*) repc 16000 $lb || return 1 ;; esac ;; esac
      local dep; for dep in 64000 130000; do case $cl in *,cold${dep%000},*) cold $dep; alive || return 1; cp $O/cold/cold-$dep.txt $O/cold/cold-$dep-$lb.txt
        if cmp -s $O/cold/cold-$dep.txt $REF/cold/cold-$dep.txt; then idline "variant $lb cold-$dep text vs ov1: IDENTICAL"; else idline "variant $lb cold-$dep text vs ov1: DIFFERENT ($(cmp $O/cold/cold-$dep.txt $REF/cold/cold-$dep.txt 2>&1 | head -1))"; fi
        case $cl in *,rep,*) repc $dep $lb || return 1 ;; esac ;; esac; done
      say "variant $lb $(errlines)"; touch $O/VAR-$lb.done
      setsw "$undo" u-$lb || return 1; }
    variants() {
    if [ -n "${SWX:-}" ] && [ -s "$SWX" ]; then
      while read -r lb cl js; do [ -z "$lb" ] && continue; runvar "$lb" "$cl" "$js" < /dev/null || exit 1; done < "$SWX"
    fi
    if [ "${HOLD:-0}" = 1 ]; then
      mkdir -p $O/cmd; local_t0=$(date +%s); say "HOLD: polling $O/cmd/*.var (END ends; ${HOLDMIN:-45} min idle)"
      while :; do
        [ -e $O/cmd/END ] && { say "HOLD: END"; break; }
        f=$(ls $O/cmd/*.var 2>/dev/null | sort | head -1)
        if [ -n "$f" ]; then mv $f $f.run; while read -r lb cl js; do [ -z "$lb" ] && continue; runvar "$lb" "$cl" "$js" < /dev/null || exit 1; done < $f.run; mv $f.run ${f%.var}.done; local_t0=$(date +%s)
        else sleep 5; alive || exit 1; [ $(( $(date +%s) - local_t0 )) -ge $(( ${HOLDMIN:-45} * 60 )) ] && { say "HOLD: idle ${HOLDMIN:-45} min"; break; }; fi
      done
    fi
    }
  CA=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["choices"][0]["message"].get("content"))' $O/check-answer-p1.json 2>/dev/null)
  CR=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["choices"][0]["message"].get("content"))' $REF/check-answer.json 2>/dev/null)
  [ "$CA" = "$CR" ] && idline "check answer vs ov1: IDENTICAL" || idline "check answer vs ov1: DIFFERENT (ov1: $CR)"
  if [ "${CELLS:-full}" = vq ]; then   # the loop's quick screen -- c8, c32, cold 16k, one block each; then SWX / HOLD variants
    [ "${C8:-0}" = 1 ] && { cool c8; mb 8 2 b1; alive || exit 1; }
    [ "${NOC16:-0}" = 1 ] || { cool c16; mb 16 ${G16:-1} b1; alive || exit 1; }   # NOC16=1: c32 only (F15 profile); G16 / G32 = gens (18.11. audit D1: >= 70-s cells)
    [ "${NOC32:-0}" = 1 ] || { cool c32; mb 32 ${G32:-1} b1; alive || exit 1; }   # NOC32=1 (18.11. COORD 17:48): no c32 cell
    xcells
    if [ "${NOCOLD:-0}" != 1 ]; then
      cold 16000; alive || exit 1
      if cmp -s $O/cold/cold-16000.txt $REF/cold/cold-16000.txt; then idline "cold-16000 text vs ov1: IDENTICAL"; else idline "cold-16000 text vs ov1: DIFFERENT ($(cmp $O/cold/cold-16000.txt $REF/cold/cold-16000.txt 2>&1 | head -1))"; fi
      cp $O/cold/cold-16000.txt $O/cold/cold-16000-base.txt
    fi
    say "$(errlines)"; say "NIC after the cells: $(nicshow) | RoCE counters $(nicctr)"; touch $O/VQ-DONE
    variants
    touch $O/S4-DONE; exit 0
  fi
  if [ "${CELLS:-full}" = pf ]; then   # the loop's prefill arm: cold 16k (+ 64k / 130k with PFDEEP=1), texts vs ov1; then variants
    for dep in 16000 $( [ "${PFDEEP:-0}" = 1 ] && echo 64000 130000 ); do
      cold $dep; alive || exit 1
      if cmp -s $O/cold/cold-$dep.txt $REF/cold/cold-$dep.txt; then idline "cold-$dep text vs ov1: IDENTICAL ($(wc -c < $O/cold/cold-$dep.txt) B)"
      else idline "cold-$dep text vs ov1: DIFFERENT ($(cmp $O/cold/cold-$dep.txt $REF/cold/cold-$dep.txt 2>&1 | head -1))"; fi
      if [ "${PFREP:-0}" = 1 ]; then   # 18.11. READY 09:21 P21: the same depth once more WITHOUT the reset (resumes at the tail snapshot)
        cp $O/cold/cold-$dep.txt $O/cold/cold-$dep-reset.txt; NORESET=1 cold $dep; alive || exit 1; cp $O/cold/cold-$dep.txt $O/cold/cold-$dep-noreset.txt
        if cmp -s $O/cold/cold-$dep.txt $REF/cold/cold-$dep.txt; then idline "cold-$dep NORESET repeat text vs ov1: IDENTICAL ($(grep -m1 '^DEEPQ ' $O/cold/cold-$dep.out | grep -o '"cached": [0-9]*'))"
        else idline "cold-$dep NORESET repeat text vs ov1: DIFFERENT ($(grep -m1 '^DEEPQ ' $O/cold/cold-$dep.out | grep -o '"cached": [0-9]*'); $(cmp $O/cold/cold-$dep.txt $REF/cold/cold-$dep.txt 2>&1 | head -1))"; fi
      fi
    done
    say "$(errlines)"; touch $O/PF-DONE
    variants
    touch $O/S4-DONE; exit 0
  fi
  if [ "${CELLS:-full}" = ms ]; then   # the loop's milestone set, one block each
    for msr in $(seq ${MSREP:-1}); do   # 20.11. TEST (COORD 09:45 hero run): MSREP=2 = every decode cell twice (labels b1 / b2, g1 / g2)
    cool c4; mb 4 3 b$msr; alive || exit 1
    for n in 8 16 24 32; do cool c$n; mb $n $([ $n = 8 ] && echo 2 || echo 1) b$msr; alive || exit 1; done
    cool c1; mb 1 1 g$msr; alive || exit 1
    done
    cool u1; u1 essay essay-w; u1 essay essay-r1; u1 code code-w; u1 code code-r1
    python3 -c '
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
for p, want in (("essay", sys.argv[2]), ("code", sys.argv[3])):
    m = sorted(set(r.get("text_md5") for r in rows if r.get("prompt") == p))
    t = [r.get("decode_tps") or r.get("tok_s") or r.get("dec_tps") or 0 for r in rows if r.get("prompt") == p and "-w" not in r.get("label", "")]
    print("1u %s text md5 vs ov1 %s: %s (md5 %s); tok/s %s" % (p, want, "IDENTICAL" if m == [want] else "DIFFERENT", " ".join(map(str, m)), t))' \
      $O/u1.jsonl $ESSAY_MD5 $CODE_MD5 2>&1 | tee -a $O/identity.txt >> $LOG
    alive || exit 1
    for dep in 16000 64000 130000; do
      cold $dep; alive || exit 1
      if cmp -s $O/cold/cold-$dep.txt $REF/cold/cold-$dep.txt; then idline "cold-$dep text vs ov1: IDENTICAL ($(wc -c < $O/cold/cold-$dep.txt) B)"
      else idline "cold-$dep text vs ov1: DIFFERENT ($(cmp $O/cold/cold-$dep.txt $REF/cold/cold-$dep.txt 2>&1 | head -1))"; fi
    done
    say "$(errlines)"; say "NIC after the cells: $(nicshow) | RoCE counters $(nicctr)"; touch $O/MS-DONE
    variants
    touch $O/S4-DONE; exit 0
  fi
  if [ "${CELLS:-full}" = lanes ]; then   # coordinator 18:10: c8, c16, c4, c24, c32, 1 request, then c1 and the colds
    cool c8; mb 8 2 b1; mb 8 2 b2; alive || exit 1
    cool c16; mb 16 1 b1; mb 16 1 b2; alive || exit 1
    cool c4; mb 4 3 w; mb 4 3 b1; mb 4 3 b2; alive || exit 1
    for n in 24 32; do cool c$n; mb $n 1 b1; mb $n 1 b2; alive || exit 1; done
    CELLS=lanes2
  fi
  if [ "${CELLS:-full}" != id ] && [ "${CELLS:-full}" != lanes2 ]; then
    cool c8; mb 8 2 b1; mb 8 2 b2; alive || exit 1
    cool c16; mb 16 1 b1; mb 16 1 b2; alive || exit 1
  fi
  if [ "${CELLS:-full}" != speed ]; then
    cool u1-essay; for b in 1 2; do u1 essay essay-b$b-w; for k in 1 2 3; do u1 essay essay-b$b-r$k; done; done
    cool u1-code; u1 code code-w; for k in 1 2 3; do u1 code code-r$k; done
    python3 -c '
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
for p, want, bar in (("essay", sys.argv[2], 99.6), ("code", sys.argv[3], 171.8)):
    m = sorted(set(r.get("text_md5") for r in rows if r.get("prompt") == p))
    t = sorted(r.get("decode_tps") or r.get("tok_s") or r.get("dec_tps") or 0 for r in rows if r.get("prompt") == p and "-w" not in r.get("label", ""))
    med = t[len(t) // 2] if t else 0
    print("1u %s text md5 vs ov1 %s: %s (%d reads, md5 %s); tok/s median %.1f vs the 0.97x bar %.1f: %s" % (p, want, "IDENTICAL" if m == [want] else "DIFFERENT", len(t), " ".join(map(str, m)), med, bar, "PASS" if med >= bar else "FAIL"))' \
      $O/u1.jsonl $ESSAY_MD5 $CODE_MD5 2>&1 | tee -a $O/identity.txt >> $LOG
    alive || exit 1
  fi
  if [ "${CELLS:-full}" = lanes2 ]; then cool c1; mb 1 1 g1; alive || exit 1
  elif [ "${CELLS:-full}" != id ]; then
    cool c1; mb 1 1 g1; alive || exit 1
    cool c4; mb 4 3 w; mb 4 3 b1; mb 4 3 b2; alive || exit 1
    for n in 24 32; do cool c$n; mb $n 1 b1; mb $n 1 b2; alive || exit 1; done
  fi
  if [ "${CELLS:-full}" != speed ]; then
    for dep in 16000 64000 130000; do
      cold $dep; alive || exit 1
      if cmp -s $O/cold/cold-$dep.txt $REF/cold/cold-$dep.txt; then idline "cold-$dep text vs ov1: IDENTICAL ($(wc -c < $O/cold/cold-$dep.txt) B)"
      else idline "cold-$dep text vs ov1: DIFFERENT ($(cmp $O/cold/cold-$dep.txt $REF/cold/cold-$dep.txt 2>&1 | head -1))"; fi
    done
  fi
  say "$(errlines)"
  say "switches at the end: $(fn4 end)"
  memline end
  touch $O/S4-DONE
  exit 0
fi

if [ $ARM = frz ]; then
  # three freeze / kill calls, a new pair each (hw-freeze.sh removes both containers); the leader's worst case is its
  # RADIANCE_PP_RECV_DEADLINE_MS (PPENV), the design's 2-3 s is the pass
  for v in follower leader kill-leader; do
    touch $O/NOENGCHECK
    say "freeze call $v (pair $PAIR): $(bash $KIT/hw-freeze.sh $CN $CNF $URL $v 1.5 180 2>&1 | tr '\n' ' ' | cut -c1-1500)"
    say "AER / kernel after $v: $(aershow)"
    stoppair; rm -f $O/NOENGCHECK; sleep 5
    [ -z "$(docker ps -aq)" ] || { say "containers left after $v: $(docker ps -a --format '{{.Names}} {{.Status}}' | tr '\n' ' '); removing"; docker rm -f $CN $CNF > /dev/null 2>&1; }
    startpair || exit 1
    switches || exit 1
  done
  check p$PAIR
  say "check answer after the freeze calls vs pair 1: $(cmp -s <(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["choices"][0]["message"].get("content"))' $O/check-answer-p1.json) <(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["choices"][0]["message"].get("content"))' $O/check-answer-p$PAIR.json) && echo IDENTICAL || echo DIFFERENT)"
  say "$(errlines)"
  touch $O/S4-DONE
  exit 0
fi

# pp / ppv: speed as information, a cold prefill
cool c1; mb 1 1 g1; alive || exit 1
cool c4; mb 4 3 b1; alive || exit 1
cool c8; mb 8 2 b1; alive || exit 1
cold 16000; alive || exit 1
say "$(errlines)"
say "NIC after the cells: $(nicshow) | RoCE counters $(nicctr)"
if [ $ARM = ppv ]; then touch $O/S4-DONE; exit 0; fi

# the clean stop of the follower: docker stop (SIGTERM) -> the follower exits 0, the leader ends naming it
say "stop test: docker stop $CNF"; touch $O/NOENGCHECK
KT=$(date +%s.%N); docker stop -t 60 $CNF > /dev/null 2>&1; FT=$(python3 -c "import time; print('%.2f' % (time.time() - $KT))")
for i in $(seq 1 120); do [ -n "$(docker ps -q -f name=^/$CN$)" ] || break; sleep 0.25; done
LT=$(python3 -c "import time; print('%.2f' % (time.time() - $KT))")
say "stop test: the follower exited $(docker inspect -f '{{.State.ExitCode}}' $CNF) after $FT s; the leader $( [ -n "$(docker ps -q -f name=^/$CN$)" ] && echo "STILL RUNNING after $LT s" || echo "exited $(docker inspect -f '{{.State.ExitCode}}' $CN) after $LT s") | follower: $(docker logs $CNF 2>&1 | grep -E 'follower:|stop' | tail -2 | tr '\n' ' ' | cut -c1-500) | leader: $(docker logs $CN 2>&1 | grep -E '^E |two-node|follower|stopp' | tail -3 | tr '\n' ' ' | cut -c1-700)"
stoppair; rm -f $O/NOENGCHECK
startpair || exit 1
switches || exit 1
cd $O
check p$PAIR
gs 1 a1r
cmpid a1r-vs-a1 $O/id/a1.jsonl $O/id/a1r.jsonl
alive || exit 1

# the kill test: 4 streaming requests mid-generation, the follower SIGKILLed 20 s in; every request must end (an error); PASS when
# the last one ends within 3 s of the kill (PLAN 5 S8's bound) and the leader exits non-0
say "kill test: 4 streaming requests, then docker kill $CNF at +20 s"
(cd $O && timeout 400 python3 -I $KIT/killload.py $URL 4 200 $O/kill/reqs.jsonl > $O/kill/load.txt 2>&1) &
LP=$!
sleep 20
touch $O/NOENGCHECK
KT=$(date +%s.%N); docker kill $CNF > /dev/null 2>&1
for i in $(seq 1 240); do [ -n "$(docker ps -q -f name=^/$CN$)" ] || break; sleep 0.25; done
LE=$(docker inspect -f '{{.State.ExitCode}}' $CN 2>/dev/null); LT=$(python3 -c "import time; print('%.2f' % (time.time() - $KT))")
wait $LP; LRC=$?
say "kill test: the leader $( [ -n "$(docker ps -q -f name=^/$CN$)" ] && echo "STILL RUNNING after 60 s" || echo "process exited $LE ${LT} s after the kill") | load exit $LRC: $(tail -1 $O/kill/load.txt | cut -c1-400) | leader's lines: $(docker logs -t $CN 2>&1 | grep -E '^[^ ]+ E |two-node pipeline: (the link|step)' | tail -3 | tr '\n' ' ' | cut -c1-900)"
python3 -I $KIT/killsum.py $O/kill/reqs.jsonl $KT 2>&1 | tee -a $LOG
touch $O/S4-DONE
exit 0
