#!/bin/bash
# agx-all.sh RUN FORM (dev1129 ALL 29.11.; = prb/kit/prbagx.sh generalised to every track's AgentX form on the COMBINED image): ONE held
# AgentX c32 start of the pair (gpu02 leader + gpu03 follower) on the handover's s-run form (HANDOVER-2026-11-29 section 2: the tp8-s4
# kit's mx4-lq-run.sh x8f on gpu03 + x8l on gpu02 from a per-node env file, HOLD=1), then the handover's client posts (run1.sh's four
# fn4 blobs, read from s19-prb0's leader log: ref/s19-prb0-run1-posts.txt) and per ARM one more fn4 blob, /reset_prefix_cache and the
# AgentX harness (agentx-harness 1.0.14 via ~/gpu/agentx/run-agentx.sh: c32, DATASET=full, WARMUP_PER_LANE=1, thinking high,
# keep-alive 300) over a tunnel to gpu02:8090; then cmd/END. FORM = the env's start-time deltas (mkenv-all.py; env/NODE/env-all-FORM.sh):
#   B    s19's env as is on the combined image (every new switch unset). Arm b = s19's fifth post. THE BASE START: needed when the cards
#        are not at 210 W / -50 mV (s19 / s21's state); at 210 W / -50 mV s19 / s21 are the reference and B is the exactness + noise check.
#   H    XPF's held start (levers XKP + XSP in process): xpf_klist 0 and ds41_wmk 80019 at start, R4D_MXF_XSP=8, headroom 288 MiB on both
#        nodes. First (before run1's posts, at the start's switches) the identity variants through the harness's HOLD cmd/*.var:
#        'k a1,loadid32 {"xpf_klist":31}' and 'x a1,loadid32 {"ds41_wmk":19}' -> 20 / 20 IDENTICAL vs the start's own a1 (SELFREF).
#        Then run1's posts with post 2's ds41_wmk 40019 -> 120019 (s19's DQ64 bit kept, XSP kept off), and the arms (10 min each):
#        r (both off) / k (XKP all paths, W 4) / x (XSP on) / kx (both) / r2 (both off). ds41_wmk: + 40000 = DQ64 (s19's post 2),
#        + 80000 = XSP off (libr4d r4d_ds41_ggml.hip); xpf's own kit wrote r 80019 / x 19, which drop DQ64 once run1's posts are in.
#   PSR  KVS lever PSR (latent slots serve prompt steps only, slots 3,145,728 -> 1,081,344): arm psr = s19's fifth post, 20 min.
#   C2 / L / C   PRB: RADIANCE_STEP_BT_TOKENS 262144 / + LLP (lane 0 at 131072, lane 1 not capped, long requests on lane 1) / 131072.
#   P / PB       PRB lever PLG (RADIANCE_PP_PRB=1 at start): arms gl (K 1 + PLG-L) and g (K 1) / PB = P + PHK (KEEP_FROM 20), arm gl.
#   A+B+..       a later combined start (e.g. PSR+L): its env is made by mkenv-all.py at the call (env/NODE/env-all-A+B.sh), arm 'all'.
# Power: the cards run at whatever cap they have. capnow.sh (read-only) reads each node's four pair cards; the start passes
# CAPW / VOFF = those values to mx4-lq-run.sh (its preflight checks caps == CAPW, offsets == VOFF instead of 210 W / -50 mV) and
# refuses mixed caps; it never writes a cap. The log line names the cap and the reference the comparison needs at that cap.
# Env: ARMS='label=json ...', ARMMIN (default 20; H 10), INSTALL=1 (copy the two env files into tp8-s4/kit on both nodes first -- the
# only node writes besides the run itself), DRYRUN=1 (no node write, no start: local checks + each node's read-only facts; NODEDRY=1
# adds mx4-lq-run.sh's own DRYRUN on each node with the env passed inline, which writes nothing), NOFANCHK=1 (passed to the node
# harness: skip its fan-curve check, only if the owner changed the curves), MINAV (GiB MemAvailable stop rule, default 40).
set -uo pipefail
RUN=${1:?RUN}; F=${2:?FORM: B H PSR C2 L C P PB or A+B}; K=$(cd "$(dirname "$0")" && pwd); KN=/home/mikoskinen/gpu/ds41/tp8-s4/kit
TAG=$(cat $K/../TAG); ENVF=env-all-$F.sh; R=gpu/ds41/exl3-test/runs/xdsm/tp8loop/$RUN; S19=gpu/ds41/exl3-test/runs/xdsm/tp8loop/s19-prb0
P0='{"pp_prb_x":0}'; H0='"xpf_klist":0,"ds41_wmk":120019'; H1='"xpf_klist":31,"ds41_wmk":120019'; H2='"xpf_klist":0,"ds41_wmk":40019'; H3='"xpf_klist":31,"ds41_wmk":40019'
case $F in B) DA="b=$P0" ;; H) DA="r={$H0} k={$H1} x={$H2} kx={$H3} r2={$H0}" ;; PSR) DA="psr=$P0" ;; C2) DA="c2=$P0" ;; L) DA="l=$P0" ;;
  C) DA="c=$P0" ;; P) DA='gl={"pp_prb_x":1163892603} g={"pp_prb_x":90150779}' ;; PB) DA='gl={"pp_prb_x":1163892603}' ;; *+*) DA="all=$P0" ;;
  *) echo "FORM: B H PSR C2 L C P PB or A+B"; exit 1 ;; esac
ARMS=${ARMS:-$DA}; [ $F = H ] && ARMMIN=${ARMMIN:-10}; ARMMIN=${ARMMIN:-20}
O=$K/runs/agx-$RUN.log; LP=${LP:-18197}; U=http://127.0.0.1:$LP; G=$K/runs/agx-$RUN; mkdir -p $K/runs
say() { echo "$(date '+%F %T') $*" | tee -a $O; }
# ---- local checks (always): the env files = mkenv-all.py of the node's s19 env (ref/NODE/env-s19-prb0.sh = the node's live copy, md5 below)
for n in gpu02 gpu03; do
  [ -s $K/env/$n/$ENVF ] || python3 -I $K/mkenv-all.py $K/ref/$n/env-s19-prb0.sh $K/env/$n/$ENVF $TAG $F > /dev/null || exit 1
  python3 -I $K/mkenv-all.py $K/ref/$n/env-s19-prb0.sh $K/runs/.chk-$n.sh $TAG $F > $K/runs/.chk-$n.words || exit 1
  cmp -s $K/runs/.chk-$n.sh $K/env/$n/$ENVF || { echo "$n $ENVF is not mkenv-all.py's output for $F (edited by hand?)"; exit 1; }
  bash -n $K/env/$n/$ENVF || { echo "$n $ENVF: bash syntax"; exit 1; }; done
mapfile -t POSTS < $K/ref/s19-prb0-run1-posts.txt
[ ${#POSTS[@]} = 5 ] || { echo "ref/s19-prb0-run1-posts.txt: ${#POSTS[@]} lines, not 5"; exit 1; }
case $F in *H*) POSTS[1]=${POSTS[1]/\"ds41_wmk\":40019/\"ds41_wmk\":120019}; [[ ${POSTS[1]} == *'"ds41_wmk":120019'* ]] || { echo "post 2 has no ds41_wmk 40019"; exit 1; } ;; esac
for js in "${POSTS[@]:0:4}"; do python3 -c 'import json,sys; json.loads(sys.argv[1])' "$js" || { echo "post not JSON: $js"; exit 1; }; done
for a in $ARMS; do python3 -c 'import json,sys; json.loads(sys.argv[1])' "${a#*=}" || { echo "arm $a: not JSON"; exit 1; }; done
[ -x $HOME/gpu/agentx/run-agentx.sh ] || { echo "no ~/gpu/agentx/run-agentx.sh"; exit 1; }
# ---- power (read-only): the pair's cards on each node
CAP2=$(bash $K/../capnow.sh gpu02 c4:00 83:00 48:00 03:00) || { echo "gpu02 cards: $CAP2 -- not starting on mixed caps"; exit 1; }
CAP3=$(bash $K/../capnow.sh gpu03 c4:00 9d:00 48:00 03:00) || { echo "gpu03 cards: $CAP3 -- not starting on mixed caps"; exit 1; }
CW2=$(echo $CAP2 | grep -o 'CAPW=[0-9]*' | cut -d= -f2); CV2=$(echo $CAP2 | grep -o 'VOFF=[-0-9]*' | cut -d= -f2)
CW3=$(echo $CAP3 | grep -o 'CAPW=[0-9]*' | cut -d= -f2); CV3=$(echo $CAP3 | grep -o 'VOFF=[-0-9]*' | cut -d= -f2)
if [ "$CW2/$CV2/$CW3/$CV3" = "210/-50/210/-50" ]; then REFL="210 W / -50 mV = s19 / s21's state: reference s19 206.5 / s21 189.1 out tok/s (473 / 456 req), no base start needed"
else REFL="gpu02 $CW2 W / $CV2 mV, gpu03 $CW3 W / $CV3 mV != s19's 210 W / -50 mV: s19 / s21 are NOT this cap's reference -- run FORM B at this cap first and read every start against it"; fi
NODEV2="CAPW=$CW2 VOFF=$CV2${NOFANCHK:+ NOFANCHK=1}"; NODEV3="CAPW=$CW3 VOFF=$CV3${NOFANCHK:+ NOFANCHK=1}"
if [ "${DRYRUN:-0}" != 0 ]; then
  echo "DRYRUN $RUN $F: env $ENVF (gpu02 $(md5sum < $K/env/gpu02/$ENVF | cut -c1-8) / gpu03 $(md5sum < $K/env/gpu03/$ENVF | cut -c1-8)); words vs s19's env (gpu02): $(cat $K/runs/.chk-gpu02.words | cut -c1-600)"
  echo "  power: gpu02 [$CAP2] gpu03 [$CAP3] -> node env $NODEV2 / $NODEV3; $REFL"
  echo "  run1 posts 1-4: $(for js in "${POSTS[@]:0:4}"; do echo -n "${js:0:60}... "; done)"
  case $F in *H*) echo "  identity variants first (cmd/01-id.var): k a1,loadid32 {\"xpf_klist\":31} / x a1,loadid32 {\"ds41_wmk\":19}; post 2 ds41_wmk -> 120019" ;; esac
  for a in $ARMS; do echo "  arm ${a%%=*} ${a#*=} for $ARMMIN min"; done
  for n in gpu03 gpu02; do
    id=$(ssh -n -o BatchMode=yes $n "docker image inspect -f '{{.Id}}' $TAG 2>/dev/null | cut -c8-19")
    echo "  $n: image ${id:-NOT YET SHIPPED (ship-all.sh $n)}; base kvix-b9edb704 $(ssh -n $n "docker image inspect -f '{{.Id}}' radiance-local:ds41-dev-kvix-b9edb704 2>/dev/null | cut -c8-19 || echo MISSING"); $(ssh -n $n "df -h / | tail -1 | awk '{print \$4}'") free; containers [$(ssh -n $n "docker ps --format '{{.Names}}'" | tr '\n' ' ')]; MemAvailable $(ssh -n $n "awk '/MemAvailable/ {print int(\$2/1048576)}' /proc/meminfo") GiB; kit $(ssh -n $n "md5sum < $KN/mx4-lq-run.sh | cut -c1-8; md5sum < $KN/env-s19-prb0.sh | cut -c1-8; test -e $KN/$ENVF && echo '(env installed)' || echo '(env not installed: INSTALL=1)'" | tr '\n' ' '); run dir $(ssh -n $n "test -e ~/$R && echo EXISTS || echo free")"
    arm=x8f; nv=$NODEV3; [ $n = gpu02 ] && { arm=x8l; nv=$NODEV2; }
    if [ "${NODEDRY:-0}" = 1 ]; then   # mx4-lq-run.sh's DRYRUN with the env inline (nothing written on the node); before the ship the base image stands in
      si=""; [ -z "$id" ] && { si="IMG=radiance-local:ds41-dev-kvix-b9edb704"; id=$(ssh -n $n "docker image inspect -f '{{.Id}}' radiance-local:ds41-dev-kvix-b9edb704 | cut -c8-19"); echo "    $n: the base image $id stands in (not shipped yet)"; }
      ssh $n "cd $KN && (set -a; eval \"\$(cat)\"; set +a; $si IMGID=$id $nv DRYRUN=1 ./mx4-lq-run.sh $RUN $arm 2>&1 | head -6)" < $K/env/$n/$ENVF 2>/dev/null | sed "s/^/    $n DRYRUN: /" || true
    fi
  done
  exit 0
fi
# ---- the start
if [ "${INSTALL:-0}" = 1 ]; then for n in gpu02 gpu03; do scp -q $K/env/$n/$ENVF $n:$KN/$ENVF || { say "install $n failed"; exit 1; }; done; say "installed $ENVF on both nodes"; fi
for n in gpu02 gpu03; do ssh -n $n "cmp -s $KN/$ENVF -" < $K/env/$n/$ENVF || { say "$n: $KN/$ENVF missing or not the kit's (INSTALL=1)"; exit 1; }; done
ID2=$(ssh -n gpu02 "docker image inspect -f '{{.Id}}' $TAG | cut -c8-19"); ID3=$(ssh -n gpu03 "docker image inspect -f '{{.Id}}' $TAG | cut -c8-19")
[ -n "$ID2" ] && [ -n "$ID3" ] || { say "image $TAG missing (gpu02 '$ID2' gpu03 '$ID3'): ship-all.sh first"; exit 1; }
say "start $RUN ($F, $ENVF) image $TAG gpu02 $ID2 / gpu03 $ID3; arms $ARMS; $ARMMIN min each; power gpu02 [$CAP2] gpu03 [$CAP3]"
say "REFERENCE: $REFL"
ssh -n gpu03 "cd $KN && set -a && . ./$ENVF && set +a && IMGID=$ID3 $NODEV3 nohup ./mx4-lq-run.sh $RUN x8f > /tmp/agxall-$RUN-fol.out 2>&1 &"
sleep 20
ssh -n gpu02 "cd $KN && set -a && . ./$ENVF && set +a && IMGID=$ID2 $NODEV2 nohup ./mx4-lq-run.sh $RUN x8l > /tmp/agxall-$RUN-lead.out 2>&1 &"
# host-RAM stop rule (prbagx.sh's): MemAvailable >= MINAV GiB (default 40) on both nodes for the whole start, else cmd/END
( MINAV=${MINAV:-40}; while ! ssh -n gpu02 "test -e ~/$R/DONE" 2>/dev/null; do sleep 30
    for h in gpu02 gpu03; do a=$(ssh -n $h "awk '/MemAvailable/ {print int(\$2/1048576)}' /proc/meminfo"); [ -n "$a" ] || continue
      if [ "$a" -lt "$MINAV" ]; then say "STOP RULE: $h MemAvailable $a GiB < $MINAV GiB -> cmd/END"; ssh -n gpu02 "mkdir -p ~/$R/cmd; touch ~/$R/cmd/END"; exit 0; fi
    done; done ) &
until ssh -n gpu02 "grep -q 'HOLD: polling' ~/$R/run.log 2>/dev/null"; do sleep 15
  ssh -n gpu02 "test -e ~/$R/DONE" && { say "$RUN ended before HOLD: $(ssh -n gpu02 "tail -3 ~/$R/run.log")"; exit 1; }; done
say "HOLD reached: $(ssh -n gpu02 "grep -E 'HEALTHY|a1-vs-ref|engine error lines|preflight' ~/$R/run.log | cut -c1-160 | tr '\n' ' '")"
case $F in *H*)   # identity first, at the start's switches: the harness runs each variant's a1 + loadid32 vs this start's a1, then undoes it
  ssh -n gpu02 "printf '%s\n' 'k a1,loadid32 {\"xpf_klist\": 31}' 'x a1,loadid32 {\"ds41_wmk\": 19}' > ~/$R/cmd/01-id.var.tmp && mv ~/$R/cmd/01-id.var.tmp ~/$R/cmd/01-id.var"
  t0=$(date +%s); until ssh -n gpu02 "test -e ~/$R/cmd/01-id.done"; do sleep 15; ssh -n gpu02 "test -e ~/$R/DONE" && { say "$RUN ended in the identity variants"; exit 1; }
    [ $(( $(date +%s) - t0 )) -ge 2400 ] && { say "identity variants not done in 40 min -> cmd/END"; ssh -n gpu02 "touch ~/$R/cmd/END"; exit 1; }; done
  say "identity variants: $(ssh -n gpu02 "grep -E 'variant (k|x)|a1-(k|x)-vs-ref|loadid32-(k|x)-vs-ref' ~/$R/identity.txt | cut -c1-140 | tr '\n' ' '")" ;; esac
ssh -N -o ExitOnForwardFailure=yes -L $LP:127.0.0.1:8090 gpu02 & TP=$!; sleep 3
kill -0 $TP 2>/dev/null || { say "tunnel $LP failed"; ssh -n gpu02 "touch ~/$R/cmd/END"; exit 1; }
setsw() { local i; curl -s -m 30 -o $G-set.json -X POST $U/admin/fn4 -H 'Content-Type: application/json' -d "$1"
  for i in $(seq 20); do curl -s -m 10 $U/admin/fn4 > $G-get.json
    python3 -c 'import json,sys; w = json.loads(sys.argv[1]); g = json.load(open(sys.argv[2])).get("switches", {}); sys.exit(0 if all(g.get(k) == v for k, v in w.items()) else 1)' "$1" $G-get.json && return 0
    curl -s -m 60 -o /dev/null $U/v1/completions -H 'Content-Type: application/json' -d '{"model": "deepseek-v4.1-flash", "prompt": "Hi", "max_tokens": 2, "temperature": 0}'; sleep 1
  done; say "setsw $1: NOT in force ($(head -c 300 $G-set.json))"; return 1; }
mark() { ssh -n gpu02 "python3 -c 'import json,sys,time; print(json.dumps({\"section\": \"agx\", \"name\": sys.argv[1], \"ev\": sys.argv[2], \"t\": time.time()}))' $1 $2 >> ~/$R/marks.jsonl"; }
for js in "${POSTS[@]:0:4}"; do setsw "$js" || { kill $TP; ssh -n gpu02 "touch ~/$R/cmd/END"; exit 1; }; done
say "run1 posts 1-4 in force"
for a in $ARMS; do lb=${a%%=*}; js=${a#*=}
  ssh -n gpu02 "test -e ~/$R/DONE" && { say "pair ended before arm $lb"; break; }
  setsw "$js" || break
  say "arm $lb in force: $js"
  curl -s -m 60 -o /dev/null -X POST -d '' $U/reset_prefix_cache
  mark agx-$lb start; say "arm $lb: harness c32 $ARMMIN min"
  ( cd $HOME/gpu/agentx && EXTRA_INPUTS='{"chat_template_kwargs":{"thinking":true,"reasoning_effort":"high"}}' WARMUP_PER_LANE=1 AIPERF_HTTP_KEEPALIVE_TIMEOUT=300 \
    DATASET=full ./run-agentx.sh $U deepseek-v4.1-flash ds41 32 $ARMMIN $HOME/gpu/agentx/runs/$RUN-$lb > $G-$lb.harness.out 2>&1 ); rc=$?
  mark agx-$lb end
  say "arm $lb harness exit $rc: $(grep -E 'Output Token Throughput \(tokens/sec\)|Request Count' $HOME/gpu/agentx/runs/$RUN-$lb/c32/artifacts/profile_export_console.txt 2>/dev/null | tr -s ' ' | cut -c1-80 | tr '\n' ' ')"
done
kill $TP 2>/dev/null; ssh -n gpu02 "mkdir -p ~/$R/cmd; touch ~/$R/cmd/END"; until ssh -n gpu02 "[ -e ~/$R/DONE ]"; do sleep 5; done
say "$RUN ended; read: bash $K/read-all.sh $RUN"
