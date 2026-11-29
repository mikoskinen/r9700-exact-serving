#!/bin/bash
# p3k-read.sh NAME [receipt|errors|cells|stages|pf|all] (P3K 29.11.2026 = tp8/p3/kit/p3-read.sh with its paths; workstation, read-only on the nodes) -- the first start's
# numbers by stage. Logs: while the chain runs, the nodes' RUN/engine-sK.log.gz (captured from the start); after p3-down.sh the
# copies in kit/runs/NAME/. What each must show (PRICING.md 6b, twelve-card-pricing-b-1126.md 0 / 5, the owner's targets 16:5x):
#   receipt  every stage 'pipeline chain: stage K of 3 is ready', its crossings' bytes (into 7 / 14 / 21 / 28 / 35: 53,866 / 51,296 /
#            71,024 / 68,976 / 71,024 B a row), host pool 0 B, the VRAM budget's experts = every unit resident (leader 21.85 GiB incl.
#            the drafter's 1.68, a gpu03 stage 23.53; host declares: room left +2.99 / +1.54 / +1.41 GiB a card)
#   cells    a1 / a1b / loadid32 IDENTICAL vs 35b05c4b; cold text md5s 16k 29099ff3, 64k 07145608 (x2), 130k af79d11e (x2) (rule A:
#            every layer is today's TP4 kernels); prefill tok/s = prompt tokens / TTFT vs 64k 20.5-22.2k (6b) and the owner's 130k
#            22,000; c16 / c32 tok/s vs START 39's 346.1 / 376.5 and the owner's c32 target 1,200 (pricing b: A 1,142 clean / 921 mb,
#            A15 1,270 / 1,040)
#   stages   each stage's node-idle lines (rank 0's card working share: 0.92-0.97 is pricing b's assumption for c32 1,200), the stage
#            loop's stop line (passes, waits for a range's input, passes that went before an older frame), the leader's lane / drafter
#            lines (drafter ms a step), the tapes line (a stage issues two passes a lane step: watch 'recorded' against 'played')
#   pf       RADIANCE_DS41_PF_LAYERS / _PF_OPS body lines by stage (loop kit ladderread.py, the leader with each stage): ms a 1k rows of
#            a mid-prompt chunk -- leader 38.9-40.6 (7 full-row layers + pre-token ops + Engram L1), stage 1 39.5-41.1 (7 + X copy-in),
#            stage 2 36.1-37.6 (6 + Engram L14 + L20's split part + X); a 4,096-row chunk 160-168 ms on the bound stage
set -u
NAME=${1:?NAME}; WHAT=${2:-all}   # receipt | errors | cells | stages | f2 | pf | all
K=$(cd "$(dirname "$0")" && pwd); L=$K/runs/$NAME
R2=gpu/ds41/exl3-test/runs/xdsm/tp8loop/$NAME; R3=gpu/ds41/tp8/p3kruns/$NAME
log() {   # log STAGE: the stage's engine log on stdout (the workstation copy, else the node's)
  if [ -f $L/engine-s$1.log.gz ]; then zcat $L/engine-s$1.log.gz 2>/dev/null
  elif [ $1 = 0 ]; then ssh -n gpu02 "zcat $R2/engine-s0.log.gz 2>/dev/null"
  else ssh -n gpu03 "zcat $R3/engine-s$1.log.gz 2>/dev/null"; fi
}
src() { if [ -f $L/engine-s$1.log.gz ]; then echo $L/engine-s$1.log.gz; elif [ $1 = 0 ]; then echo gpu02:$R2/engine-s0.log.gz; else echo gpu03:$R3/engine-s$1.log.gz; fi; }
on() { [ "$WHAT" = all ] || [ "$WHAT" = "$1" ]; }
if on receipt; then
  for s in 0 1 2; do
    echo "== stage $s receipt"
    log $s | grep -E "pipeline chain: (stage [0-9] of 3 is ready|rendezvous 1 with|KV capacity|KVRAM slot cache|KVIX slot cache)|kvram: |whole expert plane|routed expert units a rank|pipeline chain \(P3\)|two-node pipeline \(tp8 S6\)|^ +experts +[0-9.]+ GiB|host_pool +[0-9.]+|elastic +[0-9.]+ GiB|activation arena|static weights|kv cache +[0-9.]+|fits in no tier|refus" \
      | cut -c1-700 | head -24
  done
fi
if on errors; then
  for s in 0 1 2; do echo "== stage $s errors"; log $s | grep -E "^E |VIRHE|node link: down|gave up" | head -12 | cut -c1-500; done
fi
if on cells; then
  echo "== cells (gpu02 $R2)"
  ssh -n gpu02 "cd $R2 2>/dev/null && { grep QCELL run.log | grep -E ' mb |cold [0-9]|gs |loadid|identity' | cut -c1-400; echo '-- identity'; cat identity.txt 2>/dev/null;
    echo '-- cold text md5 (want 16000 29099ff3, 64000 07145608, 130000 af79d11e)'; for f in cold/cold-*.txt; do [ -f \$f ] && echo \"\$(md5sum \$f | cut -c1-8) \$f\"; done; }"
  ssh -n gpu02 "cat $R2/cold.jsonl 2>/dev/null" | python3 -c '
import json, sys
for l in sys.stdin:
    d = json.loads(l)
    if d.get("ttft"): print("cold %s %s: %d tokens, TTFT %.2f s = %.0f tok/s%s" % (d.get("depth"), d.get("arm"), d["prompt_tokens"], d["ttft"], d["prompt_tokens"] / d["ttft"],
        "  (owner target 22,000 at 130k)" if d.get("depth") == 130000 else "  (PRICING 6b: 20.5-22.2k)" if d.get("depth") == 64000 else ""))'
fi
if on stages; then
  for s in 0 1 2; do
    echo "== stage $s"
    log $s | grep -E "node idle|node parts by kind|node tapes|node experts|stage [0-9]: (the leader stopped|[0-9]+ steps run|stopped)|lane steps|decode chain|POST_PHASES|post phases|drafter" \
      | tail -14 | cut -c1-600
  done
fi
# review round 2 (R2.3): F2's proof lines on a card run -- each gpu03 stage 'N PSK plan(s) handed to the plugin again' with N > 0, the
# lever PSK count line with 0 dropped / 0 taken on all three nodes, and none of the three error forms (a slot taken, a plan that does
# not match the pass, a link down on abort word 4)
if on f2; then
  for s in 0 1 2; do
    echo "== stage $s F2"
    log $s | grep -E "PSK plan\(s\) handed to the plugin again|lever PSK on this node|the leader's lever PSK" | tail -3 | cut -c1-400
    echo "   error lines: $(log $s | grep -cE "plan slot was taken|plan \(.*\) does not match the pass|abort word 4") (want 0)"
  done
fi
if on pf; then
  for s in 1 2; do
    echo "== PF layers: the leader with stage $s (ladderread.py)"
    python3 $HOME/gpu/ds41/tp8/loop/kit/ladderread.py $(src 0) $(src $s) 2>&1 | tail -40
  done
fi
