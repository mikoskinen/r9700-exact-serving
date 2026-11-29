#!/bin/bash
# do-8c1n.sh (P3 builder 28.11.2026; the coordinator's 08:0x brief, the owner's released 8C1N test): the whole session --
# GPU02.lock + GPU03.lock (the pair agent's protocol: a file = held, none = free), 'P3 8C1N START' in COORD, the one-node starts A then B
# (run-8c1n.sh: 210 W / -50 mV on all 8 read first, bw4 a group, FORM noprb), the two-node noprb reference (m9c-xpz-pair-noprb.sh), the n-gram
# files cleaned on both nodes, both locks released, 'P3 8C1N DONE -- <table>'. A refusal or a failed start: 'P3 8C1N FAIL -- <line>', locks
# released, stop. A 'PHS READY' line while it runs: the current start finishes, then the locks go back (PHS has priority).
set -u
P=/home/mikoskinen/gpu/ds41/tp8/p3/kit8c1n; L=/home/mikoskinen/gpu/ds41/scaling-1113/wmk; C=/home/mikoskinen/gpu/ds41/tp8/loop/COORD.md
OUT=$P/runs; mkdir -p $OUT; LOG=$OUT/do-8c1n.log
IMG=radiance-local:ds41-dev-advns-739e8af8
ARSV=' R4D_AR_SHARE=21299200 R4D_AR_TRACE=1 HSA_SCRATCH_SINGLE_LIMIT=0 HSA_NO_SCRATCH_RECLAIM=1 RADIANCE_ADV_NOSPILL=1'
N0=$(wc -l < $C)
say() { echo "$(date '+%F %T') $*" | tee -a $LOG; }
coord() { echo "$(date +%H:%M) $*" >> $C; say "COORD: $(echo "$*" | cut -c1-200)"; }
release() { rm -f $L/GPU02.lock $L/GPU03.lock; say "locks released"; }
phs() { tail -n +$((N0 + 1)) $C | grep -q "PHS READY"; }
ngclean() { for h in gpu02 gpu03; do ssh -n $h '[ -z "$(docker ps -q)" ] && { n=$(ls /dev/shm/ds41ng 2>/dev/null | wc -l); rm -f /dev/shm/ds41ng/*; echo "$(hostname -s): $n n-gram file(s) removed"; } || echo "$(hostname -s): a container runs: n-gram files left"'; done; }
fail() { coord "P3 8C1N FAIL -- $*"; ngclean | tee -a $LOG; release; exit 1; }
for n in 02 03; do [ -e $L/GPU$n.lock ] && ! grep -q '^P3 builder (owner-released 8C1N test)' $L/GPU$n.lock && { say "GPU$n.lock is held: $(cat $L/GPU$n.lock) -- not starting"; exit 1; }; done
echo "P3 builder (owner-released 8C1N test) $(date +%H:%M) 28.11.: mx8c1n (gpu03 all 8 cards: two one-node placements)" > $L/GPU03.lock
echo "P3 builder (owner-released 8C1N test) $(date +%H:%M) 28.11.: mx8c1n (gpu02 idle, then the two-node noprb reference mx8c1n-p)" > $L/GPU02.lock
coord "P3 8C1N START -- DeepSeek: GPU02.lock + GPU03.lock taken; one-node A (follower on gpu03's direct cards, leader on the switch cards) then B (swapped), FORM noprb (RADIANCE_PP_PRB=0, host RAM), the kept form m10 + D196 + XPZ (mx199-xpz's command) on $IMG; then the two-node noprb reference mx8c1n-p; ~60-75 min; log ~/gpu/ds41/tp8/p3/kit8c1n/runs/do-8c1n.log"
check_run() {   # check_run RUN HOST: the cells ran (6 mb rows, 9 cold rows), else the start's first error line
  local r=$1 h=$2 R=gpu/ds41/exl3-test/runs/xdsm/tp8loop/$1 m c
  m=$(ssh -n $h "grep -c . $R/mb.jsonl 2>/dev/null"); c=$(ssh -n $h "grep -c . $R/cold.jsonl 2>/dev/null")
  [ "${m:-0}" -ge 6 ] && [ "${c:-0}" -ge 9 ] && return 0
  echo "$r: ${m:-0} mb rows, ${c:-0} cold rows; $(ssh -n $h "grep -m2 -E 'VIRHE|STOP|preflight' $R/run.log 2>/dev/null; zcat $R/engine-deepseek*-p1.log.gz 2>/dev/null | grep -m3 -E 'Z E(\\[[0-9]+\\])? '" | tr '\n' ' ' | cut -c1-600)"
  return 1
}
for pl in ${PLS:-A B}; do   # resume after a pause: PLS=B (the placements still to run); NOPAUSE=1 = no PHS check
  bash $P/run-8c1n.sh mx8c1n $pl >> $LOG 2>&1 || fail "run-8c1n.sh mx8c1n $pl refused: $(grep -E 'STOP|VIRHE' $OUT/mx8c1n.log | tail -1 | cut -c1-500)"
  r=mx8c1n-$(echo $pl | tr AB ab)
  why=$(check_run $r gpu03) || fail "$why"
  say "$r: cells done"
  if [ "${NOPAUSE:-0}" != 1 ] && phs; then ngclean | tee -a $LOG; release; coord "P3 8C1N PAUSED -- a PHS READY line came: $r done, the locks are back for PHS; the rest (placement B / the two-node reference) after it"; exit 0; fi
done
# ---- the two-node noprb reference (the pair's own nodes and cards)
# coordinator 08:5x (owner): the MXF agent's one-node TP4 test runs on gpu02 meanwhile; the reference waits for its 'MXF TP4 DONE' line
say "mx8c1n-p: waiting for both nodes free"                                  
: # coordinator 09:1x: gpu02 TP4 cancelled -- no wait             
until [ -z "$(ssh -n gpu03 'docker ps -q')" ] && [ -z "$(ssh -n gpu02 'docker ps -q')" ]; do sleep 10; done
say "mx8c1n-p: the two-node noprb reference starts (the n-gram tables on both nodes reused, as every pair start)"
(cd $P && SIMG=$IMG ARS="$ARSV" HRL=224 PRBX=6264699 bash $P/m9c-xpz-pair-noprb.sh mx8c1n-p) > $OUT/mx8c1n-p.drv 2>&1
why=$(check_run mx8c1n-p gpu02) || fail "$why"
R=gpu/ds41/exl3-test/runs/xdsm/tp8loop/mx8c1n-p
mkdir -p $OUT/mx8c1n-p && rsync -a gpu02:$R/run.log gpu02:$R/identity.txt gpu02:$R/mb.jsonl gpu02:$R/cold.jsonl gpu02:$R/cold $OUT/mx8c1n-p/ 2>/dev/null
mkdir -p $OUT/mx199-xpz && rsync -a gpu02:gpu/ds41/exl3-test/runs/xdsm/tp8loop/mx199-xpz/{run.log,identity.txt,mb.jsonl,cold.jsonl,cold} $OUT/mx199-xpz/ 2>/dev/null
until [ -z "$(ssh -n gpu03 'docker ps -q')" ] && [ -z "$(ssh -n gpu02 'docker ps -q')" ]; do sleep 10; done
ngclean | tee -a $LOG
release
python3 $P/res8c1n.py "1 node A (fol direct, lead switch)=$OUT/mx8c1n-a" "1 node B (fol switch, lead direct)=$OUT/mx8c1n-b" "2 nodes, same form (PRB 0)=$OUT/mx8c1n-p" "2 nodes, kept form (PRB 1, mx199-xpz)=$OUT/mx199-xpz" > $OUT/table.md
say "table: $OUT/table.md"
coord "P3 8C1N DONE -- DeepSeek: $(python3 - $OUT/table.md <<'PYE'
import sys
rows = [l.strip().strip('|').split('|') for l in open(sys.argv[1]) if l.startswith('|') and not l.startswith('|---')]
hdr = [h.strip() for h in rows[0][1:]]
out = []
for r in rows[1:]:
    k = r[0].strip()
    if k == 'cold text md5': continue
    out.append(k + ': ' + ' ; '.join('%s %s' % (hdr[i].split(' (')[0], v.strip()) for i, v in enumerate(r[1:])))
print(' | '.join(out))
PYE
) | table ~/gpu/ds41/tp8/p3/kit8c1n/runs/table.md; locks released, n-gram files cleaned on both nodes"
