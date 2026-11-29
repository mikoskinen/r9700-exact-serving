#!/bin/bash
# hold-n10.sh NAME MODE (TEST n10r10, kit for the next DeepSeek pair window; runs ON gpu02 next to the kit, started by kit/dsnext.sh):
# waits for the leader's 'HOLD: polling' line of run NAME, runs MODE's cells on the running pair, then writes cmd/END (the start stops).
#   lcx   kit/lcx.sh RUN_DIR (defaults: lc32s:32:1100 + lc32l:32:65536 at idx_split 18449, GEN 24000)          = LC4's HOLD / LC2 (DECODE 21:21 / 21:33)
#   lc3   kit/lcx.sh with WINS t4 / b0 / t5 / t4b over pp_tband, CELLS lc32l, UNDO pp_tband 5 (the start value)   = LC3 (DECODE 21:21)
#   u55   kit/lcburst.sh RUN_DIR (PREFILL P79; arms an image refuses are skipped as REFUSED), then RBH's A/B
#         SW=pp_bg_restore BASE='"pp_long_bg": 2' kit/rbgcell.sh RUN_DIR "h1:1 h2:2 h2b:2 h1b:1"               = PREFILL READY 21:26 (1) + 20:02 ask (5)
# A file RUN_DIR/cmd/SKIP-<PART> (LCX, LC3, BURST, RBH) skips that part. Log: RUN_DIR/hold-n10.log.
O=$HOME/gpu/ds41/exl3-test/runs/xdsm/tp8loop/${1:?NAME}; M=${2:?MODE}; K=$HOME/gpu/ds41/tp8-s4/kit; G=$O/hold-n10.log
until grep -q 'HOLD: polling' $O/run.log 2>/dev/null; do sleep 10
  [ -e $O/EXIT ] && { echo "$(date '+%F %T') EXIT before HOLD" >> $G; exit 1; }
  [ -e $O/S4-DONE ] && { echo "$(date '+%F %T') ended before HOLD" >> $G; exit 1; }; done
echo "$(date '+%F %T') HOLD seen ($M); switches: $(curl -s -m 10 http://127.0.0.1:8090/admin/fn4 | head -c 1500)" >> $G
part() { local p=$1; shift; [ -e $O/cmd/SKIP-$p ] && { echo "$(date '+%F %T') $p skipped" >> $G; return 0; }
  echo "$(date '+%F %T') $p start" >> $G; "$@" >> $G 2>&1; echo "$(date '+%F %T') $p end (rc $?)" >> $G; sleep 20; }
case $M in
  lcx) part LCX bash $K/lcx.sh $O ;;
  lc3) WINS='t4={"pp_tband":4} b0={"pp_tband":0} t5={"pp_tband":5} t4b={"pp_tband":4}' CELLS="lc32l:32:65536" UNDO='{"pp_tband": 5}' part LC3 bash $K/lcx.sh $O ;;
  u55) part BURST bash $K/lcburst.sh $O
       SW=pp_bg_restore BASE='"pp_long_bg": 2' part RBH bash $K/rbgcell.sh $O "h1:1 h2:2 h2b:2 h1b:1" ;;
  *) echo "$(date '+%F %T') unknown MODE $M" >> $G ;;
esac
echo "$(date '+%F %T') HOLD-DONE" >> $G; touch $O/cmd/END
