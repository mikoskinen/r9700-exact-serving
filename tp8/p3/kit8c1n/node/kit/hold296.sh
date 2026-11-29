#!/bin/bash
# on gpu02: in the HOLD of NAME: (1) SNH A/B rbgcell (READY 18:20 ask 1), (2) WST + WSH rbgcell (READY 19:22 ask 4), (3) lc32.sh (COORD 18:43 / DECODE 19:15); then cmd/END
O=$HOME/gpu/ds41/exl3-test/runs/xdsm/tp8loop/${1:?NAME}; K=$HOME/gpu/ds41/tp8-s4/kit; G=$O/hold296.log
until grep -q 'HOLD: polling' $O/run.log 2>/dev/null; do sleep 10; [ -e $O/S4-DONE ] && { echo "$(date '+%F %T') ended before HOLD" >> $G; exit 1; }; [ -e $O/EXIT ] && { echo "$(date '+%F %T') EXIT before HOLD" >> $G; exit 1; }; done
echo "$(date '+%F %T') HOLD seen; switches: $(curl -s -m 10 http://127.0.0.1:8090/admin/fn4 | head -c 1500)" >> $G
[ -e $O/cmd/SKIP-SNH ] || { echo "$(date '+%F %T') SNH start" >> $G; SW=pp_snap_head BASE='"pp_long_bg": 2, "pp_bg_restore": 1' bash $K/rbgcell.sh $O "s0:0 s1:1 s1b:1 s0b:0" >> $G 2>&1; echo "$(date '+%F %T') SNH end" >> $G; sleep 20; }
[ -e $O/cmd/SKIP-WSH ] || { echo "$(date '+%F %T') WSH start" >> $G; SW=pp_wait_steal BASE='"pp_long_bg": 2, "pp_bg_restore": 1' bash $K/rbgcell.sh $O "w0:0 wh:258 whb:258 w0b:0" >> $G 2>&1; echo "$(date '+%F %T') WSH end" >> $G; sleep 20; }
[ -e $O/cmd/SKIP-LC32 ] || { echo "$(date '+%F %T') LC32 start" >> $G; bash $K/lc32.sh $O >> $G 2>&1; echo "$(date '+%F %T') LC32 end" >> $G; }
echo "$(date '+%F %T') HOLD-DONE" >> $G; touch $O/cmd/END
