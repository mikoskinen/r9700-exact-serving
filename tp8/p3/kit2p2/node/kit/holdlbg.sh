#!/bin/bash
# on gpu02: in the HOLD of NAME: kit/lbg128.sh (COORD 13:01 / 19:33 item (5)) with CONCS (default 32), then cmd/END
O=$HOME/gpu/ds41/exl3-test/runs/xdsm/tp8loop/${1:?NAME}; K=$HOME/gpu/ds41/tp8-s4/kit; G=$O/holdlbg.log; C=${2:-32}
until grep -q 'HOLD: polling' $O/run.log 2>/dev/null; do sleep 10; [ -e $O/EXIT ] && { echo "$(date '+%F %T') EXIT before HOLD" >> $G; exit 1; }; done
echo "$(date '+%F %T') HOLD seen; LBG128 concs $C" >> $G
bash $K/lbg128.sh $O "il8:0 lb2:2 lb2b:2 il8b:0" "$C" >> $G 2>&1
echo "$(date '+%F %T') HOLD-DONE" >> $G; touch $O/cmd/END
