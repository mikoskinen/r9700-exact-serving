#!/bin/bash
# clksamp.sh NODE SECONDS OUT (MXFP4 TP8 agent 27.11. 09:5x, drift protocol, PREFILL 09:48): every 0.5 s the current DPM level of
# mclk / fclk / socclk / sclk on the node's pair cards (gpu03: the four original ones only) -> OUT (one line a sample a card). No root.
N=${1:?NODE}; T=${2:?SECONDS}; O=${3:?OUT}
ssh -n $N "end=\$((\$(date +%s)+$T)); while [ \$(date +%s) -lt \$end ]; do t=\$(date +%s.%N | cut -c1-14); for d in /sys/class/drm/card*/device; do b=\$(basename \$(readlink -f \$d)); case \$b in *c4:00*|*83:00*|*48:00*|*03:00*|*9d:00*) echo \"\$t \$b m:\$(grep '\\*' \$d/pp_dpm_mclk | cut -d: -f2 | tr -d ' *') f:\$(grep '\\*' \$d/pp_dpm_fclk | cut -d: -f2 | tr -d ' *') soc:\$(grep '\\*' \$d/pp_dpm_socclk | cut -d: -f2 | tr -d ' *') s:\$(grep '\\*' \$d/pp_dpm_sclk | cut -d: -f2 | tr -d ' *')\";; esac; done; sleep 0.5; done" > $O 2>&1
