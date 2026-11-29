#!/bin/bash
# mxchain2.sh (= mxchain.sh with mxwait2.sh)
# mxchain.sh RUN "ENV ASSIGNMENTS" CELL... (MXFP4 TP8 agent 26.11.): wait until no pair container runs (the previous start's DONE),
# launch kit/mx4-relidx.sh RUN with the given env (eval'd assignments, e.g. 'RIMG=... HPL=... MXENV="..."'), then mxwait.sh RUN CELLS,
# then END the start (cmd/END) unless KEEP=1. Prints the launch line, the receipt and the cells.
set -uo pipefail
RUN=${1:?RUN}; ENVS=${2:?ENV}; shift 2
S=/home/mikoskinen/gpu/ds41/tp8/mx4tp8/scripts
[ -n "${PREV:-}" ] && until ssh -n gpu02 "[ -e gpu/ds41/exl3-test/runs/xdsm/tp8loop/$PREV/DONE ]"; do sleep 10; done
until [ -z "$(ssh -n gpu02 'docker ps -q --filter name=^deepseek$')" ] && [ -z "$(ssh -n gpu03 'docker ps -q --filter name=^deepseek-fol$')" ]; do sleep 10; done
cd /home/mikoskinen/gpu/ds41/tp8/loop || exit 1
eval "env $ENVS bash kit/mx4-relidx.sh $RUN" > /home/mikoskinen/gpu/ds41/tp8/mx4tp8/start-$RUN.out 2>&1
tail -1 /home/mikoskinen/gpu/ds41/tp8/mx4tp8/start-$RUN.out | cut -c1-140
bash $S/mxwait2.sh $RUN "$@"; rc=$?
ssh -n gpu02 "docker logs deepseek 2>&1 | grep -E 'KV token cap|prefill staging +[0-9]|prefill staging +0 B' | head -3 | cut -c1-220"
ssh -n gpu03 "docker logs deepseek-fol 2>&1 | grep -E 'KV token cap|prefill staging +[0-9]|prefill staging +0 B' | head -3 | cut -c1-220"
[ "${KEEP:-0}" = 1 ] || ssh -n gpu02 "touch gpu/ds41/exl3-test/runs/xdsm/tp8loop/$RUN/cmd/END"
until ssh -n gpu02 "[ -e gpu/ds41/exl3-test/runs/xdsm/tp8loop/$RUN/DONE ]"; do sleep 5; done
echo "$RUN ended rc $rc $(date +%H:%M:%S)"
