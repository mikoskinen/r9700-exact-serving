#!/bin/bash
# prbgate.sh: wait until radiance-local:ds41-pt-prb-14e1aef3 is on both nodes, then print. (MXFP4 TP8 agent 2)
until [ -n "$(ssh -n gpu02 'docker images -q radiance-local:ds41-pt-prb-14e1aef3')" ] && [ -n "$(ssh -n gpu03 'docker images -q radiance-local:ds41-pt-prb-14e1aef3')" ]; do sleep 20; done
echo "PRB image on both nodes $(date +%H:%M:%S): gpu02 $(ssh -n gpu02 'docker images -q radiance-local:ds41-pt-prb-14e1aef3') gpu03 $(ssh -n gpu03 'docker images -q radiance-local:ds41-pt-prb-14e1aef3')"
