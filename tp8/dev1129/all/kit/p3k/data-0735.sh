#!/bin/bash
# data-0735.sh (P3K 29.11.2026; FORM S19 only -- FORM R needs no data step) -- lever RSA's data step for the chain's gpu03 stages, ON gpu03 by
# the existing tool (tp8/rsa-port-1126/kit/mk-p108-sidecar-mx4.sh): ROLE=fol LEAN=1 CUT=7,35 -> ~/models/ds41-mx4/p108-rsa-w8s-mx4-0735.rad
# = gpu03's p30t-i8-w8s-mx4.rad entries of layers 7-34 + the RSA slices of layers 7-19 (one file for both gpu03 stages; ~4.7-5 GB, bytes
# only, no card, 4 cores, 1-3 min; gpu03 had 351 GB free 29.11.). The leader needs none (gpu02's s19 file p108-rsa-w8s-mx4-1028.rad holds
# layers 0-9 + 28-42 + dspark, slices 0-9). DRYRUN=1 prints the command.
T=$HOME/gpu/ds41/tp8/rsa-port-1126/kit/mk-p108-sidecar-mx4.sh
CMD="ssh gpu03 'ROLE=fol LEAN=1 CUT=7,35 OUT=p108-rsa-w8s-mx4-0735.rad bash -s' < $T"
if [ "${DRYRUN:-0}" = 1 ]; then echo "DRYRUN would run: $CMD"; ssh -n gpu03 'ls -la ~/models/ds41-mx4/p30t-i8-w8s-mx4.rad; df -h --output=avail ~/models | tail -1; docker image inspect -f "{{.Id}}" radiance-local:ds41-pt-pwd-rsa-63cf3c3d 2>&1 | cut -c1-19'; exit 0; fi
eval "$CMD"
