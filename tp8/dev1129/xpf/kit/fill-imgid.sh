#!/bin/bash
# fill-imgid.sh NODE (dev1129 XPF 29.11.; round 2: the combined image): after ship-xpf.sh NODE, read the image's id on NODE (docker image inspect, read-only) and
# write it into this kit's env-x*-agx*-NODE.sh files (IMGID=FILL_AFTER_SHIP -> the 12-hex id). DRYRUN=1: say what it would write.
set -euo pipefail
H=${1:?NODE}; K=$(dirname "$(readlink -f "$0")"); TAG=radiance-local:ds41-xpf-c0076490-a3889d6d
if [ "${DRYRUN:-0}" != 0 ]; then echo "DRYRUN: would read 'docker image inspect -f {{.Id}} $TAG' on $H and set IMGID in $(ls $K/env-x*-agx*-$H.sh | xargs -n1 basename | tr '\n' ' ')"; exit 0; fi
ID=$(ssh -n $H "docker image inspect -f '{{.Id}}' $TAG" | sed 's/^sha256://' | cut -c1-12)
[[ "$ID" =~ ^[0-9a-f]{12}$ ]] || { echo "no image id for $TAG on $H: '$ID'"; exit 1; }
for f in $K/env-x*-agx*-$H.sh; do sed -i "s/^export IMGID=FILL_AFTER_SHIP$/export IMGID=$ID/" $f; grep -q "^export IMGID=$ID$" $f && echo "$(basename $f): IMGID=$ID"; done
