#!/bin/bash
# ship-a8v2blr.sh HOST [RATE]: build radiance-local:ds41-mx4-a8v2blr on HOST from its context (FROM the node's ds41-mx4-a8v2), one layer.
set -uo pipefail
H=${1:?HOST}; RATE=${2:-10}; C=/home/mikoskinen/gpu/ds41/tp8/mx4tp8/build/a8v2blr
( cd $C && tar -cf - Dockerfile opt ) | zstd -3 -q | ssh $H "zstd -d -q | docker build -q -t radiance-local:ds41-mx4-a8v2blr -" | cut -c8-19
ssh -n $H "docker image inspect -f '{{len .RootFS.Layers}} layers' radiance-local:ds41-mx4-a8v2blr; docker run --rm --network none --entrypoint sh radiance-local:ds41-mx4-a8v2blr -c 'md5sum /opt/radiance/bin/radiance /opt/radiance/share/radiance-a8/kernels/libr4d.so /opt/radiance/share/radiance-a8/architectures/deepseek41.so | cut -c1-8'"
