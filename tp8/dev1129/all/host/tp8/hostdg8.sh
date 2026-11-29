#!/bin/bash
# (dev1129 ALL 29.11.: small/host/hostdg8.sh with its outputs in all/host/tp8/out; BIN / ARCH / LIB from the caller)
# hostdg8.sh TAG [K=V | -K ...] (track small 29.11.2026, workstation only, no card) -- a host declare (--debug-graph, RADIANCE_HOST_DEVICES=8,
# RADIANCE_DEBUG_VRAM=1) of ONE engine --tp 8 at the owner's gs-t8Z2 form (gpu03, read 29.11.: ref8/ = its run-used env + PPENV + engine
# args), with --draft-coupling on (t8Z2 had off) and the K=V / -K env edits; image radiance-local:ds41-pt-pwd-rsa-63cf3c3d (p3k's host
# image) with bin/radiance = the base's (kvix ctx 9af60f7f), deepseek41.so = ARCH, libr4d.so = LIB mounted over it. Model = the
# workstation skeleton ~/models/ds41-mx4-sparse, sidecar = vram-audit's header-only p30t-i8-w8s-mx4.rad.
# Output host/out/dg-TAG.{out,err}.gz and one line into host/out/hostdg.log. FLAGS = more command-line flags (e.g. --draft-coupling off).
set -u
TAG=$1; shift
H=/home/mikoskinen/gpu/ds41/tp8/dev1129/small; O=/home/mikoskinen/gpu/ds41/tp8/dev1129/all/host/tp8/out; mkdir -p $O
BIN=${BIN:-/home/mikoskinen/gpu/ds41/tp8/kvix/ctx/opt/radiance/bin/radiance}
ARCH=${ARCH:-$H/out/arch/control-69d5916c.so}
LIB=${LIB:-$H/out/lib/libr4d-control.so}
SIDE=${SIDE:-/home/mikoskinen/gpu/ds41/tp8/vram-audit/side/p30t-i8-w8s-mx4.rad}
DRO=/home/mikoskinen/gpu/ds41/tp8/drafter/kit/r252/dro/dro-dch-1116.txt
IMG=${IMG:-radiance-local:ds41-pt-pwd-rsa-63cf3c3d}
TPN=${TPN:-8}
python3 -I $H/host/mkenv8.py $O/env-$TAG.env RADIANCE_IMAGE_ID=small-hostdg RADIANCE_WEIGHT_SIDECAR=/side/$(basename $SIDE) -ROCR_VISIBLE_DEVICES "$@" > /dev/null
# the owner's command line, --tp TPN, coupling on (his trailing '--draft-coupling off' dropped), n-gram in ram, no prefix cache (a declare)
ARGS=$(sed -e 's/ --draft-coupling off//' -e "s/--tp 8/--tp $TPN/" -e 's/--ngram-placement disk/--ngram-placement ram/' -e 's/--prefix-cache-mib 8192/--prefix-cache-mib 0/' $H/ref8/engine-args.txt)
CN=all-dg8-$TAG; t0=$(date +%s); docker rm -f $CN > /dev/null 2>&1
nice -n 19 docker run --rm --init --name $CN --network none --memory ${MEM:-16g} --memory-swap ${MEM:-16g} --cpus 4 \
  --env-file $O/env-$TAG.env -e RADIANCE_HOST_DEVICES=$TPN -e RADIANCE_DEBUG_VRAM=1 \
  -v /home/mikoskinen/models/ds41-mx4-sparse:/models:ro -v $(dirname $SIDE):/side:ro -v $H/ref8/run-used/deepseek:/cfg:ro \
  -v $BIN:/opt/radiance/bin/radiance:ro -v $ARCH:/opt/radiance/share/radiance-a8/architectures/deepseek41.so:ro \
  -v $LIB:/opt/radiance/share/radiance-a8/kernels/libr4d.so:ro -v $DRO:/opt/radiance/share/radiance/dro/dro-dch-1116.txt:ro \
  --entrypoint /opt/radiance/bin/radiance $IMG $ARGS --host 127.0.0.1 --port 18099 ${FLAGS:-} --debug-graph 2> $O/dg-$TAG.err > $O/dg-$TAG.out
rc=$?; docker rm -f $CN > /dev/null 2>&1
grep -vE '^radiance: dbg (resolve_bands|bands=)|^  weight [01] dtype=' $O/dg-$TAG.err | gzip -1 > $O/dg-$TAG.err.gz; rm -f $O/dg-$TAG.err
gzip -f -1 $O/dg-$TAG.out
echo "smalldg $TAG tp $TPN (ARCH $(basename $ARCH) LIB $(basename $LIB); edits: $*; flags ${FLAGS:-}): exit $rc, $(( $(date +%s) - t0 )) s, $(zcat $O/dg-$TAG.out.gz | wc -l) graph lines, sorted md5 $(zcat $O/dg-$TAG.out.gz | sort | md5sum | cut -c1-8), $(zcat $O/dg-$TAG.err.gz | grep -c '^E ') E lines" | tee -a $O/hostdg.log
