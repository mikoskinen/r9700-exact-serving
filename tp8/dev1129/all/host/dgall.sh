#!/bin/bash
# dgall.sh (dev1129 ALL 29.11.: = xpf/host/dgxpf.sh with its outputs in dev1129/all/host)
# dgxpf.sh (dev1129 XPF 29.11.) = tp8/kvix/kit/dgkvix.sh with its outputs in dev1129/xpf/host; dgkvix.sh (KVIX 28.11.) = tp8/dev/r145/kit/dg145.sh with its outputs in tp8/kvix/host
# dg145.sh (DECODE round 145, D179) = round 144 dg144.sh with its outputs in tp8/dev/r145/host; dg144.sh (DECODE round 144, D200) = round 143 dg143.sh with its outputs in tp8/dev/r145/host; dg143.sh (DECODE round 143, D196) = PREFILL r127 dg127.sh with its outputs in tp8/dev/r144/host
# dg119.sh (PREFILL round 119) = dg118.sh with its outputs in devpf/r127/host; dg116.sh (PREFILL round 116) = dg115.sh with its outputs in devpf/r116/host; dg114.sh (PREFILL round 114) = dg113.sh with its outputs in devpf/r116/host; was dg113.sh (PREFILL round 113) = prefill15/tools/hostdg15.sh with its outputs in devpf/r114/host
# hostdg15.sh (prefill15 26.11.: = rsa-port-1126/scripts/hostdg-rsa.sh with its outputs in prefill15/hostdg) -- was: hostdg-rsa.sh TAG lead|fol [VAR=VAL ...] (RSA PORT 26.11.): a TP4 host declare (--debug-graph, RADIANCE_HOST_DEVICES=4, no card) of ONE
# pair node at START 34's form (= the stack START 39's: cfg39/env34-NODE.env composed from START 39's run-used env + its PPENV /
# leader+ / follower+ + MXENV, and START 39's own command-line options read from its engine logs) on the workstation's MXFP4 skeleton,
# RADIANCE_DEBUG_VRAM=1. Files bound over the image's (unset = the image's own):
#   BIN=bin/radiance  SO=share/radiance-a8/architectures/deepseek41.so  LIB=share/radiance-a8/kernels/libr4d.so  LIBREF=share/radiance/kernels/libref.so
#   SIDE=<sidecar file> (default: side/sim/lean-NODE.rad = kit/mk-p108-sidecar-mx4.sh LEAN=1 over the VRAM audit header-only p30t-i8-w8s-mx4.rad)
# Output host/dg-TAG.{out,err}.gz and one summary line in host/hostdg.log.
set -u
TAG=$1; NODE=$2; shift 2
A=$HOME/gpu/ds41/tp8/rsa-port-1126; O=$HOME/gpu/ds41/tp8/dev1129/all/host; mkdir -p $O
IMG=${IMG:-radiance-local:ds41-vram-m1-41eedcb6}
SIDE=${SIDE:-$A/side/sim/lean-$NODE.rad}
grep -v '^RADIANCE_WEIGHT_SIDECAR=' $A/cfg39/env34-$NODE.env > $O/env-$TAG.env
EE=(--env-file $O/env-$TAG.env -e RADIANCE_HOST_DEVICES=4 -e RADIANCE_DEBUG_VRAM=1 -e RADIANCE_WEIGHT_SIDECAR=/side/$(basename $SIDE)); for e in "$@"; do EE+=(-e "$e"); done
R=/opt/radiance; VV=(-v $HOME/models/ds41-mx4-sparse:/models:ro -v $(dirname $SIDE):/side:ro -v $A/cfg39:/cfg:ro)
[ -n "${BIN:-}" ] && VV+=(-v $BIN:$R/bin/radiance:ro)
[ -n "${SO:-}" ] && VV+=(-v $SO:$R/share/radiance-a8/architectures/deepseek41.so:ro)
[ -n "${LIB:-}" ] && VV+=(-v $LIB:$R/share/radiance-a8/kernels/libr4d.so:ro)
[ -n "${LIBREF:-}" ] && VV+=(-v $LIBREF:$R/share/radiance/kernels/libref.so:ro)
mapfile -t CMD < <(python3 -I - $A/cfg39/$NODE-opts.log <<'PY'
import sys
o=[]
for line in open(sys.argv[1]):
    p=line.split()
    if len(p) < 4 or not p[2].startswith('--') or not line.rstrip().endswith('[command line]'): continue
    k=p[2]; v=p[3]   # the value's first token (the log adds '(...)' notes and units)
    import os
    if k == '--pp-cut' and os.environ.get('CUT'): v = os.environ['CUT']          # round 3: CUT=10,32
    if k == '--host-pool-mib' and os.environ.get('HPM'): v = os.environ['HPM']  # round 3: HPM=<MiB>
    if k in ('--pp-peer','--node-link','--host','--port','--ngram-placement','--live'): continue
    o += [k] + ([v] if v else [])
print('\n'.join(o))
PY
)
CN=all-dg-$TAG; t0=$(date +%s); docker rm -f $CN > /dev/null 2>&1
nice -n 19 docker run --rm --init --name $CN --network none --memory ${MEM:-12g} --memory-swap ${MEM:-12g} --cpus 4 "${EE[@]}" "${VV[@]}" \
  --entrypoint $R/bin/radiance $IMG "${CMD[@]}" --ngram-placement ram --live --host 127.0.0.1 --port 18099 --pp-peer 127.0.0.1:29599 --node-link tcp \
  ${FLAGS:-} --debug-graph 2> $O/dg-$TAG.err > $O/dg-$TAG.out
rc=$?; docker rm -f $CN > /dev/null 2>&1; gzip -f -1 $O/dg-$TAG.err $O/dg-$TAG.out
echo "dg $TAG $NODE (IMG $IMG BIN ${BIN:-img} SO ${SO:-img} LIB ${LIB:-img} LIBREF ${LIBREF:-img} SIDE $(basename $SIDE); env $*): exit $rc, $(( $(date +%s) - t0 )) s, $(zcat $O/dg-$TAG.out.gz | wc -l) graph lines, sorted md5 $(zcat $O/dg-$TAG.out.gz | sort | md5sum | cut -c1-8), $(zcat $O/dg-$TAG.err.gz | grep -c '^E ') E lines" | tee -a $O/hostdg.log
