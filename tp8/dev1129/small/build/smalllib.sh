#!/bin/bash
# smalllib.sh MODE (track small 29.11.; = tp8/kvix/kit/kvixlib.sh with r4d_ds41_wsamp.hip in TUS, MY reflink of the lib build dir
# ~/gpu/ds41/exl3/build/small/bld-lib and out in tp8/dev1129/small/out/lib):
#   MODE=control: SRC = radiance-pp-dev-kvix-lib (659c2ba1, the base)   -> expect the base lib 402f0bc5 byte for byte (the method)
#   MODE=small:   SRC = radiance-small-lib (branch ds41-small-lib)       -> the small lib
set -euo pipefail
MODE=${1:?control|small}; B=$HOME/gpu/ds41/exl3/build/small/bld-lib; O=$HOME/gpu/ds41/tp8/dev1129/small/out/lib; mkdir -p $O
case $MODE in control) S=$HOME/gpu/ds41/exl3/radiance-pp-dev-kvix-lib;; small) S=$HOME/gpu/ds41/exl3/radiance-small-lib;; *) exit 2;; esac
echo "$MODE src $(git -C $S rev-parse HEAD | cut -c1-8) dirty=$(git -C $S diff --quiet HEAD && echo 0 || echo 1) $(date '+%F %T')" >> $O/lib-head.txt
N=small-lib-$MODE-$$; trap "docker kill $N >/dev/null 2>&1 || true" EXIT
timeout -k 5 3000 docker run --rm --init --name $N --network none -u $(id -u):$(id -g) -e MODE=$MODE -e TUS="r4d_ar_entry.hip r4d_rows.cpp r4d_ar_sp_rows.hip r4d_ar_oneshot_2rank_exact.hip r4d_ds41_sparse.hip r4d_ds41_wsamp.hip" -v $S:/src:ro -v $B:/build -v $O:/out \
  radiance-ds41-build:main-e736c019 bash -c '
set -euo pipefail; cd /build; D=/build/o-$MODE; rm -rf $D; mkdir -p $D
cp /build/o-dq64/*.o $D/
s0=$(date +%s)
cmd_of() { python3 -I -c "import json,sys; print(next(e[\"command\"] for e in json.load(open(\"/build/compile_commands.json\")) if e[\"file\"]==\"/src/libr4d/\"+sys.argv[1]))" $1; }
for t in $TUS; do
  CMD=$(cmd_of $t); CMD=${CMD/-o libr4d\/CMakeFiles\/libr4d.dir\/$t.o/-o $D/$t.o}
  ( nice -n 10 bash -c "$CMD" > $D/$t.log 2>&1 || { echo "FAILED $t"; grep -iE "error" $D/$t.log | head -30; exit 1; } ) &
done
wait
for t in $TUS; do [ -f $D/$t.o ] || { echo "missing $t.o"; exit 1; }; done
echo "compiled in $(( $(date +%s) - s0 )) s"
LK=$(cat /build/dq64-link.txt); LK=${LK//\/build\/o-dq64\//$D\/}; LK=${LK//\/build\/lib-dq64.so/\/build\/lib-$MODE.so}
LK=${LK//libr4d\/CMakeFiles\/libr4d.dir\/r4d_ar_entry.hip.o/$D\/r4d_ar_entry.hip.o}
LK=${LK//libr4d\/CMakeFiles\/libr4d.dir\/r4d_ar_sp_rows.hip.o/$D\/r4d_ar_sp_rows.hip.o}
LK=${LK//libr4d\/CMakeFiles\/libr4d.dir\/r4d_ar_oneshot_2rank_exact.hip.o/$D\/r4d_ar_oneshot_2rank_exact.hip.o}
LK=${LK//libr4d\/CMakeFiles\/libr4d.dir\/r4d_ds41_wsamp.hip.o/$D\/r4d_ds41_wsamp.hip.o}
export OBJ=$D
echo "$LK" > /out/lib-$MODE-link.txt
eval "$LK" 2>&1 | grep -v "occupancy target" || true; cp /build/lib-$MODE.so /out/libr4d-$MODE.so'
md5sum $O/libr4d-$MODE.so | cut -c1-8,33-
