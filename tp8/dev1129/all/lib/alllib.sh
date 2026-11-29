#!/bin/bash
# alllib.sh MODE (dev1129 ALL, 29.11.: the combined lib = xpflib.sh (dev1129 XPF round 2, lever XSP on the KVIX lib) + smalllib.sh's r4d_ds41_wsamp.hip TU and link substitution) = tp8/kvix/kit/kvixlib.sh's method (the dq64 objects o-dq64 + the
# ARS / KVIX TUs compiled from SRC) + the two XSP units r4d_moe_mxf.hip (r4d_moe_mxfp4.hip's compile line, the file swapped, -cuid
# fixed as drafter/kit/r284/xspbuild.sh) and r4d_ds41_ggml.hip (its own compile_commands line), in MY reflink build/xpf/bld-lib:
#   MODE=control: SRC = radiance-pp-dev-kvix-lib (659c2ba1, clean) -> expect the served KVIX lib 402f0bc5 byte for byte (the method)
#   MODE=xsp:     SRC = radiance-xpf-lib (branch ds41-xpf-lib)    -> the XSP lib
set -euo pipefail
MODE=${1:?control|all}; B0=$HOME/gpu/ds41/exl3/build/kvix/bld-lib; B=$HOME/gpu/ds41/exl3/build/all/bld-lib
O=$HOME/gpu/ds41/tp8/dev1129/all/lib; mkdir -p $O
case $MODE in control) S=$HOME/gpu/ds41/exl3/radiance-pp-dev-kvix-lib;; all) S=$HOME/gpu/ds41/exl3/radiance-all-lib;; *) exit 2;; esac
[ -d $B ] || { mkdir -p $(dirname $B); cp -a --reflink=always $B0 $B; }
echo "$MODE src $(git -C $S rev-parse HEAD | cut -c1-8) dirty=$(git -C $S diff --quiet HEAD && echo 0 || echo 1) $(date '+%F %T')" >> $O/lib-head.txt
N=all-lib-$MODE-$$; trap "docker kill $N >/dev/null 2>&1 || true" EXIT
timeout -k 5 3000 docker run --rm --init --name $N --network none -u $(id -u):$(id -g) -e MODE=$MODE -e TUS="r4d_ar_entry.hip r4d_rows.cpp r4d_ar_sp_rows.hip r4d_ar_oneshot_2rank_exact.hip r4d_ds41_sparse.hip r4d_ds41_ggml.hip r4d_ds41_wsamp.hip" -v $S:/src:ro -v $B:/build -v $O:/out \
  radiance-ds41-build:main-e736c019 bash -c '
set -euo pipefail; cd /build; D=/build/o-$MODE; rm -rf $D; mkdir -p $D
cp /build/o-dq64/*.o $D/
s0=$(date +%s)
cmd_of() { python3 -I -c "import json,sys; print(next(e[\"command\"] for e in json.load(open(\"/build/compile_commands.json\")) if e[\"file\"]==\"/src/libr4d/\"+sys.argv[1]))" $1; }
for t in $TUS; do
  CMD=$(cmd_of $t); CMD=${CMD/-o libr4d\/CMakeFiles\/libr4d.dir\/$t.o/-o $D/$t.o}
  rm -f $D/$t.o
  ( nice -n 10 bash -c "$CMD" > $D/$t.log 2>&1 || { echo "FAILED $t"; grep -iE "error" $D/$t.log | head -30; exit 1; } ) &
done
CMD=$(cmd_of r4d_moe_mxfp4.hip)
CMD=${CMD/-o libr4d\/CMakeFiles\/libr4d.dir\/r4d_moe_mxfp4.hip.o/-o $D/r4d_moe_mxf.hip.o}
CMD=${CMD/\/src\/libr4d\/r4d_moe_mxfp4.hip//src/libr4d/r4d_moe_mxf.hip}; CMD=$(echo "$CMD" | sed "s/-cuid=[0-9a-f]*/-cuid=6d786669656e6731/")
rm -f $D/r4d_moe_mxf.hip.o
( nice -n 10 bash -c "$CMD" > $D/r4d_moe_mxf.hip.log 2>&1 || { echo "FAILED r4d_moe_mxf.hip"; grep -iE "error" $D/r4d_moe_mxf.hip.log | head -30; exit 1; } ) &
wait
for t in $TUS r4d_moe_mxf.hip; do [ -f $D/$t.o ] || { echo "missing $t.o"; exit 1; }; done
echo "compiled in $(( $(date +%s) - s0 )) s"
for t in r4d_moe_mxf.hip r4d_ds41_ggml.hip r4d_ds41_wsamp.hip; do cmp -s $D/$t.o /build/o-dq64/$t.o && echo "$t.o = o-dq64 byte for byte" || echo "$t.o differs from o-dq64"; done
LK=$(cat /build/dq64-link.txt); LK=${LK//\/build\/o-dq64\//$D\/}; LK=${LK//\/build\/lib-dq64.so/\/build\/lib-$MODE.so}
LK=${LK//libr4d\/CMakeFiles\/libr4d.dir\/r4d_ar_entry.hip.o/$D\/r4d_ar_entry.hip.o}
LK=${LK//libr4d\/CMakeFiles\/libr4d.dir\/r4d_ar_sp_rows.hip.o/$D\/r4d_ar_sp_rows.hip.o}
LK=${LK//libr4d\/CMakeFiles\/libr4d.dir\/r4d_ar_oneshot_2rank_exact.hip.o/$D\/r4d_ar_oneshot_2rank_exact.hip.o}
LK=${LK//libr4d\/CMakeFiles\/libr4d.dir\/r4d_ds41_wsamp.hip.o/$D\/r4d_ds41_wsamp.hip.o}
export OBJ=$D
echo "$LK" > /out/lib-$MODE-link.txt
eval "$LK" 2>&1 | grep -v "occupancy target" || true; cp /build/lib-$MODE.so /out/libr4d-$MODE.so'
md5sum $O/libr4d-$MODE.so | cut -c1-8,33-
