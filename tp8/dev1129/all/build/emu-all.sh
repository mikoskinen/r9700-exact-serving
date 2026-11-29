#!/bin/bash
# emu-all.sh [TESTS] (dev1129 ALL 29.11.): the r4d_emu suites of the combined branches, each built as its track built it
# (clang++ -x c++ -O2 -ffp-contract=off, the emulator's hip headers) in a throwaway build container, objects in
# ~/gpu/ds41/exl3/build/all/remu-{core,lib}; then run. TESTS (default all four):
#   xkpcopy  core tree tests/r4d_emu/test_xkpcopy.cpp + emu.cpp (dev1129 XPF lever XKP; = build/xpf/remu's form)
#   mxfxsp   lib tree test_mxfxsp.cpp under xpf's five env sets (= xpf/tools/emu-xsp.sh)
#   ds41wsamp lib tree test_ds41wsamp.cpp + r4d_ds41_wsamp.hip (= small/build/emu-ws.sh)
#   ds41kvix lib tree test_ds41kvix.cpp + ds41idx + ds41i9b (= tp8/kvix/kit/emu-kvix.sh)
# Output: one line a test run on stdout (+ the run files in the object dirs).
set -uo pipefail
TESTS=${1:-"xkpcopy mxfxsp ds41wsamp ds41kvix"}
CS=$HOME/gpu/ds41/exl3/radiance-all-core; LS=$HOME/gpu/ds41/exl3/radiance-all-lib
OC=$HOME/gpu/ds41/exl3/build/all/remu-core; OL=$HOME/gpu/ds41/exl3/build/all/remu-lib; mkdir -p $OC $OL
IMG=radiance-ds41-build:main-e736c019
CXXF='CXX=/opt/rocm/core-10.1/lib/llvm/bin/clang++; F="-std=c++20 -O2 -ffp-contract=off -Wno-psabi -I/src/tests/r4d_emu/emu -I/src/tests/r4d_emu -I/src/abi -I/src/libr4d"'
for t in $TESTS; do case $t in
xkpcopy) docker run --rm --network none -u $(id -u):$(id -g) -v $CS:/src:ro -v $OC:/build/remu $IMG bash -c "$CXXF"'
  O=/build/remu; cd $O
  $CXX $F -c /src/tests/r4d_emu/emu/emu.cpp -o $O/emu.o > $O/emu.log 2>&1 || { echo "xkpcopy: emu build failed"; exit 1; }
  $CXX $F -c /src/tests/r4d_emu/test_xkpcopy.cpp -o $O/test_xkpcopy.o > $O/t.log 2>&1 && $CXX -o $O/r4d_emu_xkpcopy $O/test_xkpcopy.o $O/emu.o -ldl -lpthread >> $O/t.log 2>&1 || { echo "xkpcopy: build failed"; tail -5 $O/t.log; exit 1; }
  timeout 3000 $O/r4d_emu_xkpcopy > $O/run.out 2>&1; echo "xkpcopy rc=$?: $(tail -1 $O/run.out)"' ;;
mxfxsp) RUNS="R4D_MXF_XSP=0;R4D_MXF_XSP=8 R4D_MXF_XSP_XB=8;R4D_MXF_XSP=2 R4D_MXF_XSP_XB=3;R4D_MXF_XSP=1 R4D_MXF_XSP_XB=1;R4D_MXF_XSP=8 R4D_MXF_XSP_XB=8 R4D_MXF_D3=0"
  docker run --rm --network none -u $(id -u):$(id -g) -e RUNS="$RUNS" -v $LS:/src:ro -v $OL:/build/remu $IMG bash -c "$CXXF"'
  O=/build/remu; cd $O
  for s in emu/emu ref_host cfg_stub; do b=$(basename $s); [ -f $O/$b.o ] && continue
    ( nice -n 10 $CXX $F -c /src/tests/r4d_emu/$s.cpp -o $O/$b.o > $O/$b.log 2>&1 || echo "emu $b build failed" ) & done; wait
  nice -n 10 $CXX $F -c /src/tests/r4d_emu/test_mxfxsp.cpp -o $O/test_mxfxsp.o > $O/test_mxfxsp.log 2>&1 && \
    $CXX -o $O/r4d_emu_mxfxsp $O/test_mxfxsp.o $O/emu.o $O/ref_host.o $O/cfg_stub.o -ldl -lpthread >> $O/test_mxfxsp.log 2>&1 || { echo "mxfxsp: build failed"; tail -5 $O/test_mxfxsp.log; exit 1; }
  IFS=";"; i=0
  for r in $RUNS; do i=$((i+1)); ( unset IFS; env $r timeout 3000 $O/r4d_emu_mxfxsp > $O/run-mxfxsp-$i.out 2>&1; echo "mxfxsp run $i [$r] rc=$?: $(tail -1 $O/run-mxfxsp-$i.out)" ) & done
  wait' ;;
ds41wsamp) docker run --rm --network none -u $(id -u):$(id -g) -v $LS:/src:ro -v $OL:/build/remu $IMG bash -c "$CXXF"'
  O=/build/remu; cd $O
  for s in emu/emu ref_host cfg_stub; do b=$(basename $s); [ -f $O/$b.o ] && continue; $CXX $F -c /src/tests/r4d_emu/$s.cpp -o $O/$b.o > $O/$b.log 2>&1; done
  $CXX $F -x c++ -c /src/libr4d/r4d_ds41_wsamp.hip -o $O/r4d_ds41_wsamp.o > $O/r4d_ds41_wsamp.log 2>&1 || { echo "ds41wsamp: kernel build failed"; exit 1; }
  $CXX $F -c /src/tests/r4d_emu/test_ds41wsamp.cpp -o $O/test_ds41wsamp.o > $O/test_ds41wsamp.log 2>&1 && \
    $CXX -o $O/r4d_emu_ds41wsamp $O/test_ds41wsamp.o $O/r4d_ds41_wsamp.o $O/emu.o $O/ref_host.o $O/cfg_stub.o -ldl -lpthread >> $O/test_ds41wsamp.log 2>&1 || { echo "ds41wsamp: build failed"; exit 1; }
  timeout 3000 $O/r4d_emu_ds41wsamp > $O/run-ds41wsamp.out 2>&1; echo "ds41wsamp rc=$?: $(tail -1 $O/run-ds41wsamp.out)"' ;;
ds41kvix) docker run --rm --network none -u $(id -u):$(id -g) -e TESTS="ds41kvix ds41idx ds41i9b" -v $LS:/src:ro -v $OL:/build/remu $IMG bash -c "$CXXF"'
  O=/build/remu; cd $O
  ( [ -f $O/r4d_qk_norm_rope_gate.o ] || $CXX $F -c /src/tests/r4d_emu/emu_qk_norm_rope_gate.cpp -o $O/r4d_qk_norm_rope_gate.o > $O/r4d_qk_norm_rope_gate.log 2>&1 ) &
  for u in r4d_ds41_sparse r4d_ds41_elem r4d_ds41_f32pf; do ( nice -n 10 $CXX $F -x c++ -c /src/libr4d/$u.hip -o $O/$u.o > $O/$u.log 2>&1 || echo "unit $u failed" ) & done
  for s in emu/emu ref_host cfg_stub; do b=$(basename $s); [ -f $O/$b.o ] && continue; ( $CXX $F -c /src/tests/r4d_emu/$s.cpp -o $O/$b.o > $O/$b.log 2>&1 ) & done
  wait
  for t in $TESTS; do ( nice -n 10 $CXX $F -c /src/tests/r4d_emu/test_$t.cpp -o $O/test_$t.o > $O/test_$t.log 2>&1 &&
    $CXX -o $O/r4d_emu_$t $O/test_$t.o $O/r4d_ds41_sparse.o $O/r4d_ds41_elem.o $O/r4d_qk_norm_rope_gate.o $O/r4d_ds41_f32pf.o $O/emu.o $O/ref_host.o \
         $O/cfg_stub.o -ldl -lpthread >> $O/test_$t.log 2>&1 || echo "test $t build failed" ) & done
  wait
  for t in $TESTS; do ( timeout 3000 $O/r4d_emu_$t > $O/run-$t.out 2>&1; echo "$t rc=$?: $(tail -1 $O/run-$t.out)" ) & done
  wait' ;;
*) echo "unknown test $t" ;; esac; done
