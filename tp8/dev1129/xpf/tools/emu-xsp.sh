#!/bin/bash
# emu-xsp.sh [SRC] (dev1129 XPF round 2, lever XSP): r4d_emu_mxfxsp built as tp8/kvix/kit/emu-kvix.sh builds r4d_emu (clang++ -x c++
# -O2 -ffp-contract=off, the emulator's hip headers) from SRC (default the XSP lib worktree) into ~/gpu/ds41/exl3/build/xpf/remu-lib
# (or $O), in a throwaway build container; then runs it under RUNS (a ';'-separated list of env sets; default: XSP unset (the served
# control), S 8 XB 8 (the kept form), S 2 XB 3, S 1 XB 1, S 8 XB 8 with the 8-bit d plane (R4D_MXF_D3=0)).
set -uo pipefail
SRC=${1:-$HOME/gpu/ds41/exl3/radiance-xpf-lib}; O=${O:-$HOME/gpu/ds41/exl3/build/xpf/remu-lib}; mkdir -p $O
RUNS=${RUNS:-"R4D_MXF_XSP=0;R4D_MXF_XSP=8 R4D_MXF_XSP_XB=8;R4D_MXF_XSP=2 R4D_MXF_XSP_XB=3;R4D_MXF_XSP=1 R4D_MXF_XSP_XB=1;R4D_MXF_XSP=8 R4D_MXF_XSP_XB=8 R4D_MXF_D3=0"}
docker run --rm --network none -u $(id -u):$(id -g) -e RUNS="$RUNS" -v $SRC:/src:ro -v $O:/build/remu radiance-ds41-build:main-e736c019 bash -c '
CXX=/opt/rocm/core-10.1/lib/llvm/bin/clang++
F="-std=c++20 -O2 -ffp-contract=off -Wno-psabi -I/src/tests/r4d_emu/emu -I/src/tests/r4d_emu -I/src/abi -I/src/libr4d"
O=/build/remu; cd $O
for s in emu/emu ref_host cfg_stub; do
  b=$(basename $s); [ -f $O/$b.o ] && [ $O/$b.o -nt /src/tests/r4d_emu/$s.cpp ] && [ $O/$b.o -nt /src/tests/r4d_emu/emu/hip/hip_runtime.h ] && continue
  ( nice -n 10 $CXX $F -c /src/tests/r4d_emu/$s.cpp -o $O/$b.o > $O/$b.log 2>&1; echo "emu $b rc=$?" ) &
done
( nice -n 10 $CXX $F -c /src/tests/r4d_emu/test_mxfxsp.cpp -o $O/test_mxfxsp.o > $O/test_mxfxsp.log 2>&1; echo "test mxfxsp compile rc=$?" ) &
wait
$CXX -o $O/r4d_emu_mxfxsp $O/test_mxfxsp.o $O/emu.o $O/ref_host.o $O/cfg_stub.o -ldl -lpthread >> $O/test_mxfxsp.log 2>&1; echo "test mxfxsp link rc=$?"
grep -E "error|undefined" $O/test_mxfxsp.log | head -20
IFS=";"; i=0
for r in $RUNS; do
  i=$((i+1)); ( unset IFS; env $r timeout 3000 $O/r4d_emu_mxfxsp > $O/run-mxfxsp-$i.out 2>&1; echo "run $i [$r] rc=$?: $(tail -1 $O/run-mxfxsp-$i.out)" ) &
done
wait'
