#!/bin/bash
# emu-ws.sh TAG SRC (track small 29.11.): r4d_emu_ds41wsamp (tests/r4d_emu/test_ds41wsamp.cpp + libr4d/r4d_ds41_wsamp.hip from SRC)
# built as tp8/kvix/kit/emu-kvix.sh builds r4d_emu (clang++ -x c++ -O2 -ffp-contract=off, the emulator's hip headers), the emu /
# ref_host / cfg_stub objects reflinked from build/kvix/remu-lib (same sources: the base's tests/r4d_emu), into
# ~/gpu/ds41/exl3/build/small/remu/TAG; then runs it (ARGS, e.g. --quick).
set -uo pipefail
TAG=${1:?tag}; SRC=${2:?src}; O=$HOME/gpu/ds41/exl3/build/small/remu/$TAG; mkdir -p $O
for f in emu.o ref_host.o cfg_stub.o; do [ -f $O/$f ] || cp --reflink=auto $HOME/gpu/ds41/exl3/build/kvix/remu-lib/$f $O/; done
docker run --rm --network none -u $(id -u):$(id -g) -e ARGS="${ARGS:-}" -v $SRC:/src:ro -v $O:/build/remu radiance-ds41-build:main-e736c019 bash -c '
CXX=/opt/rocm/core-10.1/lib/llvm/bin/clang++
F="-std=c++20 -O2 -ffp-contract=off -Wno-psabi -I/src/tests/r4d_emu/emu -I/src/tests/r4d_emu -I/src/abi -I/src/libr4d"
O=/build/remu; cd $O
$CXX $F -x c++ -c /src/libr4d/r4d_ds41_wsamp.hip -o $O/r4d_ds41_wsamp.o > $O/r4d_ds41_wsamp.log 2>&1 || { echo "kernel build failed"; tail -20 $O/r4d_ds41_wsamp.log; exit 1; }
$CXX $F -c /src/tests/r4d_emu/test_ds41wsamp.cpp -o $O/test_ds41wsamp.o > $O/test_ds41wsamp.log 2>&1 || { echo "test build failed"; tail -20 $O/test_ds41wsamp.log; exit 1; }
$CXX -o $O/r4d_emu_ds41wsamp $O/test_ds41wsamp.o $O/r4d_ds41_wsamp.o $O/emu.o $O/ref_host.o $O/cfg_stub.o -ldl -lpthread >> $O/test_ds41wsamp.log 2>&1 || { echo "link failed"; tail -20 $O/test_ds41wsamp.log; exit 1; }
s0=$(date +%s); timeout 3000 $O/r4d_emu_ds41wsamp $ARGS > $O/run.out 2>&1; echo "run rc=$? in $(( $(date +%s) - s0 )) s: $(tail -1 $O/run.out)"'
