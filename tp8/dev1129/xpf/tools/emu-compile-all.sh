#!/bin/bash
# emu-compile-all.sh SRC OUT (dev1129 XPF round 2): -fsyntax-only of every r4d_emu unit and test of tests/CMakeLists.txt (R4D_EMU_HIP,
# R4D_EMU_TESTS) under SRC's emulator headers -- the regression of the emulator header additions (they only define names the header
# did not have); one line a file with its rc, in OUT.
SRC=${1:?}; OUT=${2:?}
docker run --rm --network none -u $(id -u):$(id -g) -v $SRC:/src:ro radiance-ds41-build:main-e736c019 bash -c '
CXX=/opt/rocm/core-10.1/lib/llvm/bin/clang++
F="-std=c++20 -O0 -ffp-contract=off -Wno-psabi -fsyntax-only -I/src/tests/r4d_emu/emu -I/src/tests/r4d_emu -I/src/abi -I/src/libr4d"
U=$(sed -n "/^set(R4D_EMU_HIP/,/)/p" /src/tests/CMakeLists.txt | grep -o "r4d_[a-z0-9_]*\.hip")
T=$(sed -n "/^set(R4D_EMU_TESTS/,/)/p" /src/tests/CMakeLists.txt | sed "s/set(R4D_EMU_TESTS//; s/)//" | tr -s " \n" " ")
run() { nice -n 10 $CXX $F "$@" > /dev/null 2>/tmp/e.$$.$RANDOM; }
for u in $U; do ( nice -n 10 $CXX $F -x c++ /src/libr4d/$u 2>/dev/null >/dev/null; echo "unit $u rc=$?" ) & while [ $(jobs -r | wc -l) -ge 12 ]; do sleep 0.2; done; done
for t in $T mxfxsp; do ( nice -n 10 $CXX $F /src/tests/r4d_emu/test_$t.cpp 2>/dev/null >/dev/null; echo "test $t rc=$?" ) & while [ $(jobs -r | wc -l) -ge 12 ]; do sleep 0.2; done; done
wait' > $OUT 2>&1
echo "$(grep -c "rc=0" $OUT) rc=0, $(grep -vc "rc=0" $OUT) other"
