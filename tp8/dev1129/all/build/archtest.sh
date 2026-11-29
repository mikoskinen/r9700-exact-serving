#!/bin/bash
# archtest.sh TEST (dev1129 ALL build, from p3k; = tp8/p3/build/archtest.sh with paths): compiles and runs ~/gpu/ds41/exl3/radiance-all-arch/tests/TEST.cpp (a host-only deepseek41 test:
# ds41_layers.h arithmetic) with g++-14 in a throwaway container of the build image; binary in ~/gpu/ds41/tp8/dev1129/all/out/archtest.
set -uo pipefail
T=$1; shift
O=$HOME/gpu/ds41/tp8/dev1129/all/out/archtest; mkdir -p $O
docker run --rm --network none -u $(id -u):$(id -g) -v $HOME/gpu/ds41/exl3/radiance-all-arch:/src:ro -v $O:/out \
  radiance-ds41-build:main-e736c019 bash -c "g++-14 -O2 -g -std=gnu++20 -Wall -Wextra -Wno-unused-parameter -I/src/tests -I/src/core -I/src/abi \
  -o /out/$T /src/tests/$T.cpp 2>&1 | grep -E 'error|warning' | head -20; cd /tmp && /out/$T $* 2>&1"
