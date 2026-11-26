#!/bin/bash
# build.sh [OUTNAME] (kt-mxf-1126) -- the team harness ktb (tools/ktb/ktb.cpp + w4part.inc) over this worktree's libr4d TUs incl.
# r4d_moe_mxf.hip (the MXF form), flags as kernel-team-1126/bench/scripts/build.sh (= kit/r242 build-i8.sh). Throwaway container,
# sources read-only; binary -> kernel-team-1126/bench/bin/OUTNAME (default ktm); kernel resource usage of the MXF kernels ->
# kernel-team-1126/bench/out/OUTNAME-res.txt.
set -euo pipefail
W=$(cd "$(dirname "$0")/../.." && pwd)
B=/home/mikoskinen/gpu/ds41/tp8/kernel-team-1126/bench
O=$B/bin; NAME=${1:-ktm}
F="-DR4D_HAVE_GGML=1 -DRAD_HAVE_HIP=1 -D__HIP_PLATFORM_AMD__=1 -D__HIP_ROCclr__=1 -I/src/libr4d -I/src/libquant -I/src/abi -O3 -DNDEBUG -std=gnu++17 --offload-arch=gfx1201 -fPIC -Wall -Wextra -Wno-unused-parameter -Wno-missing-field-initializers -ffp-contract=off -g0 --no-offload-compress"
N=kt-mxf-build-$$; trap "docker kill $N >/dev/null 2>&1 || true" EXIT
timeout -k 5 1800 docker run --rm --init --name $N --network none -u $(id -u):$(id -g) -v $W:/src:ro -v $O:/out -v $B/out:/res radiance-ds41-build:main-e736c019 bash -c "
set -e; CXX=/opt/rocm/core-10.1/lib/llvm/bin/clang++; T=\$(mktemp -d)
\$CXX $F -x hip -c /src/libr4d/r4d_ds41_mxfp4.hip -o \$T/a.o &
\$CXX $F -x hip -c /src/libr4d/r4d_ds41_mxfp4_mr.hip -o \$T/b.o &
\$CXX $F -x hip -c /src/libr4d/r4d_quant_act_fp8.hip -o \$T/e.o &
\$CXX $F -x hip -c /src/tools/ktb/ktb.cpp -o \$T/c.o 2>&1 | grep -v 'occupancy target' || true &
\$CXX $F -x hip -c /src/libr4d/r4d_moe_mxfp4.hip -o \$T/d.o 2>&1 | grep -v 'occupancy target' | grep -iE 'error' || true &
\$CXX $F -Rpass-analysis=kernel-resource-usage -x hip -c /src/libr4d/r4d_moe_mxf.hip -o \$T/m.o > \$T/res.txt 2>&1 || { cat \$T/res.txt | grep -iE 'error' | head -30; exit 1; }
wait
grep -E 'Function Name|VGPRs:|ScratchSize|Occupancy|SGPRs:' \$T/res.txt | sed 's/.*remark: //' > /res/$NAME-res.txt || true
\$CXX --hip-link --offload-arch=gfx1201 \$T/a.o \$T/b.o \$T/c.o \$T/d.o \$T/e.o \$T/m.o -o /out/$NAME 2>&1 | grep -v 'occupancy target' || true
ls -la /out/$NAME
"
cd $O && md5sum $NAME | cut -c1-8
