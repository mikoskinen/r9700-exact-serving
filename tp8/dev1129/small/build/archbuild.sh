#!/bin/bash
# (track small 29.11.: = p3k/build/archbuild.sh with out in tp8/dev1129/small/out/arch)
# archbuild-a8.sh WORKTREE OUTNAME (MXFP4 TP8 (b) 26.11.: kit/r208/archbuild.sh with out in tp8/mx4tp8/a8/out; was: DRAFTER round 208: = kit/r204/gq64build.sh with out/r208/arch) -- deepseek41.so (3 TUs: arch/deepseek41/deepseek41.cpp + libquant
# lq_ggml_planes / lq_ggml_tables) from WORKTREE with the compile / link lines of the facx build tree (out/bld-facx's
# compile_commands.json: g++-14 -O2 -g, -I/src/abi -I/build/rad_include), in a throwaway container of the build image (worktree at /src,
# bld-facx READ-ONLY at /build), objects in the container's /tmp; then strip --strip-unneeded (mkimg-hm2.sh's form).
# Method check: WORKTREE at dd89ed7b must give the stripped md5 of aos-14862516's deepseek41.so (91e55614).
set -euo pipefail
WT=${1:?worktree}; N=${2:?outname}; O=$HOME/gpu/ds41/tp8/dev1129/small/out/arch; B=$HOME/gpu/ds41/tp8/drafter/out/bld-facx
mkdir -p $O
echo "$(git -C $WT rev-parse --abbrev-ref HEAD) $(git -C $WT rev-parse HEAD) dirty=$(git -C $WT diff --quiet HEAD && echo 0 || echo 1) $(date '+%F %T')" > $O/$N-head.txt
docker run --rm --network none -u $(id -u):$(id -g) -v $WT:/src:ro -v $B:/build:ro -v $O:/out radiance-ds41-build:main-e736c019 bash -c "
set -euo pipefail; mkdir -p /tmp/b && cd /tmp/b
CF='-DRAD_ARCH_HAVE_GGML=1 -DRAD_DEFAULT_HOME=\"/opt/radiance/share/radiance\" -DRAD_HAVE_HIP=1 -D__HIP_PLATFORM_AMD__=1 -Ddeepseek41_EXPORTS -I/src/arch/deepseek41/../../libquant -I/src/abi -I/build/rad_include -isystem /opt/rocm/include -O2 -g -DNDEBUG -std=gnu++20 -fPIC -Wall -Wextra -Wno-unused-parameter -Wno-missing-field-initializers'
s0=\$(date +%s)
eval g++-14 \$CF -o d.o -c /src/arch/deepseek41/deepseek41.cpp 2> /out/$N-cc.log &
eval g++-14 \$CF -o p.o -c /src/libquant/lq_ggml_planes.cpp 2>> /out/$N-cc2.log &
eval g++-14 \$CF -o t.o -c /src/libquant/lq_ggml_tables.cpp 2>> /out/$N-cc3.log &
wait
g++-14 -fPIC -O2 -g -DNDEBUG -shared -o /out/$N-unstripped.so d.o p.o t.o
strip --strip-unneeded -o /out/$N.so /out/$N-unstripped.so
echo \"built in \$(( \$(date +%s) - s0 )) s\"
"
grep -c ' warning: ' $O/$N-cc.log || true
md5sum $O/$N.so $O/$N-unstripped.so | cut -c1-8,34-
