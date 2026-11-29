#!/bin/bash
# mkctx.sh (dev1129 ALL 29.11.): the image ctx + TAG + the pair kit's env files + KIT.md5 from the current build outputs (bin from
# build/all/bld stripped --strip-unneeded, lib all/lib/libr4d-all.so, plugin all/out/arch/all-<arch8>.so); the provenance text is edited by
# hand first (opt/radiance/share/radiance/dev1129-all-PROVENANCE.txt). Then: bash kit/dryrun-all.sh.
set -euo pipefail
A=$HOME/gpu/ds41/tp8/dev1129/all; C=$A/image/ctx; X=$HOME/gpu/ds41/exl3
E=$(git -C $X/radiance-all-core rev-parse --short=8 HEAD); L=$(git -C $X/radiance-all-lib rev-parse --short=8 HEAD); H=$(git -C $X/radiance-all-arch rev-parse --short=8 HEAD)
for w in core lib arch; do git -C $X/radiance-all-$w diff --quiet HEAD || { echo "radiance-all-$w is dirty"; exit 1; }; done
TAG=radiance-local:ds41-dev1129-all-$E-$L-$H
strip --strip-unneeded -o $C/opt/radiance/bin/radiance $X/build/all/bld/bin/radiance
cp $A/lib/libr4d-all.so $C/opt/radiance/share/radiance-a8/kernels/libr4d.so
cp $A/out/arch/all-$H.so $C/opt/radiance/share/radiance-a8/architectures/deepseek41.so
grep -q "^$TAG " $C/opt/radiance/share/radiance/dev1129-all-PROVENANCE.txt || { echo "provenance does not start with $TAG: edit it first"; exit 1; }
(cd $C && find opt -type f | sort | xargs md5sum > ../ctx.md5 && md5sum Dockerfile >> ../ctx.md5)
echo $TAG > $A/image/TAG; echo $TAG > $A/kit/TAG
for n in gpu02 gpu03; do for f in B H PSR C2 L C P PB; do python3 -I $A/kit/pair/mkenv-all.py $A/kit/pair/ref/$n/env-s19-prb0.sh $A/kit/pair/env/$n/env-all-$f.sh $TAG $f > /dev/null; done; done
(cd $A/kit && find . -type f \( -name '*.sh' -o -name '*.py' -o -name '*.md' -o -name 'TAG' -o -name '*.txt' -o -name '*.json' \) -not -path './*/runs/*' -not -path './dry/*' -not -name KIT.md5 | sort | xargs md5sum | cut -c1-8,33- > KIT.md5)
echo "$TAG: $(cut -c1-8,33- $A/image/ctx.md5 | head -3 | tr '\n' ' ')"
