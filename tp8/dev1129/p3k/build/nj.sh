#!/bin/bash
# nj.sh TARGETS... (P3K build, 29.11.2026; = tp8/p3/build/nj.sh with paths): ninja in ~/gpu/ds41/exl3/build/p3k/bld (reflink of build/kvix/bld) with the worktree
# ~/gpu/ds41/exl3/radiance-p3k-core at /src, in a throwaway container of radiance-ds41-build:main-e736c019 (no network).
# J=jobs (default 12), DRY=1 = ninja -n.
set -uo pipefail
N=p3k-nj-$$; trap "docker kill $N >/dev/null 2>&1 || true" EXIT
s0=$(date +%s)
timeout -k 5 5400 docker run --rm --init --name $N --network none -u $(id -u):$(id -g) \
  -v $HOME/gpu/ds41/exl3/radiance-p3k-core:/src:ro -v $HOME/gpu/ds41/exl3/build/p3k/bld:/build -v $HOME/gpu/ds41/exl3:/w:ro \
  radiance-ds41-build:main-e736c019 bash -c "nice -n 5 ninja -C /build ${DRY:+-n} -j ${J:-12} $* 2>&1 | grep -v 'occupancy target' | tail -${TAILN:-40}"
rc=$?; echo "rc $rc in $(( $(date +%s) - s0 )) s"
