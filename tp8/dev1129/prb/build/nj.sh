#!/bin/bash
# nj.sh TARGETS... (PRB track 29.11.2026; = dev1129/p3k/build/nj.sh with paths): ninja in ~/gpu/ds41/exl3/build/prb/bld (reflink of build/kvix/bld) with the worktree
# ~/gpu/ds41/exl3/radiance-prb-core at /src, in a throwaway container of radiance-ds41-build:main-e736c019 (no network).
# J=jobs (default 12), DRY=1 = ninja -n.
set -uo pipefail
N=prb-nj-$$; trap "docker kill $N >/dev/null 2>&1 || true" EXIT
s0=$(date +%s)
timeout -k 5 5400 docker run --rm --init --name $N --network none -u $(id -u):$(id -g) \
  -v $HOME/gpu/ds41/exl3/radiance-prb-core:/src:ro -v $HOME/gpu/ds41/exl3/build/prb/bld:/build -v $HOME/gpu/ds41/exl3:/w:ro \
  radiance-ds41-build:main-e736c019 bash -c "nice -n 5 ninja -C /build ${DRY:+-n} -j ${J:-12} $* 2>&1 | grep -v 'occupancy target' | tail -${TAILN:-40}"
rc=$?; echo "rc $rc in $(( $(date +%s) - s0 )) s"
