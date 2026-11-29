#!/bin/bash
# rte.sh TEST (= rt.sh + EENV="-e K=V ..." passed to the container) [ARGS...] (PRB track; = dev1129/p3k/build/rt.sh with paths): runs /build/tests/TEST in a throwaway container of the build image (no network, no card:
# ROCR_VISIBLE_DEVICES=99 is set by the e2e tests themselves), the worktree at /src read-only; output to stdout.
set -uo pipefail
T=$1; shift
N=prb-rte-$$; trap "docker kill $N >/dev/null 2>&1 || true" EXIT
s0=$(date +%s)
timeout -k 5 ${TMO:-3000} docker run --rm --init --name $N --network none -u $(id -u):$(id -g) --cpus ${CPUS:-8} --memory ${MEM:-16g} \
  -e TMPDIR=/build/tmp-rte ${EENV:-} -v $HOME/gpu/ds41/exl3/radiance-prb-core:/src:ro -v $HOME/gpu/ds41/exl3/build/prb/bld:/build -v $HOME/gpu/ds41/exl3:/w:ro \
  ${XENV:+-e RAD_CHAIN_ENGINE_ENV="$XENV"} radiance-ds41-build:main-e736c019 bash -c "mkdir -p /build/tmp-rte && cd /build && ./tests/$T $* 2>&1"
rc=$?; echo "rc $rc in $(( $(date +%s) - s0 )) s"
