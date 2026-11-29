#!/bin/bash
# rt.sh TEST [ARGS...] (P3K build; = tp8/p3/build/rt.sh with paths): runs /build/tests/TEST in a throwaway container of the build image (no network, no card:
# ROCR_VISIBLE_DEVICES=99 is set by the e2e tests themselves), the worktree at /src read-only; output to stdout.
set -uo pipefail
T=$1; shift
N=p3k-rt-$$; trap "docker kill $N >/dev/null 2>&1 || true" EXIT
s0=$(date +%s)
timeout -k 5 ${TMO:-3000} docker run --rm --init --name $N --network none -u $(id -u):$(id -g) --cpus ${CPUS:-8} --memory ${MEM:-16g} \
  -e TMPDIR=/build/tmp-rt -v $HOME/gpu/ds41/exl3/radiance-p3k-core:/src:ro -v $HOME/gpu/ds41/exl3/build/p3k/bld:/build -v $HOME/gpu/ds41/exl3:/w:ro \
  ${XENV:+-e RAD_CHAIN_ENGINE_ENV="$XENV"} radiance-ds41-build:main-e736c019 bash -c "mkdir -p /build/tmp-rt && cd /build && ./tests/$T $* 2>&1"
rc=$?; echo "rc $rc in $(( $(date +%s) - s0 )) s"
