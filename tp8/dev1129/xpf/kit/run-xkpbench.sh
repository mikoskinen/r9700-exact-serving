#!/bin/bash
# run-xkpbench.sh NODE (dev1129 XPF 29.11., lever XKP's oracle + the handover's 'DMA collapse' premise; ~3 card min a node, read-only bench):
# copies bench/xkpbench (md5 9ba9a362, from xkpbench.cpp 7f3a535c + core/device/aql_link_w.h of ds41-xpf-core c0076490) to NODE:~/gpu/xpf-bench/
# and runs it in the base image (radiance-local:ds41-dev-kvix-b9edb704: its HIP runtime) on each card group, every card of the group at once,
# timed per card: dma (SDMA H2D), kern W 1 / 4 / 16 (XKP's copy kernel), d2h, kd2h 4; then on the group's first card a VRAM-bound kernel
# beside dma / kern 1 / kern 4 / kern 4 at high priority. Output: dev1129/xpf/bench/NODE-<group>.txt on the workstation (ssh stdout).
# Groups: gpu03 all8 (ROCR 0..7), direct (0,5,6,7 = c4 9d 48 03), switch (1,2,3,4 = 87 8c 92 95); gpu02 direct (0,1,2,3).
# Needs: no container on NODE, the cards idle (it refuses otherwise). DRYRUN=1: no ssh -- prints every line it would run.
set -uo pipefail
H=${1:?NODE}; B=/home/mikoskinen/gpu/ds41/tp8/dev1129/xpf/bench; IMG=radiance-local:ds41-dev-kvix-b9edb704
[ "$(md5sum $B/xkpbench | cut -c1-8)" = 9ba9a362 ] || { echo "bench md5 $(md5sum $B/xkpbench | cut -c1-8) != 9ba9a362"; exit 1; }
case $H in gpu03) GROUPS_="all8=0,1,2,3,4,5,6,7 direct=0,5,6,7 switch=1,2,3,4";; gpu02) GROUPS_="direct=0,1,2,3";; *) echo "gpu02 | gpu03"; exit 2;; esac
D="docker run --rm --device /dev/kfd --device /dev/dri --security-opt seccomp=unconfined --ulimit memlock=-1:-1 --network none -v \$HOME/gpu/xpf-bench:/b:ro --entrypoint /b/xkpbench"
MODES="dma|kern 1|kern 4|kern 16|d2h|kd2h 4"; BESIDE="beside dma|beside kern 1|beside kern 4|beside kern 4 1"
run() { if [ "${DRYRUN:-0}" != 0 ]; then echo "  ssh -n $H \"timeout 300 $D -e ROCR_VISIBLE_DEVICES=$1 $IMG $2\""; else ssh -n $H "timeout 300 $D -e ROCR_VISIBLE_DEVICES=$1 $IMG $2" 2>&1; fi; }
if [ "${DRYRUN:-0}" = 0 ]; then
  [ "$(ssh -n $H 'docker ps -q | wc -l')" = 0 ] || { echo "STOP: $H runs a container"; exit 1; }
  ssh -n $H "mkdir -p ~/gpu/xpf-bench" && scp -q $B/xkpbench $H:gpu/xpf-bench/xkpbench || { echo "STOP: copy to $H failed"; exit 1; }
else echo "DRYRUN $H: copy $B/xkpbench -> $H:gpu/xpf-bench/; groups $GROUPS_"; fi
for g in $GROUPS_; do
  lab=${g%%=*}; ro=${g#*=}; O=$B/$H-$lab.txt; [ "${DRYRUN:-0}" != 0 ] && O=/dev/stdout
  { echo "# xkpbench $H $lab (ROCR $ro) $(date '+%F %T')"
    IFS='|'; for m in $MODES; do IFS=' '; run $ro "$m"; IFS='|'; done
    for m in $BESIDE; do IFS=' '; run ${ro%%,*} "$m"; IFS='|'; done; IFS=' '; } > $O
  [ "${DRYRUN:-0}" = 0 ] && grep -E "sum of per-card|beside the copy" $O | sed "s/^/$lab: /"
done
