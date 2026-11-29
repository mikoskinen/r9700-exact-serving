#!/bin/bash
# dryrun-all.sh (dev1129 ALL 29.11.): the DRYRUN of every entry point of this kit, read-only on the nodes (docker ps / image inspect,
# sysfs caps, md5s, free RAM / disk; the node harness's own DRYRUN, which writes nothing); local writes only in kit/*/runs/ and kit/dry/.
# Output kit/dry/dryrun-all.out; the last line says PASS or which entry failed to run.
K=$(cd "$(dirname "$0")" && pwd); D=$K/dry; mkdir -p $D; O=$D/dryrun-all.out; : > $O; bad=""
step() { local nm=$1; shift; echo "=== $nm: $*" >> $O; ( "$@" ) >> $O 2>&1 || bad="$bad $nm"; }
step ship-gpu02 env DRYRUN=1 bash $K/ship-all.sh gpu02
step ship-gpu03 env DRYRUN=1 bash $K/ship-all.sh gpu03
step capnow-gpu02 bash $K/capnow.sh gpu02
step capnow-gpu03 bash $K/capnow.sh gpu03
for f in B H PSR C2 L C P PB; do step pair-$f env DRYRUN=1 NODEDRY=1 bash $K/pair/agx-all.sh dry$f $f; done
step pair-combo env DRYRUN=1 bash $K/pair/agx-all.sh dryPSRL PSR+L
step p3k-up env DRYRUN=1 bash $K/p3k/p3k-up.sh dryall
step p3k-cells env DRYRUN=1 bash $K/p3k/p3k-cells.sh dryall
for a in S X Z; do step tp8-$a env DRYRUN=1 ARM=$a bash $K/tp8/small-up.sh dry$a; done
for f in $K/pair/read-all.sh $K/p3k/p3k-read.sh $K/p3k/p3k-down.sh $K/tp8/small-read.sh $K/p3k/p3k-stage.sh; do step syntax-$(basename $f) bash -n $f; done
rm -f $K/pair/env/*/env-all-PSR+L.sh
[ -z "$bad" ] && echo "DRYRUN-ALL PASS $(date '+%F %T')" | tee -a $O || echo "DRYRUN-ALL: entries that did not run: $bad" | tee -a $O
