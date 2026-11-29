#!/bin/bash
# exread.sh RUN: the exactness arm's texts + budget lines (leader / follower experts, PRB enter units) + a1
RUN=${1:?RUN}; R=gpu/ds41/exl3-test/runs/xdsm/tp8loop
ssh -n gpu02 "cd $R/$RUN && md5sum cold/*.txt | cut -c1-8,33- | sed 's#cold/cold-##'; grep -E 'QCELL identity' run.log | cut -c21-120; zcat engine-deepseek-p1.log.gz 2>/dev/null | grep -m2 -E '^.{31}  +experts .*of it' | cut -c32-90; zcat engine-deepseek-p1.log.gz 2>/dev/null | grep -m1 -oE 'lever PRB: ENTER[^;]*units of layers < [0-9]+ copied in over all ranks \([0-9.]+ GiB\)'"
ssh -n gpu03 "cd $R/$RUN-f && zcat engine-deepseek-fol-p1.log.gz 2>/dev/null | grep -m2 -E '^.{31}  +experts .*of it' | cut -c32-90; zcat engine-deepseek-fol-p1.log.gz 2>/dev/null | grep -m1 -oE 'lever PRB: ENTER[^;]*\([0-9.]+ GiB\)' | cut -c1-200"
