# (dev1129 ALL 29.11.: small/kit/env-t8S.sh + ARM Z = the owner's t8Z3 form: coupling off and --num-speculative-tokens 0, the X cells)
# env-t8S.sh (track small 29.11.; sourced ON gpu03 by small-up.sh before the owner's gs-single.sh, never edited there) -- ONE engine --tp 8
# on all 8 gpu03 cards = the owner's t8Z (gs-scaling/env/t8Z.sh: t4Z's settings, PRB off, n-gram on disk, sidecar p30t, RSA off, host
# pool 16 GiB a rank, HB ranks 0-7) on the SMALL image, with:
#   ARM S (default): --draft-coupling on as gs-single's COMMON has it (t8Z2 needed off) -> lever SD's mtp_couple planes at 8 ranks
#   ARM X:           --draft-coupling off (t8Z2's form): the DQR fix alone (the first drafted step, the unfused stage attention)
#   the TP8 switch file = the kit's ov1 run-used file with the six values the TP8 engine does not declare set to 0 (DROP_SWITCHES):
#   ds41_argather (the fused gather + all-reduce is world == 4), ds41_moe1 (lever P not declared here; t4Z refused it too), draft_lend
#   (no drafter slab to lend: t4Z too), ds41_sphc / ds41_sphc_seg / ds41_sphc_attn (the SP route's rows collectives are four-rank)
#   the card check (rule B: deterministic + batch-invariant vs its own TP8 reference): REFA1 = this run's own a1 (gs:a1 compares with
#   itself), then a1b after the load, loadid32 (the probes beside 32 streams), and the same under fn4 draft_sample 1 (SD's 8-rank step
#   issued; temperature 0 drafts W1's token, so IDENTICAL by construction)
. $HOME/gpu/ds41/gs-scaling/env/t8Z.sh
IMG=$SMALL_IMG; IMGID=$(docker image inspect -f '{{.Id}}' $IMG 2>/dev/null | cut -c8-19)
DROP_SWITCHES=ds41_argather,ds41_moe1,draft_lend,ds41_sphc,ds41_sphc_seg,ds41_sphc_attn
[ "${SMALL_ARM:-S}" = X ] || [ "${SMALL_ARM:-S}" = Z ] && LXFLAGS="$LXFLAGS --draft-coupling off"
[ "${SMALL_ARM:-S}" = Z ] && { NSPECX=0; export NSPECX; }
# TAKE=1 (plugin 715c06b5): RADIANCE_DS41_FN4_TAKE_UNDECLARED=1 instead of the drop list -- the ov1 file and gs-cells' kept / dr sets
# POST whole (the five plugin values taken, the issue the declare's); draft_lend is the core's refusal and stays dropped
if [ "${SMALL_TAKE:-0}" = 1 ]; then ENVSET="$ENVSET RADIANCE_DS41_FN4_TAKE_UNDECLARED=1"; DROP_SWITCHES=draft_lend; fi
REFA1=$HOME/gpu/ds41/exl3-test/runs/xdsm/tp8loop/$SMALL_NAME/id/a1.jsonl
if [ "${SMALL_ARM:-S}" != S ]; then DEFC='gs:a1 c1:1:g1 c8:2:b1 c32:1:u1 loadid32:l32 gs:a1b idle:5 cold16000:U1 idle:5 cold130000:U1'
else DEFC='gs:a1 c1:1:g1 c8:2:b1 c32:1:u1 loadid32:l32 gs:a1b sw:ds1:{"draft_sample":1} gs:a1s loadid32:l32s sw:ds0:{"draft_sample":0} idle:5 cold16000:U1 idle:5 cold130000:U1'; fi
CELLS_LIST=${SMALL_CELLS:-$DEFC}
export IMG IMGID DROP_SWITCHES LXFLAGS REFA1 CELLS_LIST ENVSET
