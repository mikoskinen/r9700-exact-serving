# env-po-tp4-pfops.sh (PREFILL round 54, 22.11.2026; QUEUE P52): START PO1 / PO2 = lq232-tp4-pdsplit's one-machine start (gpu02 alone, tp4, 210 W / -50 mV)
# on the MORNING CANDIDATE tag + RADIANCE_DS41_PF_LAYERS=1 RADIANCE_DS41_PF_OPS=1 (rank 0's per-layer / per-op-group card time of each cold prompt:
# 'PF layers ... one process rank 0: prompt of N rows, ops ...' lines, read by kit/pfops.py); no cell of the kit's own (arms-tp4-po.txt), the
# cells by hand (kit/po-hand.sh). PO1: PLACE unset (= the kit's --ngram-placement ram=/ngram, shared tmpfs). PO2: PLACE=ram (a private pinned
# copy, MADV_HUGEPAGE under THP enabled = madvise: QUEUE P51's form; the later flag wins in core/config.cpp's parser).
export IMG=radiance-local:ds41-devpf-1ec868a8
export IMGID=006d36afa07d
export SET_SWITCHES=\{\"stage_short\":\ 1025\,\ \"stage_pick\":\ 1\,\ \"ds41_shexp_lane\":\ 6\,\ \"sched_tail_inner\":\ 1\,\ \"stage_lone\":\ 1\,\ \"drafter_mx\":\ 7\,\ \"ds41_tsk\":\ 2\,\ \"ds41_f32dec\":\ 1\,\ \"ds41_twin\":\ 215\,\ \"exl3_x3d\":\ 2\,\ \"ds41_sphc\":\ 768\,\ \"ds41_sphc_seg\":\ 4\,\ \"ix_lds\":\ 6\,\ \"ds41_wmk\":\ 14\,\ \"ds41_e2\":\ 3\,\ \"exl3_x3d_pf\":\ 1\,\ \"draft_occ\":\ 13\,\ \"draft_dcap\":\ 3\,\ \"draft_dcap_n\":\ 8\,\ \"sched_tail_grid\":\ 512\}
export DROP_SWITCHES=''
export ALLOWDIFF=''
export XFLAGS=--draft-short-from\ 12\ --gpu-headroom-mib\ 1024${PLACE:+\ --ngram-placement\ $PLACE}
export SIDECAR=p30t-i8-twin.rad
export TP4HOLD=1
export PPENV=RADIANCE_AQL_PRELOAD=1\ RADIANCE_DS41_SPHC=768\ RADIANCE_DS41_SPHC_X1=1\ RADIANCE_DS41_SPHC_ATTN=2\ RADIANCE_DS41_SPHC_SEG=4\ RADIANCE_DS41_TWIN=215\ RADIANCE_DS41_WALK_WM=1\ RADIANCE_DS41_DSPARK_AWM=1\ RADIANCE_DS41_DSPARK_DEP=1\ RADIANCE_DS41_DSPARK_MHR=7\ RADIANCE_KV_PLACED=1\ RADIANCE_DS41_TSK=0\ RADIANCE_LOG_STEPS=1\ RADIANCE_DS41_ATTN_SKIP=1\ RADIANCE_DS41_ROPE8=1\ RADIANCE_DS41_DSPARK_WIL=1\ RADIANCE_DS41_GATHER_W=1\ RADIANCE_DS41_DSPARK_FCS=1\ RADIANCE_DS41_DSPARK_SHORT=2\ RADIANCE_DRAFT_HEAD_CUT=1\ RADIANCE_HOME=/opt/radiance/share/radiance-ika:/opt/radiance/share/radiance\ RADIANCE_AQL_IKA=1\ RADIANCE_DS41_DSPARK_HS=0\ RADIANCE_DS41_DSPARK_DPR=0\ RADIANCE_DS41_DSPARK_DPH=0\ RADIANCE_DS41_DSPARK_CNF=1\ RADIANCE_DS41_WALK_GEO=104\ RADIANCE_DS41_PF_LAYERS=1\ RADIANCE_DS41_PF_OPS=1
export STAMP=0
export ARMS=$HOME/gpu/ds41/tp8-s4/kit/arms-tp4-po.txt
export HOLDMIN=5
