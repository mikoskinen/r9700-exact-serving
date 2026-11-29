# env-hero1125-tp4-rel.sh (DECODE round 108, 25.11. 16:05; COORD 14:05 (1)): the ONE-NODE (tp4) form of the release line for the
# README's DeepSeek 4x R9700 cells at stock 300 W. = the release agent's env-hero1125-tp4.sh (07:13, lq282-one's kit form, never run) with
#   IMG  -> the PUBLISHED pair image (the README's DeepSeek image; on both nodes as f790acaff5f0)
#   SET_SWITCHES -> release-1125/rel61-sw.json (= the release start set: ms59i + the x1p set) minus the pair-only switches
#                   (pp_rband, pp_send_ash, sched_lane_room, pp_seg_set, pp_snap_head, pp_wait_steal, pp_bg_restore, pp_long_bg, pp_lead_seg)
#                   -> ix_lds 14 (the served MXFP4-key score form; the 07:13 file had 6 = bf16 keys) + pc_keep 17 / sched_bi_srpt 20000 /
#                   pc_unrest 3 / tape_cap 256 / pc_entry 16 (PCE: takes effect at a /reset_prefix_cache; the kit's cells reset per block)
#   PPENV + the release env that applies on one node: IDXKEY mxfp4 (lossless keys), STEP_NULL_BT (NBT), KVRAM (latent host-backed,
#                   slot share 50 %), SCHED_ADMIT_GATE 61 (scheduler.cpp), PREFIX_EXACT 5, DRAFT_CTXSKIP_SLOTS 32 (CSR; the published
#                   one-machine env says 129), DRAFT_COLD (DCH), PC_MISS / PC_WALK_SKIP / LOG_STEP_HOST 250 (the published leader env's)
#   LEFT OUT (pair only): RADIANCE_PP_* (BG_ROWS, LANE_ROWS, WIN_STEPS, ...), RADIANCE_SCHED_SRB_SEAT (engine_lanes.cpp only), --pp-* flags.
# FALLBACK if the start refuses KVRAM (never run on one node on cards; host: pp_e2e 'KVRAM one process' = plain tokens): drop
# RADIANCE_KVRAM=1 from PPENV (the rest unchanged).
export IMG=ghcr.io/mikoskinen/r9700-exact-serving:deepseek-tp8-6b0bda62
export IMGID=f790acaff5f0
export SET_SWITCHES='{"stage_short": 1025, "stage_pick": 1, "ds41_shexp_lane": 6, "sched_tail_inner": 1, "stage_lone": 1, "draft_occ": 17, "drafter_mx": 7, "draft_dcap_n": 308, "draft_cost_age": 256, "sched_tail_grid": 256, "ds41_tsk": 3, "ds41_f32dec": 13, "ds41_twin": 215, "draft_head_cut": 1, "exl3_x3d": 5, "ds41_sphc": 768, "ds41_sphc_seg": 4, "ix_lds": 14, "ds41_wmk": 19, "ds41_e2": 3, "exl3_x3d_pf": 1, "dspark_mhr": 460543, "aql_hdp": 1, "ds41_sphc_attn": 3, "ds41_csplit": 1, "exl3_x6w": 4, "dspark_conf": 122006330, "draft_short_blk": 3, "ds41_mix_wv": 3000, "sched_pub_inc": 1, "idx_split": 18449, "drafter_bf": 120, "pc_keep": 17, "sched_bi_srpt": 20000, "pc_unrest": 3, "tape_cap": 256, "pc_entry": 16}'
export DROP_SWITCHES=exl3_xr
export ALLOWDIFF=''
export XFLAGS='--draft-short-from 12 --gpu-headroom-mib 1024'
export SIDECAR=p30t-i8-w8s.rad
export TP4HOLD=1
export CELLS=ms
export MSREP=2
export CAPW=300
export VOFF=0
export NOFANCHK=1
export STAMP=0
export PPENV='RADIANCE_AQL_PRELOAD=1 RADIANCE_DS41_SPHC=768 RADIANCE_DS41_SPHC_X1=1 RADIANCE_DS41_SPHC_SEG=4 RADIANCE_DS41_TWIN=215 RADIANCE_DS41_WALK_WM=1 RADIANCE_DS41_DSPARK_AWM=1 RADIANCE_DS41_DSPARK_DEP=1 RADIANCE_DS41_DSPARK_MHR=7 RADIANCE_KV_PLACED=1 RADIANCE_DS41_TSK=0 RADIANCE_LOG_STEPS=1 RADIANCE_DS41_ATTN_SKIP=1 RADIANCE_DS41_ROPE8=1 RADIANCE_DS41_DSPARK_WIL=1 RADIANCE_DS41_GATHER_W=1 RADIANCE_DS41_DSPARK_FCS=1 RADIANCE_DS41_SPHC_ATTN=3 RADIANCE_DS41_CAND_SPLIT=1 RADIANCE_DS41_Q6IL=1 RADIANCE_DS41_Q8IL=1 RADIANCE_DS41_Q5IL=1 RADIANCE_DS41_DSPARK_RF=1 RADIANCE_AQL_HDP_FLUSH=1 RADIANCE_SCHED_PREEMPT_REPLAY=1 RADIANCE_DS41_AR_PCN=1 RADIANCE_DS41_AR_PCN_BI=1 RADIANCE_DS41_GSE=0 RADIANCE_DS41_DSPARK_DSF=0 RADIANCE_DS41_DSPARK_DPR=0 RADIANCE_DS41_DSPARK_DPH=0 RADIANCE_DS41_DSPARK_DQR=0 RADIANCE_DS41_DSPARK_DKP=0 RADIANCE_DS41_DSPARK_EMG=0 RADIANCE_DS41_DSPARK_SHORT=2,3 RADIANCE_DRAFT_HEAD_CUT=1 RADIANCE_SCHED_PUB_PROMPT=2 RADIANCE_SCHED_PUB_HOLD_MS=3000 RADIANCE_PREFIX_RESET_TRIM=1 RADIANCE_DS41_DSPARK_W1P=0 RADIANCE_DS41_DSPARK_CWK=0 RADIANCE_DS41_DSPARK_PWO=0 RADIANCE_DS41_DSPARK_DKF=1 RADIANCE_DS41_WALK_W8=0 RADIANCE_DS41_DSPARK_ARF=2 RADIANCE_DS41_DSPARK_ARF_NB=8 RADIANCE_DS41_DSPARK_ARF_NT=256 RADIANCE_DS41_IDXKEY=mxfp4 RADIANCE_STEP_NULL_BT=1 RADIANCE_KVRAM=1 RADIANCE_SCHED_ADMIT_GATE=61 RADIANCE_PREFIX_EXACT=5 RADIANCE_DRAFT_CTXSKIP_SLOTS=32 RADIANCE_DRAFT_COLD=/opt/radiance/share/radiance/dch/xstats-dsp16-1116.json RADIANCE_PC_MISS=1 RADIANCE_PC_WALK_SKIP=1 RADIANCE_LOG_STEP_HOST=250'
