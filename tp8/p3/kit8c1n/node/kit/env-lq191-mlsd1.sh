export CUT=10\,32
export VG16=3
export LXFLAGS=--gpu-headroom-mib\ 1024
export SWX=/home/mikoskinen/gpu/ds41/tp8-s4/kit/swx-merge-lsd1.txt
export G32=3
export STAMP=1
export FXFLAGS=--gpu-headroom-mib\ 1024
export G16=3
export SET_SWITCHES=\{\"stage_short\":\ 1025\,\ \"stage_pick\":\ 1\,\ \"ds41_shexp_lane\":\ 2\,\ \"sched_tail_inner\":\ 1\,\ \"stage_lone\":\ 1\,\ \"draft_occ\":\ 17\,\ \"drafter_mx\":\ 2\,\ \"draft_dcap_n\":\ 108\}
export XFLAGS=--pp-lanes\ 4
export ALLOWDIFF=env\ RADIANCE_WEIGHT_SIDECAR\,image\,option\ --gpu-headroom-mib
export CELLS=vq
export DROP_SWITCHES=exl3_xr
export IMG=radiance-local:ds41-merge-62212e3e
export LINK=verbs
export VG32=3
export IMGID=3e61efe3c500
export PPENV=RADIANCE_PP_STAGE_MS=600000\ RADIANCE_PP_CTXSKIP_LANES=1\ RADIANCE_PP_BG_LANE=2\ RADIANCE_PP_SEG_LAYERS=1\ RADIANCE_PP_SEG_AHEAD=0\ RADIANCE_PP_READY_FIRST=1\ RADIANCE_PP_NODE_IDLE=1\ RADIANCE_AQL_PRELOAD=1\ RADIANCE_PP_WIN_STEPS=3\ RADIANCE_PP_SPAN_SHORT=24576\ RADIANCE_PP_SPAN_TAIL=8192\ RADIANCE_DS41_SPHC=2048\ RADIANCE_DS41_SPHC_X1=1\ RADIANCE_PP_PF_TIMELINE=1\ RADIANCE_PP_STAMPS=/tmp/ppst\ RADIANCE_DS41_WALK_WM=1\ RADIANCE_LOG_STEPS=1\ RADIANCE_PP_MERGE_LINE_S=10\ RADIANCE_PP_LEAD_SEG=2\ RADIANCE_PP_MERGE=8\ RADIANCE_DS41_DSPARK_SHORT=1\,2\ RADIANCE_DRAFT_SHORT_TIERS=24:1\,12:2
