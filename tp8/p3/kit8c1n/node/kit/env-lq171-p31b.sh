export CUT=10\,32
export NOC16=1
export LXFLAGS=--draft-short-from\ 12\ --gpu-headroom-mib\ 1024
export SWX=/home/mikoskinen/gpu/ds41/tp8-s4/kit/swx-p31b.txt
export FXFLAGS=--gpu-headroom-mib\ 1024
export NOCOLD=1
export SET_SWITCHES=\{\"stage_short\":\ 1025\,\ \"stage_pick\":\ 1\,\ \"ds41_shexp_lane\":\ 2\,\ \"sched_tail_inner\":\ 1\,\ \"stage_lone\":\ 1\,\ \"draft_occ\":\ 17\,\ \"drafter_mx\":\ 2\,\ \"draft_dcap_n\":\ 108\}
export XFLAGS=--pp-lanes\ 4
export ALLOWDIFF=env\ RADIANCE_WEIGHT_SIDECAR\,image\,option\ --gpu-headroom-mib
export CELLS=vq
export DROP_SWITCHES=exl3_xr
export NOC32=1
export IMG=radiance-local:ds41-devpf-42bd3854
export LINK=verbs
export IMGID=b54abb28fa88
export PPENV=RADIANCE_PP_STAGE_MS=600000\ RADIANCE_PP_CTXSKIP_LANES=1\ RADIANCE_PP_BG_LANE=2\ RADIANCE_PP_SEG_LAYERS=1\ RADIANCE_PP_SEG_AHEAD=0\ RADIANCE_PP_READY_FIRST=1\ RADIANCE_PP_NODE_IDLE=1\ RADIANCE_AQL_PRELOAD=2\ RADIANCE_AQL_MEMSET_OWNQ=1\ RADIANCE_PP_WIN_STEPS=3\ RADIANCE_PP_SPAN_SHORT=24576\ RADIANCE_PP_SPAN_TAIL=8192\ RADIANCE_DS41_SPHC=1024\ RADIANCE_DS41_SPHC_ATTN=1\ RADIANCE_DS41_SPHC_SEG=4\ RADIANCE_DS41_SPHC_X1=1\ RADIANCE_PP_PF_TIMELINE=1\ RADIANCE_DS41_WALK_WM=1\ RADIANCE_SLOW_ISSUE_MS=2\ RADIANCE_DS41_DSPARK_SHORT=2
