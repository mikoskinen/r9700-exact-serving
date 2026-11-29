export CUT=0\,20
export SWX=/home/mikoskinen/gpu/ds41/tp8-s4/kit/swx-f22.txt
export SKIPA1=0
export NOCOLD=1
export SET_SWITCHES=\{\"stage_short\":\ 1025\,\ \"stage_pick\":\ 1\,\ \"ds41_shexp_lane\":\ 2\,\ \"sched_tail_inner\":\ 1\,\ \"stage_lone\":\ 1\}
export XFLAGS=--pp-lanes\ 4
export ALLOWDIFF=env\ RADIANCE_WEIGHT_SIDECAR\,image
export CELLS=vq
export DROP_SWITCHES=exl3_xr
export IMG=radiance-local:ds41-dev-1773892f
export LINK=verbs
export IMGID=6df284495eef
export PPENV=RADIANCE_PP_STAGE_MS=600000\ RADIANCE_PP_FOLLOWER_EMBED=1\ RADIANCE_PP_CTXSKIP_LANES=1\ RADIANCE_PP_BG_LANE=2\ RADIANCE_PP_SEG_LAYERS=1\ RADIANCE_PP_SEG_AHEAD=0\ RADIANCE_PP_READY_FIRST=1\ RADIANCE_PP_NODE_IDLE=1
