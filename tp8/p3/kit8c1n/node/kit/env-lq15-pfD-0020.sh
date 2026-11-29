export CUT=0\,20
export SET_SWITCHES=\{\"stage_short\":\ 1025\,\ \"stage_pick\":\ 1\,\ \"ds41_shexp_lane\":\ 2\,\ \"sched_tail_inner\":\ 1\,\ \"stage_lone\":\ 1\}
export XFLAGS=--pp-lanes\ 2
export ALLOWDIFF=env\ RADIANCE_WEIGHT_SIDECAR\,image
export CELLS=vq
export DROP_SWITCHES=exl3_xr
export IMG=radiance-local:ds41-devpf-e3e91740
export LINK=verbs
export IMGID=6b22b92f152b
export PPENV=RADIANCE_PP_STAGE_MS=600000\ RADIANCE_PP_FOLLOWER_EMBED=1\ RADIANCE_PP_TAIL_AHEAD=1\ RADIANCE_PP_CTXSKIP_LANES=1
