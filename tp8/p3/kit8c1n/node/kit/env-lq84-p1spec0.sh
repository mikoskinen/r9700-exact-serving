export CUT=0\,20
export NOC16=1
export NSPEC=0
export SKIPA1=1
export NOCOLD=1
export SET_SWITCHES=\{\"stage_short\":\ 1025\,\ \"stage_pick\":\ 1\,\ \"ds41_shexp_lane\":\ 2\,\ \"sched_tail_inner\":\ 1\,\ \"stage_lone\":\ 1\}
export XFLAGS=--pp-lanes\ 2\ --profile-ops\ --draft-coupling\ off\ --expert-stats\ /tmp/xs.json
export ALLOWDIFF=env\ RADIANCE_WEIGHT_SIDECAR\,image
export CELLS=vq
export DROP_SWITCHES=exl3_xr
export IMG=radiance-local:ds41-dev-cd39e4aa
export LINK=verbs
export IMGID=eb0cfd2895be
export PPENV=RADIANCE_PP_STAGE_MS=600000\ RADIANCE_PP_FOLLOWER_EMBED=1\ RADIANCE_PP_CTXSKIP_LANES=1\ RADIANCE_PP_NODE_IDLE=1\ RADIANCE_PROFILE_EVERY=8\ RADIANCE_PP_XSTATS=1
