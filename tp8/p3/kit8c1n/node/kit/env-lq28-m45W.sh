export CUT=10\,32
export SWX=/home/mikoskinen/gpu/ds41/tp8-s4/kit/swx-w1032m.txt
export SET_SWITCHES=\{\"stage_short\":\ 1025\,\ \"stage_pick\":\ 1\,\ \"ds41_shexp_lane\":\ 2\,\ \"sched_tail_inner\":\ 1\,\ \"stage_lone\":\ 1\,\ \"sched_mixed_tok\":\ 576\}
export XFLAGS=--pp-lanes\ 2
export ALLOWDIFF=env\ RADIANCE_WEIGHT_SIDECAR\,image
export CELLS=vq
export DROP_SWITCHES=exl3_xr
export IMG=radiance-local:ds41-devpf-a4f328a3
export LINK=verbs
export IMGID=000ab5dbdf32
export PPENV=RADIANCE_PP_KV_CHECK=64\ RADIANCE_PP_STAGE_MS=600000\ RADIANCE_PP_WIN_STEPS=3\ RADIANCE_PP_SPAN=0\ RADIANCE_PP_CTXSKIP_LANES=1\ RADIANCE_PP_LEND_MIXED=1\ RADIANCE_PP_SEG_LAYERS=2\ RADIANCE_PP_READY_FIRST=1
