export CUT=10\,32
export SWX=/home/mikoskinen/gpu/ds41/tp8-s4/kit/swx-deep.txt
export SET_SWITCHES=\{\"stage_short\":\ 1025\,\ \"stage_pick\":\ 1\,\ \"ds41_shexp_lane\":\ 2\,\ \"sched_tail_inner\":\ 1\,\ \"stage_lone\":\ 1\}
export XFLAGS=--pp-lanes\ 2
export ALLOWDIFF=env\ RADIANCE_WEIGHT_SIDECAR\,image
export CELLS=vq
export DROP_SWITCHES=exl3_xr
export IMG=radiance-local:ds41-devpf-8189d7c7
export LINK=verbs
export IMGID=edaaa65a39bf
export PPENV=RADIANCE_PP_KV_CHECK=64\ RADIANCE_PP_STAGE_MS=600000\ RADIANCE_PP_WIN_STEPS=3\ RADIANCE_PP_SPAN_SHORT=24576\ RADIANCE_PP_SPAN_TAIL=8192\ RADIANCE_PP_PF_TIMELINE=1\ RADIANCE_PP_NODE_IDLE=1\ RADIANCE_DS41_PIPE2=1\ RADIANCE_DS41_PIPE2_ATTN=1\ RADIANCE_DS41_PIPE2_TBO=4
