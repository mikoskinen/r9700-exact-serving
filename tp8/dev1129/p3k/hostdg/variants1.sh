#!/bin/bash
cd /home/mikoskinen/gpu/ds41/tp8/dev1129/p3k/hostdg
S=0-6+35-39/7-13+21-27/14-20+28-34
export FLAGS=--debug-accept-reference-kernels WAIT=500 MEM=10g
LANES=4 ./hostbud-p3k.sh v4l $S ALL=RADIANCE_PP_BG_LANE=1 > /dev/null 2>&1
./hostbud-p3k.sh vrsa $S 1=RADIANCE_DS41_RSA=0 2=RADIANCE_DS41_RSA=0 > /dev/null 2>&1
./hostbud-p3k.sh vkv8 $S ALL=RADIANCE_KV_TOKENS=8388608 > /dev/null 2>&1
./hostbud-p3k.sh vkr2 $S ALL=RADIANCE_KVRAM_SLOT_TOKENS=2097152 > /dev/null 2>&1
./hostbud-p3k.sh vbt5 $S ALL=RADIANCE_STEP_BT_TOKENS=524288 > /dev/null 2>&1
python3 budget-p3k.py p3a v4l vrsa vkv8 vkr2 vbt5 > variants1.md
