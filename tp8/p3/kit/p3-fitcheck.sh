#!/bin/bash
# p3-fitcheck.sh TAG LAYERS [K=V ...] (P3 build 26.11.2026; FROM THE WORKSTATION, cards needed: four gpu03 cards, BUSES) -- does a TP4
# group of these layers hold every expert at --max-model-len 1048576, --host-pool-mib 0? One container on gpu03 on START 34's image
# (radiance-local:ds41-vram-m1xo2: no chain needed) in the plugin's strict layer mode (RADIANCE_DS41_LAYERS=LAYERS, _MODE=strict:
# this node's part only, declare + load + the VRAM budget; its steps refuse), stage 2's env (p3-env.py: VEF unset), the K=V edits
# (e.g. RADIANCE_DS41_TWIN=0). It reads the start's budget lines (experts at budget, pools, 'fits in no tier') and stops the
# container (it never serves). Env: BUSES (four BB:DD, required), IMG (radiance-local:ds41-vram-m1xo2), H (gpu03).
set -u
TAG=${1:?TAG}; LAYERS=${2:?LAYERS e.g. 13:21,29:36}; shift 2
: ${BUSES:?BUSES}
K=$(cd "$(dirname "$0")" && pwd); H=${H:-gpu03}; IMG=${IMG:-radiance-local:ds41-vram-m1xo2}
L=$K/runs/fit-$TAG; mkdir -p $L
python3 $K/p3-env.py $L/env > /dev/null
cp $L/env/stage2.env $L/fit.env
sed -i '/^RADIANCE_DS41_LAYERS/d' $L/fit.env
echo "RADIANCE_DS41_LAYERS=$LAYERS" >> $L/fit.env; echo "RADIANCE_DS41_LAYERS_MODE=strict" >> $L/fit.env
for kv in "$@"; do k=${kv%%=*}; sed -i "/^$k=/d" $L/fit.env; echo "$kv" >> $L/fit.env; done
R=gpu/ds41/tp8/p3runs/fit-$TAG
ssh -n $H "mkdir -p $R/cfg" && scp -q $L/fit.env $H:$R/ && scp -q $K/ref34-run/m16-forms.txt $H:$R/cfg/
ssh -n $H "set -u; [ -n \"\$(docker ps -q)\" ] && { echo 'REFUSED: a container runs on $H'; exit 1; }
  U=''; for b in $BUSES; do u=\$(cat /sys/bus/pci/devices/0000:\$b.0/unique_id); U=\"\$U\${U:+,}GPU-\$u\"; done
  docker run -d --name p3-fit --init --network none --device /dev/kfd --device /dev/dri \
    --group-add \$(getent group render | cut -d: -f3) --group-add \$(getent group video | cut -d: -f3) --security-opt seccomp=unconfined \
    --ulimit memlock=-1:-1 --user \$(id -u):\$(id -g) -v \$HOME/models/ds41-mx4:/models:ro -v \$HOME/$R/cfg:/cfg:ro \
    --env-file \$HOME/$R/fit.env -e ROCR_VISIBLE_DEVICES=\$U -e RADIANCE_IMAGE_ID=fitcheck $IMG \
    --model /models/deepseek-v4.1-flash-1017-mxfp4-official.rad --mm-max-patches 0 --tp 4 --tp-wire exact --placement expert_tiered \
    --host-pool-mib 0 --ngram-placement ram --max-num-seqs 32 --max-model-len 1048576 --max-num-batched-tokens 4160 --kv-cache-dtype bf16 \
    --checkpoint-interval 2048 --num-speculative-tokens 5 --prefix-cache-mib 86016 --checkpoint-slots 512 --prefill-span 2 \
    --prefill-interleave 8 --gpu-headroom-mib 256 --host 127.0.0.1 --port 8099 > /dev/null
  for i in \$(seq 180); do sleep 10; docker logs p3-fit 2>&1 | grep -qE 'listening on|fits in no tier|startup stopped' && break; done
  docker logs p3-fit 2>&1 | grep -E 'layer ranges RADIANCE_DS41_LAYERS|^ +experts +[0-9.]+ GiB|^ +kv cache +[0-9.]+|elastic|static weights|activation arena|host_pool|fits in no tier|startup stopped|^E ' | cut -c1-400
  docker stop -t 30 p3-fit > /dev/null; docker rm p3-fit > /dev/null" 2>&1 | tee $L/fit.txt
