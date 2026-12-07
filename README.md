# DeepSeek V4.1 Flash (EXL3 and MXFP4) and Qwen Flash-Next (EXL3) on AMD Radeon AI PRO R9700

This repository is written for AI coding agents more than for people. Hand it to your agent when you
set up or tune a similar system.

Update 7.12.2026: the DeepSeek V4.1 Flash MXFP4 section below has the results and run commands of the image
`deepseek-tp8-9787eb57`.

The code and the settings are optimised for Claude Code style use: long conversations, coding agents
and repeated tool use.

This repository documents how two large mixture-of-experts models run locally in EXL3 and MXFP4 formats on four
AMD Radeon AI PRO R9700 cards as the backend for Claude Code. A prompt gets byte-identical output
whether it runs alone or beside other requests. The notes are written for people who run large MoE
models on AMD GPUs or EPYC hosts or tune a multi-GPU PCIe box, and for anyone who needs reproducible
output from a coding agent.

- **Models**
  - DeepSeek V4.1 Flash, EXL3 2.25 bits per weight: [mikoskinen/DeepSeek-V4.1-Flash-1017-exl3-2.25bpw-rad](https://huggingface.co/mikoskinen/DeepSeek-V4.1-Flash-1017-exl3-2.25bpw-rad)
  - DeepSeek V4.1 Flash, MXFP4: the routed experts of the official release
    ([deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)) as it ships them,
    with the other weights of the EXL3 2.25 container
  - Qwen Flash-Next, EXL3 4.05 bits per weight: [Dyluhn/qwen3.8-flash-next-exl3](https://huggingface.co/Dyluhn/qwen3.8-flash-next-exl3)
- **Hardware and software**
  - One node: 4x AMD Radeon AI PRO R9700 (RDNA4, 32 GB each) on PCIe 4.0 x16, one card per CPU root
    complex, an AMD EPYC 7302P (Rome) on an ASRock Rack ROMED8-2T board, 512 GB of RAM (8 x 64 GB)
  - Qwen Flash-Next runs on one node (4x R9700)
  - DeepSeek V4.1 Flash runs on one node (4x R9700) or on two such nodes (8x R9700) joined by an RDMA link, a
    ConnectX-6 card in each node
  - A C++/HIP fork of [radiance](https://codeberg.org/StillDeadcode/radiance) with the
    [radiance-exl3](https://github.com/Dyluhn/radiance-exl3) plugin, tensor parallel over the four cards
  - A LiteLLM proxy between Claude Code and the engine

## Results

Decode and prefill:

| Measure | Qwen Flash-Next, 4x R9700 * | DeepSeek V4.1 Flash, 8x R9700 (2 nodes) |
|---|---|---|
| 1 request | 295 tok/s | 114 prose / 233 code tok/s |
| 4 requests | 656 tok/s | 482 tok/s |
| 8 requests | 919 tok/s | 619 tok/s |
| 16 requests | 1,222 tok/s | 871 tok/s |
| 24 requests | 1,360 tok/s | 935 tok/s |
| 32 requests | 1,467 tok/s | 998 tok/s |
| Prefill 16k | 10,530 tok/s | 13,258 tok/s |
| Prefill 64k | 10,633 tok/s | 16,964 tok/s |
| Prefill 128k | 10,615 tok/s | 17,532 tok/s |

AgentX, 32 sessions:

| Measure | Qwen Flash-Next, 4x R9700 | DeepSeek V4.1 Flash, 8x R9700 (2 nodes) |
|---|---|---|
| Requests in 20 minutes | 905 | 833 |
| Output, all requests | 457.4 tok/s | 490.2 tok/s |
| Output speed of a request, p50 | 22.72 tok/s | 24.59 tok/s |
| Time to first token p50 / p90 | 0.65 / 3.40 s | 0.83 / 3.46 s |
| Time between output tokens p50 | 44.0 ms | 40.7 ms |
| Prompt tokens read from the prefix cache | 94.36 % | 94.23 % |
| Prompt / output tokens a request, mean | 82,949 / 622 | 100,750 / 724 |
| KV cache | 7,077,888 tokens | 20,502,774 tokens |

DeepSeek V4.1 Flash MXFP4, 8x R9700 (2 nodes): 16 requests decode at 549 tok/s together. The cold prefill
of one new prompt in tokens a second, with 0, 1, 2 or 4 other requests decoding beside it:

| Prompt tokens | 0 decoding | 1 decoding | 2 decoding | 4 decoding |
|---|---|---|---|---|
| 14,257 / 14,356 | 9,908 | 7,919 | 8,048 | 6,671 |
| 57,075 / 57,113 | 17,639 | 14,926 | 12,192 | 11,345 |
| 115,962 / 115,996 | 19,649 | 16,733 | 16,621 | 14,516 |

Each cell is the mean of two runs, one with each prompt.

DeepSeek V4.1 Flash MXFP4 AgentX:

| Measure | 32 sessions, 20 minutes | 4 sessions, 10 minutes |
|---|---|---|
| Requests | 634 | 85 |
| Output, all requests | 350.7 tok/s | 104.6 tok/s |
| Output speed of a request, p50 | 18.3 tok/s | 83.8 tok/s |
| Time to first token p50 / p90 | 1.29 / 4.93 s | 1.04 / 1.85 s |
| Time between output tokens p50 | 54.7 ms | 11.9 ms |
| Prompt tokens read from the prefix cache | 95.1 % | 97.4 % |
| Prompt / output tokens a request, mean | 107,334 / 680 | 139,590 / 764 |
| KV cache | 27,892,736 tokens | 27,892,736 tokens |

The AgentX runs of the first AgentX table use forced acceptance: the server sets the draft acceptance to the
AgentX curve. The MXFP4 AgentX runs, the served forms and the decode rows use the drafter's own acceptance.

At the start of the served MXFP4 form, the 20 greedy answers of the identity check are byte-identical to two
stored reference runs, and 24 prompts give the same answer at every batch size from 1 to 32 at which they run.
The source files and the commands of the MXFP4 tables are in [results/deepseek-tp8-mxfp4/](results/deepseek-tp8-mxfp4/).

## Run

These commands are tuned for 32 concurrent Claude Code sessions: up to 262,144 tokens of context a
session on Qwen Flash-Next and up to 1,048,576 on DeepSeek V4.1 Flash.

```bash
git clone https://github.com/mikoskinen/r9700-exact-serving.git
cd r9700-exact-serving
```

### Qwen Flash-Next, 4x R9700

```bash
docker run -d --name qwen --init --network host \
  --device /dev/kfd --device /dev/dri \
  --group-add $(getent group render | cut -d: -f3) --group-add $(getent group video | cut -d: -f3) \
  --security-opt seccomp=unconfined --ulimit memlock=-1 --user $(id -u):$(id -g) \
  -v ~/models/flashnext-exl3:/models:ro \
  ghcr.io/mikoskinen/r9700-exact-serving:qwen-7d70dccc \
  --model /models/qwen3.8-flash-next-exl3.rad --served-model-name qwen3.8-flash-next \
  --host 127.0.0.1 --port 8090 --tp 4 --tp-wire exact --tp-wire-min-kb 128 \
  --max-num-seqs 32 --max-model-len 262144 --max-num-batched-tokens 4096 \
  --prefill-span 2 --prefill-interleave 0 --prefix-resume exact \
  --placement all_vram --gpu-headroom-mib 108 --kv-cache-dtype fp8 --ngram-placement ram \
  --prefix-cache-mib 61440 --prefix-cache-ttl 28800 --checkpoint-slots 1024 --checkpoint-policy keep-all \
  --num-speculative-tokens 4 --reasoning-effort medium --reasoning-effort-map high=xhigh \
  --thinking-token-budget 16000 --default-max-tokens 32768 \
  --keep-alive-timeout 1800 --vision-tower-placement ram --kv-resident 32768
```

\* With everything in VRAM (prefill about 10 to 20 % faster, room for fewer long sessions):

```bash
docker run -d --name qwen --init --network host \
  --device /dev/kfd --device /dev/dri \
  --group-add $(getent group render | cut -d: -f3) --group-add $(getent group video | cut -d: -f3) \
  --security-opt seccomp=unconfined --ulimit memlock=-1 --user $(id -u):$(id -g) \
  -v ~/models/flashnext-exl3:/models:ro --env-file run/qwen/qwen.env \
  -e RADIANCE_IMAGE_DEFAULTS=/opt/radiance/share/radiance/bench/defaults.env \
  -e RADIANCE_IMAGE_SWITCHES=/opt/radiance/share/radiance/bench/switches.json \
  ghcr.io/mikoskinen/r9700-exact-serving:qwen-7d70dccc \
  --model /models/qwen3.8-flash-next-exl3.rad --served-model-name qwen3.8-flash-next \
  --host 127.0.0.1 --port 8090 --tp 4 --tp-wire exact --tp-wire-min-kb 128 \
  --max-num-seqs 32 --max-model-len 262144 --max-num-batched-tokens 8192 \
  --prefill-span 4 --prefill-interleave 0 --prefix-resume exact \
  --placement all_vram --gpu-headroom-mib 108 --kv-cache-dtype fp8 --ngram-placement ram \
  --prefix-cache-mib 61440 --prefix-cache-ttl 28800 --checkpoint-slots 512 --checkpoint-policy keep-all \
  --num-speculative-tokens 4 --reasoning-effort medium --reasoning-effort-map high=xhigh \
  --thinking-token-budget 16000 --default-max-tokens 32768
```

### DeepSeek V4.1 Flash, 8x R9700 (2 nodes)

Once on each node:

```bash
export MODEL_DIR=~/models/ds41-exl3 LEADER_IP=LEADER_RDMA_ADDRESS FOLLOWER_IP=FOLLOWER_RDMA_ADDRESS
run/deepseek-tp8/mk-twin-sidecar.sh
run/deepseek-tp8/mk-w8s-sidecar.sh
```

Follower:

```bash
mkdir -p /dev/shm/ds41ng
docker run -d --name deepseek-fol --init --network host \
  --device /dev/kfd --device /dev/dri --device /dev/infiniband \
  --group-add $(getent group render | cut -d: -f3) --group-add $(getent group video | cut -d: -f3) \
  --security-opt seccomp=unconfined --ulimit memlock=-1:-1 --user $(id -u):$(id -g) \
  -v "$MODEL_DIR":/models:ro -v /dev/shm/ds41ng:/ngram -v "$PWD/run/deepseek":/cfg:ro \
  --env-file run/deepseek-tp8/claude-code.env --env-file run/deepseek-tp8/claude-code-follower.env \
  -e ROCR_VISIBLE_DEVICES=0,1,2,3 \
  ghcr.io/mikoskinen/r9700-exact-serving:deepseek-tp8-6b0bda62 \
  --model /models/deepseek-v4.1-flash-1017-exl3-2.25bpw.rad --mm-max-patches 0 \
  --served-model-name deepseek-v4.1-flash --tp 4 --tp-wire exact \
  --placement expert_tiered --host-pool-mib 0 --ngram-placement ram=/ngram \
  --max-num-seqs 32 --max-model-len 1048576 --max-num-batched-tokens 4160 \
  --kv-cache-dtype bf16 --checkpoint-interval 2048 --num-speculative-tokens 5 \
  --prefix-cache-mib 86016 --prefix-cache-ttl 28800 --checkpoint-slots 512 --checkpoint-policy keep-all \
  --prefill-span 2 --prefill-interleave 8 --live --draft-window adaptive --draft-coupling on \
  --gpu-headroom-mib 256 --pp-lanes 4 --host 127.0.0.1 --port 8091 --keep-alive-timeout 1800 \
  --pp-nodes 2 --pp-cut 10,32 --pp-peer "$LEADER_IP":29517 --node-link verbs --pp-rank 1
```

Leader:

```bash
mkdir -p /dev/shm/ds41ng
docker run -d --name deepseek --init --network host \
  --device /dev/kfd --device /dev/dri --device /dev/infiniband \
  --group-add $(getent group render | cut -d: -f3) --group-add $(getent group video | cut -d: -f3) \
  --security-opt seccomp=unconfined --ulimit memlock=-1:-1 --user $(id -u):$(id -g) \
  -v "$MODEL_DIR":/models:ro -v /dev/shm/ds41ng:/ngram -v "$PWD/run/deepseek":/cfg:ro \
  --env-file run/deepseek-tp8/claude-code.env --env-file run/deepseek-tp8/claude-code-leader.env \
  -e ROCR_VISIBLE_DEVICES=0,1,2,3 \
  ghcr.io/mikoskinen/r9700-exact-serving:deepseek-tp8-6b0bda62 \
  --model /models/deepseek-v4.1-flash-1017-exl3-2.25bpw.rad --mm-max-patches 0 \
  --served-model-name deepseek-v4.1-flash --tp 4 --tp-wire exact \
  --placement expert_tiered --host-pool-mib 0 --ngram-placement ram=/ngram \
  --max-num-seqs 32 --max-model-len 1048576 --max-num-batched-tokens 4160 \
  --kv-cache-dtype bf16 --checkpoint-interval 2048 --num-speculative-tokens 5 \
  --prefix-cache-mib 86016 --prefix-cache-ttl 28800 --checkpoint-slots 512 --checkpoint-policy keep-all \
  --prefill-span 2 --prefill-interleave 8 --live --draft-window adaptive --draft-coupling on \
  --gpu-headroom-mib 256 --pp-lanes 4 --host 127.0.0.1 --port 8090 --keep-alive-timeout 1800 \
  --pp-nodes 2 --pp-cut 10,32 --pp-peer "$FOLLOWER_IP":29517 --node-link verbs --pp-rank 0 \
  --draft-short-from 12
run/switches.sh run/deepseek-tp8/claude-code-switches.json
curl -s -X POST http://127.0.0.1:8090/reset_prefix_cache
```

### DeepSeek V4.1 Flash MXFP4, 8x R9700 (2 nodes)

Each node's `MODEL_DIR` contains the model file `deepseek-v4.1-flash-1017-mxfp4-official.rad` (415,036,870,656 bytes,
sha256 `f01a8f5c65576e2aefb52d1426dd80711afc0ea85cb8c2418cb97bb0ea5a980f`), `dspark-conf.f32` and the node's weight
sidecar `p108-rsa-w8s-mx4-1028.rad`. Start the containers from a login session that stays open while the model loads,
or enable lingering with `loginctl enable-linger`: logind's RemoveIPC deletes a user's files in /dev/shm when the
user's last session ends.

Once on each node:

```bash
export MODEL_DIR=~/models/ds41-mx4 LEADER_IP=LEADER_RDMA_ADDRESS FOLLOWER_IP=FOLLOWER_RDMA_ADDRESS \
  IMAGE=ghcr.io/mikoskinen/r9700-exact-serving:deepseek-tp8-9787eb57
docker pull "$IMAGE"
```

Follower:

```bash
mkdir -p /dev/shm/ds41ng
docker run -d --name deepseek-fol --init --network host \
  --device /dev/kfd --device /dev/dri --device /dev/infiniband \
  --group-add $(getent group render | cut -d: -f3) --group-add $(getent group video | cut -d: -f3) \
  --security-opt seccomp=unconfined --ulimit memlock=-1:-1 --user $(id -u):$(id -g) \
  -v "$MODEL_DIR":/models:ro -v /dev/shm/ds41ng:/ngram -v "$PWD/run/deepseek-tp8-mxfp4":/cfg:ro \
  --env-file run/deepseek-tp8-mxfp4/claude-code.env --env-file run/deepseek-tp8-mxfp4/claude-code-follower.env \
  -e ROCR_VISIBLE_DEVICES=0,1,2,3 -e RADIANCE_KV_TOKENS=25165824 -e RADIANCE_IMAGE_ID=$(docker image inspect -f '{{.Id}}' "$IMAGE" | cut -c8-19) \
  -e RADIANCE_PP_PRB=1 -e RADIANCE_PP_PRB_INFLIGHT=1 -e RADIANCE_PP_PRB_LATE=1 \
  "$IMAGE" \
  --model /models/deepseek-v4.1-flash-1017-mxfp4-official.rad --mm-max-patches 0 \
  --served-model-name deepseek-v4.1-flash --tp 4 --tp-wire exact \
  --placement expert_tiered --host-pool-mib 28672 --ngram-placement ram=/ngram \
  --max-num-seqs 32 --max-model-len 1048576 --max-num-batched-tokens 4160 \
  --kv-cache-dtype bf16 --checkpoint-interval 2048 --num-speculative-tokens 5 \
  --prefix-cache-mib 86016 --prefix-cache-ttl 28800 --checkpoint-slots 1024 --checkpoint-policy keep-all \
  --prefill-span 2 --prefill-interleave 8 --live --draft-window adaptive --draft-coupling on \
  --gpu-headroom-mib 416 --pp-lanes 4 --host 127.0.0.1 --port 8091 --keep-alive-timeout 1800 \
  --pp-nodes 2 --pp-cut 10,31 --pp-peer "$LEADER_IP":29517 --node-link verbs --pp-rank 1
```

Leader (bound to every interface, so clients on other machines reach it at port 8090):

```bash
mkdir -p /dev/shm/ds41ng
docker run -d --name deepseek --init --network host \
  --device /dev/kfd --device /dev/dri --device /dev/infiniband \
  --group-add $(getent group render | cut -d: -f3) --group-add $(getent group video | cut -d: -f3) \
  --security-opt seccomp=unconfined --ulimit memlock=-1:-1 --user $(id -u):$(id -g) \
  -v "$MODEL_DIR":/models:ro -v /dev/shm/ds41ng:/ngram -v "$PWD/run/deepseek-tp8-mxfp4":/cfg:ro \
  --env-file run/deepseek-tp8-mxfp4/claude-code.env --env-file run/deepseek-tp8-mxfp4/claude-code-leader.env \
  -e ROCR_VISIBLE_DEVICES=0,1,2,3 -e RADIANCE_KV_TOKENS=25165824 -e RADIANCE_IMAGE_ID=$(docker image inspect -f '{{.Id}}' "$IMAGE" | cut -c8-19) \
  -e RADIANCE_PP_PRB=1 -e RADIANCE_PP_PRB_INFLIGHT=1 -e RADIANCE_PP_PRB_LATE=1 \
  "$IMAGE" \
  --model /models/deepseek-v4.1-flash-1017-mxfp4-official.rad --mm-max-patches 0 \
  --served-model-name deepseek-v4.1-flash --tp 4 --tp-wire exact \
  --placement expert_tiered --host-pool-mib 28672 --ngram-placement ram=/ngram \
  --max-num-seqs 32 --max-model-len 1048576 --max-num-batched-tokens 4160 \
  --kv-cache-dtype bf16 --checkpoint-interval 2048 --num-speculative-tokens 5 \
  --prefix-cache-mib 86016 --prefix-cache-ttl 28800 --checkpoint-slots 1024 --checkpoint-policy keep-all \
  --prefill-span 2 --prefill-interleave 8 --live --draft-window adaptive --draft-coupling on \
  --gpu-headroom-mib 416 --pp-lanes 4 --host 0.0.0.0 --port 8090 --keep-alive-timeout 1800 \
  --pp-nodes 2 --pp-cut 10,31 --pp-peer "$FOLLOWER_IP":29517 --node-link verbs --pp-rank 0 \
  --draft-short-from 12
run/switches.sh run/deepseek-tp8-mxfp4/claude-code-switches.json
run/switches.sh run/deepseek-tp8-mxfp4/claude-code-kept.json
curl -sf -X POST -H 'Content-Type: application/json' -d '{"dspark_conf_rows": 10001, "think_reclose": 32, "pp_cold_bg": 17, "ds41_sphc_attn": 195, "pp_prb_x": 1298110331, "heat_min_gain_x100": 250}' http://127.0.0.1:8090/admin/fn4 > /dev/null
curl -s -X POST http://127.0.0.1:8090/reset_prefix_cache
```

### DeepSeek V4.1 Flash, 4x R9700

```bash
mkdir -p /dev/shm/ds41ng
docker run -d --name deepseek --init --network host \
  --device /dev/kfd --device /dev/dri \
  --group-add $(getent group render | cut -d: -f3) --group-add $(getent group video | cut -d: -f3) \
  --security-opt seccomp=unconfined --ulimit memlock=-1 --user $(id -u):$(id -g) \
  -v ~/models/ds41-exl3:/models:ro -v /dev/shm/ds41ng:/ngram -v "$PWD/run/deepseek":/cfg:ro \
  --env-file run/deepseek/deepseek.env \
  ghcr.io/mikoskinen/r9700-exact-serving:deepseek-d3874235 \
  --model /models/deepseek-v4.1-flash-1017-exl3-2.25bpw.rad --vision-tower-placement ram \
  --served-model-name deepseek-v4.1-flash --host 127.0.0.1 --port 8090 --tp 4 --tp-wire exact \
  --placement expert_tiered --host-pool-mib 19456 --ngram-placement ram=/ngram \
  --max-num-seqs 32 --max-model-len 1048576 --max-num-batched-tokens 4160 \
  --kv-cache-dtype bf16 --checkpoint-interval 2048 --num-speculative-tokens 5 \
  --prefix-cache-mib 86016 --prefix-cache-ttl 28800 --checkpoint-slots 512 --checkpoint-policy keep-all \
  --prefill-span 2 --prefill-interleave 8 --live --draft-window adaptive --draft-coupling on \
  --gpu-headroom-mib 256
run/switches.sh run/deepseek/switches.json
```

Ready in about five minutes. The KV cache holds 4,380,530 tokens.

### Check the answer

```bash
curl -s http://127.0.0.1:8090/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "deepseek-v4.1-flash", "temperature": 0, "max_tokens": 600, "reasoning_effort": "none",
  "messages": [{"role": "user", "content": "What is the capital of Australia, and in which year did it officially become the capital? Answer in two sentences."}]}'
```

For Qwen Flash-Next, use `"model": "qwen3.8-flash-next"`. Both servers sample by default, so send `"temperature": 0` for exact output.

## More

- [docs/DETAILS.md](docs/DETAILS.md): the long version of this page, with a source for every number, the
  LiteLLM setup for Claude Code, the engine branches and the BetterBench results
- [docs/DETAILS.md#host-setup-and-tuning](docs/DETAILS.md#host-setup-and-tuning): the kernel parameters,
  CPU settings and power script the results ran with
- [docs/hardware-tuning.md](docs/hardware-tuning.md): the host, memory and PCIe tuning
- [docs/LEVERS.md](docs/LEVERS.md) and [registry/](registry/): every tested change and its numbers
- [docs/TESTING.md](docs/TESTING.md): the test method
- [results/deepseek-tp8-mxfp4/](results/deepseek-tp8-mxfp4/): the source files of the DeepSeek V4.1 Flash MXFP4
  tables with their commands and the start checks
- [run/](run/): the power script, the host tuning files, the environment files and the runtime switches

## License

- **CC BY 4.0** ([LICENSE-docs.md](LICENSE-docs.md)) covers the documents and data: `README.md`,
  `docs/`, `registry/` (except `registry/build.py`), `results/`, and the run summaries and logs under
  `node/exl3-test/runs/` and `node/bench/runs/`.
- **Apache 2.0** ([LICENSE](LICENSE)) covers the scripts and tools: `registry/build.py`, everything under
  `node/exl3-test/` outside `runs/`, `node/host/` and `node/bench/` outside `runs/`, and `run/`. The engine
  branches are forks of Apache 2.0 projects and keep their own LICENSE and NOTICE files.
