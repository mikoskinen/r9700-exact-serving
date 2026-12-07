# DeepSeek V4.1 Flash MXFP4 on two nodes: source files

These files contain every number of the MXFP4 tables in the top-level README, measured on 7.12.2026.
`python3 -I run/bench/mxfp4-tables.py` prints those numbers from them.

## The measured form

- Image `ghcr.io/mikoskinen/r9700-exact-serving:deepseek-tp8-9787eb57`, the public form of the local build
  `radiance-local:ds41-dev1207-9787eb57-7e56e0f4-4740e3fb` (`bin/radiance` md5 eb341757, `libr4d.so` 56ad9450,
  `deepseek41.so` d1c5c762).
- The containers ran the README's MXFP4 start commands. The start that the measurements ran on also had
  `RADIANCE_LOG_STEP_HOST=5`, which adds a host step-time line to the engine log. Its start options and its other
  environment words are those of the production start, and its 162 runtime switches (`switches.json`, read from the
  leader when the measurements began) equal the production start's.
- Server addresses, output folders and the tokenizer folder are written as `LEADER`, `OUTDIR` and `TOKENIZER_DIR`.

## Files

| File | Contents |
|---|---|
| `decode-c16.txt` | `run/bench/mb.py`, phase c16: 16 closed-loop streams, each a ~1,000-token code prompt with a task and up to 512 output tokens at the server's default sampling. `agg_dec_tps` is the engine's decode-token count over the 60 s window, divided by the window. |
| `prefill-pfN.jsonl` | `run/bench/pfN.py`: one new prompt beside 0, 1, 2 or 4 of those streams, with `prefill_tps` = prompt tokens / time to first token. Two runs, each with its own prompt. |
| `agentx-c32/`, `agentx-c4/` | the AgentX exports (SemiAnalysis AgentX on aiperf 1.0.14): `profile_export_aiperf.json` is the summary, `profile_export.jsonl` has a line a request and `command.txt` is the command. |
| `switches.json` | `GET /admin/fn4` of the leader when the measurements began. |
| `start/production-start-gates.log` | the start checks of the served form, 7.12.2026 17:31. |
| `start/production-start-smoke.log` | the batch-invariance burst of that start. |
| `start/production-start-a1.jsonl` | the 20 identity answers of that start. |
| `start/measurement-start-gates.log` | the same checks at the start that the measurements ran on (7.12.2026 14:05). |

## Commands

The prefix cache was reset (`curl -s -X POST http://127.0.0.1:8090/reset_prefix_cache` on the leader) before each part.

Decode, on the leader:

```bash
python3 -I run/bench/mb.py --tag idle-prbcdpd --phases c16 --dur 80 --warm 20 --ctx 1000 --gen 512
```

Cold prefill:

```bash
python3 -I run/bench/pfN.py http://LEADER:8090 prefill-pfN.jsonl --reps 2 --sizes 16000,64000,130000 --ns 0,1,2,4
```

AgentX, 32 and 4 sessions (the dataset is the full `semianalysis_cc_traces_weka_062126`):

```bash
agentx profile --url http://LEADER:8090 --endpoint /v1/chat/completions --model deepseek-v4.1-flash --tokenizer TOKENIZER_DIR --concurrency 32 --public-dataset semianalysis_cc_traces_weka_062126 --benchmark-duration 1200 --warmup-requests-per-lane 1 --ui-type none --output-artifact-dir OUTDIR/c32/artifacts --extra-inputs \{\"chat_template_kwargs\":\{\"thinking\":true\,\"reasoning_effort\":\"high\"\}\}
agentx profile --url http://LEADER:8090 --endpoint /v1/chat/completions --model deepseek-v4.1-flash --tokenizer TOKENIZER_DIR --concurrency 4 --public-dataset semianalysis_cc_traces_weka_062126 --benchmark-duration 600 --warmup-requests-per-lane 1 --ui-type none --output-artifact-dir OUTDIR/c4/artifacts --unsafe-override --extra-inputs \{\"chat_template_kwargs\":\{\"thinking\":true\,\"reasoning_effort\":\"high\"\}\}
```

`TOKENIZER_DIR` contains the release's `tokenizer.json` and `tokenizer_config.json`. AgentX sends `ignore_eos` with each
request's output length from the trace, so the output-token counts of a request are the trace's in every run. The
exports contain timings and token counts, not the answers.

## Exactness at the start

- `start/production-start-a1.jsonl`: 20 greedy answers from `node/exl3-test/queue/tools/greedyset.py` at one
  request at a time and 192 tokens, after a prefix-cache reset. The file is byte-identical to the two stored reference
  runs that the check compares it with (md5 74bdcee47806e837e63ceaf2cd54a78a for all three).
- `start/production-start-smoke.log`: 24 prompts at temperature 0 and 24 tokens, in bursts of 1, 2, 4, 8, 16, 24 and
  32 concurrent requests. Prompt j runs in every burst larger than j, and no prompt's answer differs between the
  bursts. Prompts 4 and 20 end at once in every burst they run in.
- The swap of expert weights during a cold prefill has a late-read detector (`RADIANCE_PP_PRB_LATE=1`). It logs no
  late read at the start, nor after the smoke and identity checks.
