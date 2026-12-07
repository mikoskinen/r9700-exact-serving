#!/usr/bin/env python3
"""mxfp4-tables.py [DIR] -- prints the numbers of the README's DeepSeek V4.1 Flash MXFP4 tables from their source files.

DIR defaults to results/deepseek-tp8-mxfp4 of this repository. Python 3 standard library only.
  decode-c16.txt                          mb.py c16: agg_dec_tps = decode tokens a second over the 60 s window
  prefill-pfN.jsonl                       pfN.py: prefill_tps = prompt tokens / time to first token, two runs a cell
  agentx-c32/, agentx-c4/                 AgentX (aiperf) profile_export_aiperf.json
  start/production-start-gates.log        the start checks of the served form (KV cache size, exactness)
"""
import collections
import json
import os
import re
import sys

D = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "deepseek-tp8-mxfp4")

mb = next(json.loads(l[3:]) for l in open(os.path.join(D, "decode-c16.txt")) if l.startswith("MB "))
print("Decode, 16 requests: %.0f tok/s (mb.py %s, %.0f s window, %d requests, p50 %.1f tok/s a request)"
      % (mb["agg_dec_tps"], mb["phase"], mb["window_s"], mb["requests"], mb["per_stream_dec_p50"]))

cells = collections.defaultdict(list)
prompts = collections.defaultdict(set)
for l in open(os.path.join(D, "prefill-pfN.jsonl")):
    r = json.loads(l)
    cells[(r["want"], r["n"])].append(r["prefill_tps"])
    prompts[r["want"]].add(r["prompt"])
print("\nCold prefill, tok/s, mean of %s runs a cell" % sorted(set(len(v) for v in cells.values())))
ns = sorted(set(n for _, n in cells))
print("prompt tokens        | " + " | ".join("%d decoding" % n for n in ns))
for want in sorted(prompts):
    p = sorted(prompts[want])
    print("%-20s | " % " / ".join("{:,}".format(x) for x in p)
          + " | ".join("{:,.0f}".format(sum(cells[(want, n)]) / len(cells[(want, n)])) for n in ns))

kv = re.search(r"KV capped on both nodes before the carve at (\d+) tokens", open(os.path.join(D, "start", "production-start-gates.log")).read())
for c in ("c32", "c4"):
    a = json.load(open(os.path.join(D, "agentx-" + c, "profile_export_aiperf.json")))
    g = lambda k, s="avg": a[k][s]  # noqa: E731
    print("\nAgentX %s, %.0f s of profiling (%s)" % (c, g("benchmark_duration"), a["input_config"]["endpoint"]["urls"][0]))
    print("  requests                          %d" % g("request_count"))
    print("  output, all requests              %.1f tok/s" % g("output_token_throughput"))
    print("  output speed of a request, p50    %.1f tok/s" % g("output_token_throughput_per_user", "p50"))
    print("  time to first token p50 / p90     %.2f / %.2f s" % (g("time_to_first_token", "p50") / 1e3, g("time_to_first_token", "p90") / 1e3))
    print("  time between output tokens p50    %.1f ms" % g("inter_token_latency", "p50"))
    print("  prompt tokens from prefix cache   %.1f %%" % g("overall_usage_prompt_cache_read_pct"))
    print("  prompt / output tokens, mean      {:,.0f} / {:,.0f}".format(g("input_sequence_length"), g("output_sequence_length")))
    print("  ignore_eos %s, output-length mismatches %d" % (a["input_config"]["endpoint"]["extra"].get("ignore_eos"), g("osl_mismatch_count")))
print("\nKV cache: {:,} tokens".format(int(kv.group(1))))
