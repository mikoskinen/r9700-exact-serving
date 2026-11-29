# TTFT by uncached-rest class from an AgentX profile_export.jsonl (profiling phase only). Read-only.
import json, sys, statistics as st
def q(v, p):
    v = sorted(v); 
    return v[min(len(v)-1, int(p*len(v)))] if v else float('nan')
for path in sys.argv[1:]:
    rows = []
    for ln in open(path):
        d = json.loads(ln); m = d['metrics']; md = d['metadata']
        if md.get('benchmark_phase') != 'profiling': continue
        if 'time_to_first_token' not in m: continue
        inp = m['input_sequence_length']['value']; cr = m.get('usage_prompt_cache_read_tokens', {}).get('value', 0)
        rows.append((inp - cr, m['time_to_first_token']['value'] / 1000.0, inp, md['request_start_ns']))
    tot = sum(r[1] for r in rows)
    print(path.split('/')[0], 'requests', len(rows), 'TTFT summed %.0f s' % tot)
    edges = [0, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 10**9]
    for a, b in zip(edges, edges[1:]):
        c = [r for r in rows if a <= r[0] < b]
        if not c: continue
        t = [r[1] for r in c]
        print('  rest %6d-%-9d n %3d  TTFT sum %7.0f s (%4.1f %%)  p50 %7.2f  p90 %7.2f  mean %7.2f  rest tokens %8d' % (
            a, b, len(c), sum(t), 100 * sum(t) / tot, q(t, .5), q(t, .9), st.mean(t), sum(r[0] for r in c)))
    t = [r[1] for r in rows]
    print('  all p50 %.2f p90 %.2f' % (q(t, .5), q(t, .9)))
    # PREFILL round 88 (COORD 13:19, the full set): the same requests by INPUT CONTEXT band (<= 256k / 256-400k / > 400k): n, TTFT
    # p50 / p90 / summed, cache read % (cache read / input), the per-request decode rate (output tokens / (latency - TTFT)) p50
    ctx = []
    for ln in open(path):
        d = json.loads(ln); m = d['metrics']; md = d['metadata']
        if md.get('benchmark_phase') != 'profiling' or 'time_to_first_token' not in m: continue
        inp = m['input_sequence_length']['value']; cr = m.get('usage_prompt_cache_read_tokens', {}).get('value', 0)
        tt = m['time_to_first_token']['value'] / 1000.0; lat = m.get('request_latency', {}).get('value', 0) / 1000.0
        out = m.get('output_sequence_length', {}).get('value', 0)
        ctx.append((inp, cr, tt, out / (lat - tt) if lat - tt > 0.05 and out > 1 else None))
    for a, b, lab in ((0, 262144, '<= 256k'), (262144, 400000, '256-400k'), (400000, 10**9, '> 400k')):
        c = [r for r in ctx if a < r[0] <= b] if a else [r for r in ctx if r[0] <= b]
        if not c:
            print('  ctx %-8s n   0' % lab); continue
        t = [r[2] for r in c]; dr = [r[3] for r in c if r[3] is not None]
        print('  ctx %-8s n %3d  TTFT p50 %7.2f  p90 %7.2f  summed %7.0f s (%4.1f %%)  cache read %5.1f %%  decode a request p50 %s tok/s' % (
            lab, len(c), q(t, .5), q(t, .9), sum(t), 100 * sum(t) / max(tot, 1e-9), 100 * sum(r[1] for r in c) / max(1, sum(r[0] for r in c)),
            '%.1f' % q(dr, .5) if dr else '-'))
