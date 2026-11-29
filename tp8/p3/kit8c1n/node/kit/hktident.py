#!/usr/bin/env python3
# hktident.py HOST:PORT POOL_TOKENS [S_TOKENS] (tp8 loop PREFILL round 86, QUEUE P85 / lever HKT) -- the host KV tier's identity on the pair,
# against a running leader (start both nodes with RADIANCE_KV_TIER_PAIR=1; a small pool makes it quick: raise --gpu-headroom-mib on both
# nodes until the leader's start line 'a card: N tokens' is ~200-400k, then pass that N as POOL_TOKENS).
#   1. S (S_TOKENS random ids, default 30000) answered, 48 greedy tokens;  2. F = S + 200 ids -> tokens A (a VRAM hit);
#   3. unrelated fillers (24,000 ids each, 1 token out) until 1.3 x POOL_TOKENS went in -> S / F leave VRAM (host copies kept);
#   4. F again -> tokens B (its prefix restored from the host tier on BOTH nodes: the leader's kTier restore frames).
# Prints A == B (the claim: a host-tier hit = a VRAM hit = the cold run, rule A), the attention-cached prompt tokens of each F
# (radiance:attn_cached_tokens_total deltas: B's must be >= 90 % of S, else nothing came back from the host tier), and seconds.
# Read the HKT stop lines after the stop: leader 'host KV tier (lever HKT, tp8 loop P85): A write-back batch(es) ... C restore chain(s)'
# = the follower's 'run from the leader's frames' (C > 0). Exit 0 when A == B and B's hit holds. Zero card time beyond the start.
import json, random, sys, time, urllib.request

HP, POOL = sys.argv[1], int(sys.argv[2])
NS = int(sys.argv[3]) if len(sys.argv) > 3 else 30000
URL = 'http://' + HP


def ids(seed, n):
    r = random.Random(seed)
    return [r.randrange(1000, 100000) for _ in range(n)]


def post(prompt, n):
    b = json.dumps({'prompt': prompt, 'n_predict': n, 'temperature': 0.0, 'ignore_eos': True, 'return_tokens': True}).encode()
    q = urllib.request.Request(URL + '/completion', data=b, headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(q, timeout=3600) as r:
        return json.loads(r.read()).get('tokens', [])


def cached():
    with urllib.request.urlopen(URL + '/metrics', timeout=60) as r:
        for l in r.read().decode(errors='replace').splitlines():
            if l.startswith('radiance:attn_cached_tokens_total'):
                return float(l.split()[-1])
    return -1.0


t0 = time.time()
S = ids(1, NS)
F = S + ids(2, 200)
post(S, 48)
c0 = cached(); A = post(F, 48); time.sleep(0.5); c1 = cached()
put, k = 0, 0
while put < 1.3 * POOL:
    post(ids(10 + k, 24000), 1)
    put += 24000; k += 1
time.sleep(1.0)
c2 = cached(); B = post(F, 48); time.sleep(0.5); c3 = cached()
hitA, hitB = c1 - c0, c3 - c2
ok = bool(A) and A == B and hitB >= 0.9 * NS
print(f"hktident: S {NS} tokens, {k} fillers ({put} tokens, pool {POOL}); F from VRAM: hit {hitA:.0f}, from the host tier: hit {hitB:.0f}; "
      f"A == B: {A == B} ({len(A)} / {len(B)} tokens); {time.time() - t0:.0f} s -> {'OK' if ok else 'FAIL'}")
sys.exit(0 if ok else 1)
