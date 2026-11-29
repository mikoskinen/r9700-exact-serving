#!/usr/bin/env python3
"""p30read.py SUMMARY.txt -- tp8 loop PREFILL P30 (a): the 8-bit dense formats at the newcomer's rank-0 shapes vs the published forms.

Reads run-p30a.sh's P30Q / P30W lines; prints per row type the weighted 40-layer step (b5's weights: layers of each shape a step) in ms
and TF/s at M 1100 / 4096 against the published dense (B5SUM best W 101.16 / 356.15 ms = 50.6 / 53.5 TF/s; a5r2's q6_K 326 51.0 TF/s),
then the c32 bound follower's in-cell arithmetic (A on M: F51's newcomer dense 44.0-46.3 ms a newcomer at the published rate, 22 of 40
layers, 464 tokens a newcomer at c32 (D1: 0.524 node-ms a token = 243 ms)) incl. the activation quantisation (A: bytes) and the decode
passes' extra weight bytes if decode reads the 8-bit weights too.
"""
import re
import sys

B5SUM = {1100: 101.16, 4096: 356.15}
FLOP = lambda m, n, k: 2.0 * m * n * k
rows = {}   # (row, M) -> list of (name, N, K, w, us)
for line in open(sys.argv[1]):
    q = re.match(r"P30Q (\S+) (\d+)x(\d+) M=(\d+) w(\d+) (\S+) (\S+) us", line)
    w = re.match(r"P30W (\S+) (\d+)x(\d+) M=(\d+) w(\d+) (\S+) (\S+) us", line)
    b = re.match(r"P30B (\S+) (\d+)x(\d+) M=(\d+) w(\d+) (\S+) (\S+) us", line)
    m = q or w or b
    if not m:
        continue
    name, N, K, M, W, row, us = m.groups()
    try:
        us = float(us)
    except ValueError:
        continue
    rows.setdefault((row, int(M)), []).append((name, int(N), int(K), int(W), us))

print("row                       M     step ms (w)   TF/s    vs published W (B5SUM)   shapes")
best = {}
for (row, M), v in sorted(rows.items()):
    if M not in B5SUM:
        continue   # the M 16 decode rows: their own table below
    ms = sum(w * us for _, _, _, w, us in v) / 1000.0
    fl = sum(w * FLOP(M, n, k) for _, n, k, w, _ in v)
    tf = fl / (ms * 1e9) if ms > 0 else 0
    ref = B5SUM.get(M)
    print("%-24s %5d %10.2f   %7.1f   x%.2f (%.2f ms)          %d of 8" % (row, M, ms, tf, ref / ms if ms else 0, ref or 0, len(v)))
    qa = 0.0 if "bf16" in row else 40 * M * 22528 * 3 / 500e9 * 1e3 + 40 * 6 * 0.005
    if len(v) == 8 and (M not in best or ms + qa < best[M][1] + best[M][3]):
        best[M] = (row, ms, tf, qa)

# activation quantisation (A): bf16 rows -> E4M3 + a scale a 128 (or 32) block, one pass a distinct GEMM input; a layer's rank-0 inputs
# K = 5120 (xn: q_a + kv) + 1280 (q_b) + 2 x 4096 (o_a groups) + 2048 (o_b) + 5120 (shexp gate_up) + 768 (shexp down) = 22,528
QK = 22528
for M in (1100, 4096):
    qms = 40 * M * QK * 3 / 500e9 * 1e3 + 40 * 6 * 0.005
    print("activation quant (A, 3 B a value at 500 GB/s + 6 launches a layer at 5 us): M %d %.1f ms a 40-layer step" % (M, qms))
print("\nc32 bound follower, every complete row at M 1100 (newcomer dense 44.0-46.3 ms a newcomer at the published rate, 464 tokens a newcomer):")
for (row, M), v in sorted(rows.items()):
    if M != 1100 or len(v) != 8:
        continue
    ms = sum(w * us for _, _, _, w, us in v) / 1000.0
    qa = 0.0 if "bf16" in row else 40 * M * QK * 3 / 500e9 * 1e3 + 40 * 6 * 0.005
    sv = [(d - d * (ms + qa) / B5SUM[1100]) / 464 for d in (44.0, 46.3)]
    print("  %-22s step %.2f + quant %.1f ms -> %.3f..%.3f node-ms a token (kill < 0.05)" % (row, ms, qa, sv[0], sv[1]))
if 1100 in best:
    row, ms, tf, _ = best[1100]
    # bf16 activations (gemm_bf16_nt_tiled) need no quantisation pass; the 8-bit activation rows do
    qms = 0.0 if "bf16" in row else 40 * 1100 * QK * 3 / 500e9 * 1e3 + 40 * 6 * 0.005
    print("\nbest complete row at M 1100: %s %.2f ms (%.1f TF/s) + quant %.1f ms vs published %.2f ms" % (row, ms, tf, qms, B5SUM[1100]))
    for dense in (44.0, 46.3):
        new = dense * (ms + qms) / B5SUM[1100]
        save = dense - new
        print("  c32 bound follower: newcomer dense %.1f -> %.1f ms a newcomer = %.3f node-ms a token (464 tokens a newcomer)" % (dense, new, save / 464))
    # decode passes: rank-0 dense weights a layer 50.3 M (q_a 6.55 + kv 2.62 + q_b 10.49 + o_a 8.39 + o_b 10.49 + shexp 7.86 + 3.93);
    # q6_K 6.5625 b, q5_K 5.5 b (the 2.25 file: q6_K 382 / q5_K 156 / q8_0 26 tensors), E4M3 8 b + a scale a 1024 weights
    P = 50.3e6
    for nm, bits in (("q6_K", 6.5625), ("q5_K", 5.5)):
        extra = P * (8.0 + 8.0 / 1024 - bits) / 8 * 22 / 600e9 * 1e3
        print("  decode at 8-bit weights too (follower, 22 layers, vs %s): +%.2f ms a 16-row pass (18.66) = +%.3f node-ms a token at c32 (1.105 x %.3f)"
              % (nm, extra, 1.105 * extra / 18.66, extra / 18.66))
    print("  (decode kept on the published weights: no decode cost, + ~1.1 GB a follower card for both copies of 22 layers' dense)")

# decode rows (M 16): the published decode band ('mr rule' of MRSUM, b5's weights by type) vs the 8-bit narrow rows (weights by shape)
WT = {("q5_K", "attn"): 13, ("q6_K", "attn"): 27, ("q6_K", "shexp"): 27, ("q8_0", "shexp"): 13, ("q6_K", "engram"): 2}
pub = 0.0; npub = 0
for line in open(sys.argv[1]):
    m = re.match(r"MRSUM (\S+) (\S+) (\d+)x(\d+) M=16 .*\| mr rule ([0-9.]+) \|", line)
    if not m:
        continue
    ty, sh, us = m.group(1), m.group(2), float(m.group(5))
    if sh.endswith("_w512") or sh == "head":
        continue
    fam = "attn" if sh.startswith("attn") else "shexp" if sh.startswith("shexp") else "engram"
    w = WT.get((ty, fam), 0) * (2 if sh == "attn_output_a" else 1)
    pub += w * us; npub += 1
if npub:
    print("\ndecode rows, M 16, a 40-layer rank-0 step: published decode band (D2 rule) %.2f ms over %d (type, shape) pairs" % (pub / 1000, npub))
    for row in ("gemm_fp8a8_nt_m16", "gemm_i8a8_nt_m16"):
        v = rows.get((row, 16), [])
        if len(v) == 8:
            ms = sum(w * us for _, _, _, w, us in v) / 1000.0
            d = ms - pub / 1000
            # the c32 follower runs 22 of 40 layers a 16-row pass (18.66 ms; 1.105 node-ms a token of decode)
            print("  %-20s %.2f ms (%+.2f ms a step = %+.2f ms a 22-layer follower pass = %+.3f node-ms a token at c32)" %
                  (row, ms, d, d * 22 / 40, 1.105 * d * 22 / 40 / 18.66))
