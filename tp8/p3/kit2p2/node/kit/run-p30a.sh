#!/bin/sh
# run-p30a.sh (18.11.2026, tp8 loop PREFILL track, QUEUE P30 = COORDINATOR 21:32 PREFILL (a): the dense FORMAT route as a measurement)
# INSIDE radiance-local:ds41-a5-ace3c252 (gpu03 ccc6f7fe5268: BEST e1753afe's /opt/radiance + /opt/a5), ONE card, no model, no engine,
# ~4 min. The newcomer's rank-0 dense shapes (b5 / a5r2's list and weights) with WMMA-direct 8-bit weights, timed by the selftest benches
# that already exist in BEST's r4d_selftest (no build):
#   --perfq N K M 20  : gemm_fp8a8_f32scale (E4M3 weights x E4M3 activations, f32 scales per 128x128 weight block / 128 activations;
#                       weights rotated past the last-level cache) -> 'rule <us> us ... TFLOP/s'
#   --perfw8 N K M 20 : gemm_fp8a8_tiled (E4M3 x E4M3, bf16 128x128 weight scales), gemm_w8a8_tiled (int8), gemm_i8a8_tiled (int8,
#                       per-row-per-128 scales); weights NOT rotated (compute-bound at these M)
# at M 1100 (a newcomer) and 4096 (a cold chunk), and at M 16 (a decode lane pass) against the published decode band (--perfmr 16), with
# the card's sclk / power sampled meanwhile (wmmabf s, as run-a5.sh).
# The published forms' own numbers for the same shapes are a5r2 / b5's (q6_K 326 51.0 TF/s weighted at M 1100; B5SUM 101.16 / 356.15 ms).
# summary.txt: P30Q / P30W lines (shape, M, us, TF/s) + A5CLK; tp8/devpf/scripts/p30read.py summary.txt prints the weighted table.
set -u
O=${1:-/tmp/p30out}; mkdir -p $O
S=/opt/radiance/bin/r4d_selftest; L=/opt/radiance/share/radiance/kernels/libr4d.so
echo "run-p30a $(date -u '+%F %T UTC') HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES:-unset} libr4d $(md5sum < $L | cut -c1-8) selftest $(md5sum < $S | cut -c1-8)" | tee $O/summary.txt
rm -f $O/done
/opt/a5/wmmabf s 900 120 $O/done > $O/clk.txt 2>&1 &
SP=$!
# name N K weight (layers a 40-layer step, b5's: q5_K 13 + q6_K 27 attention layers, q6_K 27 + q8_0 13 shared experts, 2 Engram)
for e in q_b:8192:1280:40 o_b:5120:2048:40 q_a:1280:5120:40 o_a:1024:4096:80 kv:512:5120:40 shexp_gate_up:1536:5120:40 shexp_down:5120:768:40 engram_kv:25600:6144:2; do
  n=$(echo $e | cut -d: -f1); N=$(echo $e | cut -d: -f2); K=$(echo $e | cut -d: -f3); W=$(echo $e | cut -d: -f4)
  for M in 1100 4096; do
    $S $L --perfq $N $K $M 20 > $O/q-$n-$M.txt 2>&1 || echo "perfq $n $M rc $?" >> $O/summary.txt
    us=$(awk '/^gemm_fp8a8_f32scale/{f=1} f && $1 == "rule" {print $2; exit}' $O/q-$n-$M.txt)
    tf=$(awk '/^gemm_fp8a8_f32scale/{f=1} f && $1 == "rule" {for (i = 1; i <= NF; i++) if ($i == "TFLOP/s") print $(i - 1); exit}' $O/q-$n-$M.txt)
    bad=$(grep -c 'FAIL' $O/q-$n-$M.txt)
    echo "P30Q $n ${N}x${K} M=$M w$W fp8a8_f32scale ${us:-NA} us ${tf:-NA} TF/s (FAIL lines $bad)" | tee -a $O/summary.txt
    $S $L --perfw8 $N $K $M 20 > $O/w-$n-$M.txt 2>&1 || echo "perfw8 $n $M rc $?" >> $O/summary.txt
    for row in gemm_fp8a8_tiled gemm_w8a8_tiled gemm_i8a8_tiled; do
      l=$(grep "^  $row " $O/w-$n-$M.txt | head -1)
      echo "P30W $n ${N}x${K} M=$M w$W $row $(echo "$l" | awk '{print $2, $3, $4, $5}')" | tee -a $O/summary.txt
    done
    # bf16 weights (the official E4M3 x UE8M0 values widen to bf16 exactly) x bf16 activations: gemm_bf16_nt_tiled's fastest tile point
    # (--perfbf16 also times the skinny m64 row first; rotated weights); M 1100 only (the skinny row is slow at 4096)
    if [ $M = 1100 ]; then
      $S $L --perfbf16 $N $K $M 20 > $O/b-$n-$M.txt 2>&1 || echo "perfbf16 $n $M rc $?" >> $O/summary.txt
      us=$(awk '/gemm_bf16_nt_tiled: .* point/{f=1; next} f && $3 == "us" {if (b == "" || $2 + 0 < b + 0) b = $2} END {print b}' $O/b-$n-$M.txt)
      echo "P30B $n ${N}x${K} M=$M w$W gemm_bf16_nt_tiled ${us:-NA} us (fastest tile point)" | tee -a $O/summary.txt
    fi
  done
done
# decode rows (M 16, a 16-row lane pass): the 8-bit forms' narrow rows (gemm_fp8a8_nt_m16 / gemm_i8a8_nt_m16, --perfw8 prints them at
# M <= 64) against the published decode band at the .rad's (type, shape) pairs (--perfmr: MRSUM 'mr rule' = lever D2's rule)
for e in q_b:8192:1280:40 o_b:5120:2048:40 q_a:1280:5120:40 o_a:1024:4096:80 kv:512:5120:40 shexp_gate_up:1536:5120:40 shexp_down:5120:768:40 engram_kv:25600:6144:2; do
  n=$(echo $e | cut -d: -f1); N=$(echo $e | cut -d: -f2); K=$(echo $e | cut -d: -f3); W=$(echo $e | cut -d: -f4)
  $S $L --perfw8 $N $K 16 20 > $O/w-$n-16.txt 2>&1 || echo "perfw8 $n 16 rc $?" >> $O/summary.txt
  for row in gemm_fp8a8_nt_m16 gemm_i8a8_nt_m16; do
    l=$(grep "^  $row " $O/w-$n-16.txt | head -1)
    echo "P30W $n ${N}x${K} M=16 w$W $row $(echo "$l" | awk '{print $2, $3, $4, $5}')" | tee -a $O/summary.txt
  done
done
$S $L --perfmr 16 20 q5_K,q6_K,q8_0 > $O/mr16.txt 2>&1 || echo "perfmr rc $?" >> $O/summary.txt
grep '^MRSUM' $O/mr16.txt >> $O/summary.txt
touch $O/done; wait $SP
grep '^A5CLK' $O/clk.txt >> $O/summary.txt
echo "run-p30a done $(date -u '+%F %T UTC')" | tee -a $O/summary.txt
