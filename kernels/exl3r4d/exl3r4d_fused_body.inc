// exl3r4d_fused_body.inc -- the body of the fused gate_up_down kernel (exl3r4d.hip), included by exl3r4d_fused_kernel<AP> (SW 0: the
// served kernel) and, in an EXL3R4D_SWK4 build, by its lever-SWK twin exl3r4d_fused_swk_kernel<SW> (AP false, GSK 1). The includer
// defines AP, SW (and GSK where EXL3R4D_GD_SK2 makes it a template parameter). Moved here unchanged (Qwen loop round 33, QUEUE Q60)
// except the two decode-band loops: 8 tokens a pass and moe_pass SW under SW != 0.
  EXL3R4D_KARG_PREFETCH();
#if !EXL3R4D_GD_SK2
  constexpr int GSK = 1;
#endif
  inject_delay<EXL3R4D_DLY_GD>(true);
#if EXL3R4D_WGSTAMP
  // bit 8: this workgroup's entry, and (below) the end of its prologue wait, in the down table's top slots
  if ((EXL3R4D_WGSTAMP & 8) && threadIdx.x == 0) g_wgs_t[0][kWgsMax - 1 - blockIdx.x][0] = __builtin_readsteadycounter();
#endif
  extern __shared__ float lds[];
  __shared__ int s_find[36];
  __shared__ unsigned short s_live[kFuMaxLive], s_gpre[kFuMaxLive + 1];
  __shared__ int s_tpre[kFuMaxLive + 1];   // f.prep: prefix of the live experts' prep tasks (rows x 2 x blocks)
#if EXL3R4D_GD_PROW
  __shared__ int s_r0[kFuMaxLive];   // each live expert's first row
#endif
#if EXL3R4D_GD_EARLY & 1
  __shared__ const void* s_psuh[2][kFuMaxLive];   // EARLY 1: each live expert's suh / suh.1 table entry
  __shared__ int s_srt[kFuMaxLive];                // EARLY 1: sorted_tok[0, T) (T <= blockDim.x <= kFuMaxLive)
#endif
  const int tid = threadIdx.x, nt = EXL3R4D_BDIM, lane = tid % WAVE32, wave = tid / WAVE32, nw = nt / WAVE32;
  unsigned* ctr = f.ctr;
  int next = 0;
  // this workgroup's arrival on its WGP, in flight across the scan (the arrival rule below reads it)
  if (tid == 0) s_find[34] = (int)atomicAdd(&ctr[kFuArr + wgp_key()], 1u);
#if EXL3R4D_GD_EARLY & 2
  // EARLY 2: this wave's first prep ticket (the PROW form's row slices), in flight across the scan; one taken where
  // there turns out to be no prep is harmless (the last workgroup to leave zeroes the counter)
  int ptk = 0;
  if (f.prep && f.gu.cls[0].cols == f.gu.cls[1].cols && nw == 8 && lane == 0) ptk = (int)atomicAdd(&ctr[kFuPd], 1u);
#endif
  // the live experts (id order) and the prefix of their gate_up units, once a workgroup
  const Exl3r4dGemm& g0 = f.gu;
#if EXL3R4D_GD_PROW == 2
  // GD_PROW 2: the prep's rows FIRST, beside the scan below (each row finds its own expert): row r to workgroup
  // r % gridDim.x; the live ones counted for the wait in PREP
  int prow_rows = 0;
  const bool prow_on = f.prep && g0.cls[0].cols == g0.cls[1].cols && nw == 8;
  if (prow_on)
    for (int r = blockIdx.x; r < g0.T; r += gridDim.x)
      prow_rows += prep_row<2>(g0, r, __builtin_amdgcn_readfirstlane(wave), lane) ? 1 : 0;
#endif
  const int per = (g0.n_expert + nt - 1) / nt, e0 = tid * per;
#if EXL3R4D_GD_LPT
  // GD_LPT: position i of the scan's order is expert lpt_e(i) -- class lpt_c[i / per class] by width, widest first
#if EXL3R4D_GD4
  const int lpt_nc = 4;
#else
  const int lpt_nc = g0.n_class > 1 ? g0.n_class : 1;
#endif
  int lpt_c[4] = {0, 1, 2, 3};
  const bool lpt = EXL3R4D_GD_LPT && lpt_nc > 1 && g0.n_expert % lpt_nc == 0;   // uniform
  if (lpt) {
    for (int a = 1; a < lpt_nc; a++)   // insertion sort by rows (gate_up's 2 x width), descending; ties keep c order
      for (int b = a; b > 0 && EXL3R4D_CLS_F(g0, lpt_c[b], rows) > EXL3R4D_CLS_F(g0, lpt_c[b - 1], rows); b--) {
        const int x = lpt_c[b]; lpt_c[b] = lpt_c[b - 1]; lpt_c[b - 1] = x;
      }
  }
  const int lpt_pc = g0.n_expert / lpt_nc;
  auto lpt_e = [&](int i) -> int {
    if (!lpt) return i;
    const int q = i / lpt_pc;
    return (i - q * lpt_pc) * lpt_nc + lpt_c[q];
  };
#endif
  auto ptasks = [&](int e) {   // expert e's prep tasks: rows x 2 matrices x 128-blocks of its class's K
#if EXL3R4D_GD4
    const int c = e & 3, cols = EXL3R4D_CLS_F(g0, c, cols);
#else
    const int c = e % g0.n_class, cols = c ? g0.cls[1].cols : g0.cls[0].cols;
#endif
    return (clamp_row(g0.off[e + 1], g0.T) - clamp_row(g0.off[e], g0.T)) * 2 * (cols / 128);
  };
#if EXL3R4D_GD_EARLY & 17   // 16: the one-shot scan alone, 1: with the LDS lookups
  // EARLY 1: the thread's per + 1 offsets, its experts' suh / suh.1 entries and one sorted_tok value, all requested
  // before any is used (one round trip), where the loops below take a load and a wait an expert
  constexpr int kScanP = 2;   // per = n_expert / blockDim.x: 2 at 512 experts; more takes the loops below
  const bool fast = per <= kScanP && g0.T <= nt && nt <= kFuMaxLive;   // uniform
  int so[kScanP + 1];
#if EXL3R4D_GD_EARLY & 1
  const void* sp[kScanP][2];
  int srt = 0;
#endif
  if (fast) {
#pragma unroll
    for (int i = 0; i <= kScanP; i++) so[i] = clamp_row(g0.off[min(e0 + min(i, per), g0.n_expert)], g0.T);
#if EXL3R4D_GD_EARLY & 1
    if (f.prep) {
#pragma unroll
      for (int i = 0; i < kScanP; i++) {
        const int e = min(e0 + min(i, per - 1), g0.n_expert - 1), c = e % g0.n_class, j = e / g0.n_class;
        const Exl3r4dCls& C = c ? g0.cls[1] : g0.cls[0];
        sp[i][0] = entry_at(C.suh, C.suh_s0, j);
        sp[i][1] = C.suh1 ? entry_at(C.suh1, C.suh1_s0, j) : sp[i][0];
      }
    }
    srt = g0.sorted[min(tid, g0.T - 1)];
#endif
  }
  auto ptasks_o = [&](int i) {   // expert e0 + i's prep tasks, from the loaded offsets
    const int c = (e0 + i) % g0.n_class, cols = c ? g0.cls[1].cols : g0.cls[0].cols;
    return (so[i + 1] - so[i]) * 2 * (cols / 128);
  };
#else
  constexpr bool fast = false;
#endif
  int cnt = 0, cntg = 0, cntt = 0;
  if (fast) {
#if EXL3R4D_GD_EARLY & 17
#pragma unroll
    for (int i = 0; i < kScanP; i++)
      if (i < per && e0 + i < g0.n_expert && so[i + 1] > so[i]) {
        cnt++;
        cntg += unit_ncb(g0, e0 + i);
        if (f.prep) cntt += ptasks_o(i);
      }
#endif
  } else {
#if EXL3R4D_GD_LPT
  for (int i = e0; i < e0 + per && i < g0.n_expert; i++) {
    const int e = lpt_e(i);
#else
  for (int e = e0; e < e0 + per && e < g0.n_expert; e++) {   // (the braces are GD_LPT's; the code is as before)
#endif
    if (clamp_row(g0.off[e + 1], g0.T) > clamp_row(g0.off[e], g0.T)) {
      cnt++;
      cntg += unit_ncb(g0, e);
      if (f.prep) cntt += ptasks(e);
    }
  }
  }
#if EXL3R4D_WGSTAMP
  // bit 64 (P10-K5, the scan): thread 0's counts made (its offsets' loads consumed), then each of the scan's three
  // barriers passed, in both tables' slots 6144 + blockIdx.x
  if ((EXL3R4D_WGSTAMP & 64) && tid == 0 && cnt >= 0) g_wgs_t[1][6144 + blockIdx.x][0] = __builtin_readsteadycounter();
#endif
  int incl = cnt, inclg = cntg, inclt = cntt;
#pragma unroll
  for (int o = 1; o < WAVE32; o <<= 1) {
    const int v = __shfl_up(incl, o, WAVE32), vg = __shfl_up(inclg, o, WAVE32), vt = __shfl_up(inclt, o, WAVE32);
    if (lane >= o) { incl += v; inclg += vg; inclt += vt; }
  }
  if (lane == WAVE32 - 1) { s_find[wave] = incl; s_find[16 + wave] = inclg; s_tpre[kFuMaxLive - nw + wave] = inclt; }
  SC_BAR();
#if EXL3R4D_WGSTAMP
  if ((EXL3R4D_WGSTAMP & 64) && tid == 0) g_wgs_t[1][6144 + blockIdx.x][1] = __builtin_readsteadycounter();
#endif
  int base = 0, baseg = 0, baset = 0, nlive = 0, ug = 0, ntasks = 0;
  for (int w = 0; w < nw; w++) {
    const int ct = s_tpre[kFuMaxLive - nw + w];
    base += w < wave ? s_find[w] : 0;
    baseg += w < wave ? s_find[16 + w] : 0;
    baset += w < wave ? ct : 0;
    nlive += s_find[w];
    ug += s_find[16 + w];
    ntasks += ct;
  }
  SC_BAR();   // s_tpre's tail held the wave totals; the prefix below overwrites it
#if EXL3R4D_WGSTAMP
  if ((EXL3R4D_WGSTAMP & 64) && tid == 0) g_wgs_t[0][6144 + blockIdx.x][0] = __builtin_readsteadycounter();
#endif
  if (fast) {
#if EXL3R4D_GD_EARLY & 17
    int k = base + incl - cnt, kg = baseg + inclg - cntg, kt = baset + inclt - cntt;
#pragma unroll
    for (int i = 0; i < kScanP; i++)
      if (i < per && e0 + i < g0.n_expert && so[i + 1] > so[i]) {
        if (k < kFuMaxLive) {
          s_live[k] = (unsigned short)(e0 + i); s_gpre[k] = (unsigned short)kg; s_tpre[k] = kt; s_r0[k] = so[i];
#if EXL3R4D_GD_EARLY & 1
          s_psuh[0][k] = sp[i][0]; s_psuh[1][k] = sp[i][1];
#endif
        }
        ++k;
        kg += unit_ncb(g0, e0 + i);
        if (f.prep) kt += ptasks_o(i);
      }
#if EXL3R4D_GD_EARLY & 1
    if (tid < g0.T) s_srt[tid] = srt;
#endif
#endif
  } else {
#if EXL3R4D_GD_LPT
  for (int i = e0, k = base + incl - cnt, kg = baseg + inclg - cntg, kt = baset + inclt - cntt;
       i < e0 + per && i < g0.n_expert; i++) {
    const int e = lpt_e(i);
#else
  for (int e = e0, k = base + incl - cnt, kg = baseg + inclg - cntg, kt = baset + inclt - cntt;
       e < e0 + per && e < g0.n_expert; e++) {
#endif
    if (clamp_row(g0.off[e + 1], g0.T) > clamp_row(g0.off[e], g0.T)) {
      if (k < kFuMaxLive) { s_live[k] = (unsigned short)e; s_gpre[k] = (unsigned short)kg; s_tpre[k] = kt; }
#if EXL3R4D_GD_PROW
      if (k < kFuMaxLive) s_r0[k] = clamp_row(g0.off[e], g0.T);
#endif
      ++k;
      kg += unit_ncb(g0, e);
      if (f.prep) kt += ptasks(e);
    }
  }
  }
  if (tid == 0) {
    s_gpre[nlive < kFuMaxLive ? nlive : kFuMaxLive] = (unsigned short)ug;
    s_tpre[nlive < kFuMaxLive ? nlive : kFuMaxLive] = ntasks;
  }
  SC_BAR();
#if EXL3R4D_WGSTAMP
  if ((EXL3R4D_WGSTAMP & 64) && tid == 0) g_wgs_t[0][6144 + blockIdx.x][1] = __builtin_readsteadycounter();
#endif
#if EXL3R4D_GD_EARLY & 4
  // EARLY 4: the first unit ticket now, in flight across the prep (tid 0 keeps it in a register until the prep is
  // counted); pre_resolve hands it to every wave and, for a gate_up unit, requests its rows and planes before the poll
  // claim()'s first ticket under the same arrival rule (below): the gate_up counter's atomic issued now and its value
  // held, unread, by tid 0; a workgroup it leaves without a gate_up unit takes its down ticket at the handover
  int t_first = 0;
  if (tid == 0) t_first = s_find[34] < (ug + f.nwgp - 1) / (f.nwgp > 0 ? f.nwgp : 1) ? (int)atomicAdd(&ctr[0], 1u) : ug;
  auto first_ticket = [&]() -> int {   // tid 0 only
    return t_first < ug ? t_first : ug + (int)atomicAdd(&ctr[kFuDn], 1u);
  };
  bool pre = false, pre_lds = false;
  int pr0 = 0, pr1 = 0;
  Planes pw = {};
  auto pre_resolve = [&]() {
    if (tid == 0) s_find[32] = first_ticket();
    FU_BAR();
    pre_lds = true;
    const int t0 = __builtin_amdgcn_readfirstlane(s_find[32]);
    if (t0 < ug) {   // uniform
      int lo = 0, hi = nlive - 1;
      while (lo < hi) { const int mid = (lo + hi + 1) >> 1; if (s_gpre[mid] <= t0) lo = mid; else hi = mid - 1; }
      const int e = __builtin_amdgcn_readfirstlane((int)s_live[__builtin_amdgcn_readfirstlane(lo)]);
      pr0 = __builtin_amdgcn_readfirstlane(clamp_row(f.gu.off[e], f.gu.T));
      pr1 = __builtin_amdgcn_readfirstlane(clamp_row(f.gu.off[e + 1], f.gu.T));
      pw = planes_of(f.gu, e);
      pre = true;
    }
  };
#endif
#if EXL3R4D_WGSTAMP
  // bit 16 (prologue phases, P10-K2): the scan done (gate_up table's top slots, entry); the workgroup's own prep tasks
  // done and counted (same slot, exit); its first ticket known (down table, 256 slots lower, entry) and its first unit's
  // planes resolved, just before its K loop (same, exit)
  if ((EXL3R4D_WGSTAMP & 16) && tid == 0) g_wgs_t[1][kWgsMax - 1 - blockIdx.x][0] = __builtin_readsteadycounter();
#endif
  if (f.prep && ntasks > 0) {
    // PREP (prep_gu's work, a_rot 0): every row of every live run rotated into xr -- exactly the prep kernel's
    // rotation and store -- by tasks (row, matrix, 128-block) that waves claim one at a time from a ticket; a wave's
    // count goes in after its stores are visible, and every workgroup waits for all of them once. A claimed task is
    // done by a running wave that never waits while holding one, so the wait always ends (D18's argument).
    const int nlv = nlive < kFuMaxLive ? nlive : kFuMaxLive;
    const int wv = __builtin_amdgcn_readfirstlane(wave);
    int done = 0;
#if EXL3R4D_GD_PROW
    bool prow = false;
    {
#if EXL3R4D_GD_PROW == 2
      if (prow_on) {   // the rows were rotated at entry: count them and wait for every workgroup's
        __threadfence();
        FU_BAR();
        if (tid == 0 && prow_rows) atomicAdd(&ctr[kFuPd + 1], (unsigned)(prow_rows * 2 * (g0.cls[0].cols / 128)));
        if (tid == 0) fu_wait(&ctr[kFuPd + 1], (unsigned)ntasks, &ctr[kFuErr]);
        FU_BAR();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        prow = true;
      }
#else
      // ds41-exl3 fix: a slice stores 8 of its matrix's 128-blocks (sl % 4, + 4, ... + 28), so rows wider than 4096
      // (DeepSeek V4.1's 5120) take the ticket form below, which rotates every (row, matrix, block) task.
      if (EXL3R4D_FU_COLS_EQ(g0) && nw == 8 && g0.cls[0].cols <= 128 * 8 * 4) {   // uniform
        typedef const __attribute__((address_space(1))) v2u* gv2;
        const int blocks = g0.cls[0].cols / 128, per_row = 2 * blocks, nrows = ntasks / per_row;
        // A WAVE A TICKET, never a row a workgroup by blockIdx (the v1.0.0-v1.1.0 form, `q = blockIdx.x; q +=
        // gridDim.x`): that form gave rows to workgroups that may not be resident -- the grid is the card's whole
        // capacity and the engine runs other kernels beside this one (the shared expert's GEMMs, the all-reduce) -- while
        // every resident workgroup waited below for all rows: the wait ran to fu_wait's ~1.7 s give-up (the 2 s MTP
        // C=4 steps, the "hang" capped at 8 rows in v1.1.0). A ticket is taken by a running wave that never waits
        // while holding one (D18). Slice sl of row q is what wave sl did in the static form: matrix sl / 4, blocks
        // sl % 4, + 4, ...; same rotation and stores, bit-identical.
#if EXL3R4D_GD_EARLY & 2
        int tk = __builtin_amdgcn_readfirstlane(ptk);
#endif
        for (;;) {
#if EXL3R4D_GD_EARLY & 2
          if (tk >= nrows * 8) break;
          int nx = 0;
          if (lane == 0) nx = (int)atomicAdd(&ctr[kFuPd], 1u);   // the next ticket, in flight across this task
#else
          int tk = 0;
          if (lane == 0) tk = (int)atomicAdd(&ctr[kFuPd], 1u);
          tk = __builtin_amdgcn_readfirstlane(tk);
          if (tk >= nrows * 8) break;
#endif
          const int q = tk >> 3, sl = tk & 7, m = sl >> 2, kw = sl & 3;
          const int tq = q * per_row;
          int lo = 0, hi = nlv - 1;
          while (lo < hi) { const int mid = (lo + hi + 1) >> 1; if (s_tpre[mid] <= tq) lo = mid; else hi = mid - 1; }
          const int k = __builtin_amdgcn_readfirstlane(lo);
          const int e = __builtin_amdgcn_readfirstlane((int)s_live[k]);
          const int r = __builtin_amdgcn_readfirstlane(s_r0[k] + (tq - s_tpre[k]) / per_row);
          const gu8 xb = (gu8)(const unsigned char*)g0.x;
#if EXL3R4D_GD_EARLY & 1
          // the classes share K here (the branch's condition), so w.cols is either class's
          struct { int cols; } w = { g0.cls[0].cols };
          int t;
          gu8 sb;
          if (fast) {   // uniform
            t = __builtin_amdgcn_readfirstlane(s_srt[r]);
            sb = (gu8)(const unsigned char*)ptr_uniform(s_psuh[m][k]);
          } else {
            const Planes wp = planes_of(g0, e);
            t = __builtin_amdgcn_readfirstlane(g0.sorted[r]);
            sb = (gu8)(const unsigned char*)(m ? wp.suh1 : wp.suh);
          }
#else
          const Planes w = planes_of(g0, e);
          const int t = __builtin_amdgcn_readfirstlane(g0.sorted[r]);
#if EXL3R4D_SUHC
          const bool hit = __builtin_amdgcn_readfirstlane(suhc_ok(g0, e)) == 0xFFu;
          const gu8 sb = (gu8)(const unsigned char*)(hit ? suhc_vec(g0, e, m, w.cols) : (m ? w.suh1 : w.suh));
#else
          const gu8 sb = (gu8)(const unsigned char*)(m ? w.suh1 : w.suh);
#endif
#endif
          const size_t xrow = (size_t)(t < 0 ? 0 : min(t / g0.top_k, g0.n_tok - 1));
          v2u bx[8], bs[8];
#pragma unroll
          for (int b = 0; b < 8; b++) {   // unconditional: past the last block, the last block again
            const int kb = min(kw + b * 4, blocks - 1);
            bx[b] = *(gv2)(xb + (xrow * g0.x_pitch + kb * 128 + 4 * lane) * 2);
            bs[b] = *(gv2)(sb + (size_t)(kb * 128 + 4 * lane) * 2);
          }
#if EXL3R4D_SUHC
          if (g0.suhc && !hit) suhc_fill<8, 4>(g0, e, m, kw, blocks, w.cols, sl, lane, bs);   // wave-uniform
#endif
#pragma unroll
          for (int b = 0; b < 8; b++) {
            const int kb = kw + b * 4;
            if (kb < blocks) {   // wave-uniform
              const v2u o = t >= 0 ? rotate128_math(bx[b], bs[b], g0.x_bf16 == 0, lane) : (v2u)(0u);
              *(v2u*)((_Float16*)g0.xr + (size_t)r * g0.xr_pitch + (size_t)m * w.cols + kb * 128 + 4 * lane) = o;
            }
          }
          done += (blocks - kw + 3) / 4;   // this slice's blocks: the four slices of a matrix sum to `blocks`
#if EXL3R4D_GD_EARLY & 2
          tk = __builtin_amdgcn_readfirstlane(nx);
#endif
        }
        __threadfence();   // this wave's stores visible before its count
        if (lane == 0 && done) atomicAdd(&ctr[kFuPd + 1], (unsigned)done);
#if EXL3R4D_WGSTAMP
        if ((EXL3R4D_WGSTAMP & 16) && tid == 0) g_wgs_t[1][kWgsMax - 1 - blockIdx.x][1] = __builtin_readsteadycounter();
#endif
#if EXL3R4D_GD_EARLY & 4
        pre_resolve();   // the first unit's rows and planes in flight across the poll below
#endif
        if (tid == 0) fu_wait(&ctr[kFuPd + 1], (unsigned)ntasks, &ctr[kFuErr]);
        FU_BAR();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        prow = true;
      }
#endif
    }
#else
    constexpr bool prow = false;
#endif
    for (; !prow;) {
      int tk = 0;
      if (lane == 0) tk = (int)atomicAdd(&ctr[kFuPd], 1u);
      tk = __builtin_amdgcn_readfirstlane(tk);
      if (tk >= ntasks) break;
      int lo = 0, hi = nlv - 1;
      while (lo < hi) { const int mid = (lo + hi + 1) >> 1; if (s_tpre[mid] <= tk) lo = mid; else hi = mid - 1; }
      const int k = __builtin_amdgcn_readfirstlane(lo);
      const int e = __builtin_amdgcn_readfirstlane((int)s_live[k]);
      Planes w = planes_of(g0, e);
      const int blocks = w.cols / 128, per_row = 2 * blocks, local = tk - __builtin_amdgcn_readfirstlane(s_tpre[k]);
      const int i = local / per_row, rem = local - i * per_row, m = rem / blocks, blk = rem - m * blocks;
      const int r = clamp_row(g0.off[e], g0.T) + i;
      const v2u o = prep_rotate<2>(g0, w, r, m, blk, lane);
      *(v2u*)((_Float16*)g0.xr + (size_t)r * g0.xr_pitch + (size_t)m * w.cols + blk * 128 + 4 * lane) = o;
      ++done;
      if (EXL3R4D_GD_PX) {   // this task's rows visible, then counted for its expert
        __threadfence();
        if (lane == 0) atomicAdd(&ctr[kFuPd + 2 + k], 1u);
      }
    }
    (void)wv;
    if (!EXL3R4D_GD_PX && !prow) {
      __threadfence();
      if (lane == 0 && done) atomicAdd(&ctr[kFuPd + 1], (unsigned)done);
      if (tid == 0) fu_wait(&ctr[kFuPd + 1], (unsigned)ntasks, &ctr[kFuErr]);
      FU_BAR();
      __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    }
  }
#if EXL3R4D_WGSTAMP
  if ((EXL3R4D_WGSTAMP & 8) && threadIdx.x == 0) g_wgs_t[0][kWgsMax - 1 - blockIdx.x][1] = __builtin_readsteadycounter();
#endif
  const int ncb_dn = (f.dnd.y_cols + 127) / 128, npair = ncb_dn / 2, units = ug + nlive * npair;
  // Who may take gate_up units. Tickets go to whichever workgroups start first, and those sit 2-3 a WGP: at M=1
  // the 22 gate_up units then shared WGPs and ran 2-3x slower (30-42 us against the grid kernel's 15.9,
  // runs/p4b-s16). So a workgroup counts its arrival on its own WGP (HW_ID1 key) and only the first ag =
  // ceil(ug / nwgp) arrivals of each WGP take gate_up tickets (one counter, gate_up's units first); the others take
  // down tickets (a second counter) and wait there. Every gate_up unit is claimed by a workgroup that never waits
  // (it takes gate_up tickets until they run out, then down ones), so every waiter still progresses (D18).
  const int ag = (ug + f.nwgp - 1) / (f.nwgp > 0 ? f.nwgp : 1);
  bool gw = __builtin_amdgcn_readfirstlane(s_find[34]) < ag;   // this workgroup takes gate_up tickets (for now)
  auto claim = [&]() -> int {   // tid 0 only
    if (gw) {
      const int c = (int)atomicAdd(&ctr[0], 1u);
      if (c < ug) return c;
    }
    return ug + (int)atomicAdd(&ctr[kFuDn], 1u);
  };
#if EXL3R4D_GD_EARLY & 4
  if (!pre_lds) {   // the paths that did not hand the first ticket over before the wait
    if (tid == 0) s_find[32] = first_ticket();
    FU_BAR();
  }
#else
  if (tid == 0) s_find[32] = claim();
  FU_BAR();
#endif
  int t = __builtin_amdgcn_readfirstlane(s_find[32]);
  gw = gw && t < ug;
  FU_BAR();
#if EXL3R4D_WGSTAMP
  if ((EXL3R4D_WGSTAMP & 16) && tid == 0) g_wgs_t[0][kWgsMax - 257 - blockIdx.x][0] = __builtin_readsteadycounter();
  bool first_unit = true;
#endif
  typedef const __attribute__((address_space(4))) Exl3r4dFused* karg;
  karg pp = (karg)__builtin_amdgcn_kernarg_segment_ptr();
  if (t == 0) {  // the output rows no run covers (the grid's spare workgroups), every column block of y
    const Exl3r4dGemm dz = dn_view(f.gu, f.dnd);
    for (int cb = 0; cb < ncb_dn; ++cb) zero_dead_rows(dz, 0, 1, cb);
  }
  while (t < units) {
    if (tid == 0) next = claim();  // the next ticket, in flight across this unit
    asm volatile("" : "+s"(pp));
    const Exl3r4dFused& q = *(const Exl3r4dFused*)pp;
    if (t < ug) {  // gate_up unit t: the live expert whose prefix holds it
      const int tg = t;
      int lo = 0, hi = nlive - 1;
      while (lo < hi) { const int mid = (lo + hi + 1) >> 1; if (s_gpre[mid] <= tg) lo = mid; else hi = mid - 1; }
      // every coordinate made scalar by hand: values read back from LDS in a data-dependent search are not seen as
      // uniform, and the buffer descriptors built from them went through waterfall loops (K loop 1028 instr)
      const int k = __builtin_amdgcn_readfirstlane(lo);
      const int e = __builtin_amdgcn_readfirstlane((int)s_live[k]);
      const int g0k = __builtin_amdgcn_readfirstlane((int)s_gpre[k]), g1k = __builtin_amdgcn_readfirstlane((int)s_gpre[k + 1]);
      const int cb = tg - g0k;
      if (EXL3R4D_GD_PX && f.prep) {   // this expert's rows rotated: all its tasks counted (they hold earlier tickets)
        const unsigned need_p = (unsigned)__builtin_amdgcn_readfirstlane(s_tpre[k + 1] - s_tpre[k]);
        if (tid == 0) fu_wait(&ctr[kFuPd + 2 + k], need_p, &ctr[kFuErr]);
        __syncthreads();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
      }
      Unit un;
      un.e = e; un.cb = cb; un.ncb = g1k - g0k;
#if EXL3R4D_GD_EARLY & 4
      Planes w;
      if (pre) {   // uniform: the first unit, requested before the prep wait (the same ticket, the same expert)
        un.r0 = pr0;
        un.r1 = pr1;
        w = pw;
        pre = false;
      } else {
        un.r0 = __builtin_amdgcn_readfirstlane(clamp_row(q.gu.off[e], q.gu.T));
        un.r1 = __builtin_amdgcn_readfirstlane(clamp_row(q.gu.off[e + 1], q.gu.T));
        w = planes_of(q.gu, e);
      }
#else
      un.r0 = __builtin_amdgcn_readfirstlane(clamp_row(q.gu.off[e], q.gu.T));
      un.r1 = __builtin_amdgcn_readfirstlane(clamp_row(q.gu.off[e + 1], q.gu.T));
      Planes w = planes_of(q.gu, e);
#endif
      w.codes = (const unsigned*)uniform_ptr(w.codes);
      w.svh = (const _Float16*)uniform_ptr(w.svh);
      w.dn_suh = (const _Float16*)uniform_ptr(w.dn_suh);
      w.suh = (const _Float16*)uniform_ptr(w.suh);
      w.suh1 = (const _Float16*)uniform_ptr(w.suh1);
#if EXL3R4D_WGSTAMP
      if (EXL3R4D_WGSTAMP & 4) wgs_entry(1, tg);
      if ((EXL3R4D_WGSTAMP & 16) && first_unit && tid == 0)
        g_wgs_t[0][kWgsMax - 257 - blockIdx.x][1] = __builtin_readsteadycounter();
      first_unit = false;
#endif
      if constexpr (AP) {
        const int chunk = __builtin_amdgcn_readfirstlane(q.gu.chunk);
        for (int rc = un.r0; rc < un.r1; rc += chunk)
          moe_pass<4, 2, 2, true, false, 0, true>(q.gu, w, rc, un.r1, lds, 0, cb);
      } else if (EXL3R4D_GD_ABL & 4) {
      } else {
        for (int rc = un.r0; rc < un.r1; rc += (SW ? 8 : EXL3_BLOCK)) {   // SWK: 8 tokens a pass
          if constexpr (GSK == 2) moe_pass<4, 4, 2, false, false, 0, true>(q.gu, w, rc, un.r1, lds, 0, cb);
          else moe_pass<4, 2, 2, false, false, 0, true, EXL3R4D_FU_PF_GU, false, SW>(q.gu, w, rc, un.r1, lds, 0, cb);
        }
      }
#if EXL3R4D_WGSTAMP
      if (EXL3R4D_WGSTAMP & 2) wgs_exit(1, tg);
      // bit 32: gate_up unit tg's live expert (k + 1) in the down table's slot 4096 + tg
      if ((EXL3R4D_WGSTAMP & 32) && tid == 0 && tg < 2048) g_wgs_t[0][4096 + tg][0] = (unsigned long long)k + 1;
#endif
      __threadfence();   // h' visible device-wide before the count
      FU_BAR();
      if (tid == 0) atomicAdd(&ctr[2 + k], 1u);
    } else {  // down unit: expert k's column-block pair, a 4-wave half each
      const int d = t - ug, k = d / npair, pair = d - k * npair;
      const int e = __builtin_amdgcn_readfirstlane((int)s_live[k]);
      const unsigned need = (unsigned)__builtin_amdgcn_readfirstlane((int)s_gpre[k + 1] - (int)s_gpre[k]);
#if EXL3R4D_GD_EARLY & 8
      // EARLY 8: the unit's rows and planes requested before the wait for its gate_up units (in flight across the poll):
      // neither is written by this launch, so the acquire below does not have to order them
      const Exl3r4dGemm qdn = dn_view(q.gu, q.dnd);
      const int r0 = __builtin_amdgcn_readfirstlane(clamp_row(qdn.off[e], qdn.T));
      const int r1 = __builtin_amdgcn_readfirstlane(clamp_row(qdn.off[e + 1], qdn.T));
      Planes w = EXL3R4D_FU_DN_PLANES(qdn, e);
      if (tid == 0) fu_wait(&ctr[2 + k], need, &ctr[kFuErr]);
      FU_BAR();
      __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
#else
#if EXL3R4D_WGSTAMP
      // bit 32 (P10-K5, the down phase): down unit d's ticket in hand and its wait over, in the gate_up table's slots
      // 4096 + d, its expert and the gate_up units it waits for (k | need << 16) in that slot's hw word
      if ((EXL3R4D_WGSTAMP & 32) && tid == 0 && d < 2048) {
        g_wgs_t[1][4096 + d][0] = __builtin_readsteadycounter();
        g_wgs_hw[1][4096 + d] = (unsigned)k | (need << 16);
      }
#endif
      if (tid == 0 && !(EXL3R4D_GD_ABL & 1)) fu_wait(&ctr[2 + k], need, &ctr[kFuErr]);
      FU_BAR();
      // every wave acquires: in WGP mode a workgroup's waves sit on two CUs with their own L0 caches
      __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
#if EXL3R4D_WGSTAMP
      if ((EXL3R4D_WGSTAMP & 32) && tid == 0 && d < 2048) g_wgs_t[1][4096 + d][1] = __builtin_readsteadycounter();
#endif
      const Exl3r4dGemm qdn = dn_view(q.gu, q.dnd);
      const int r0 = __builtin_amdgcn_readfirstlane(clamp_row(qdn.off[e], qdn.T));
      const int r1 = __builtin_amdgcn_readfirstlane(clamp_row(qdn.off[e + 1], qdn.T));
      Planes w = EXL3R4D_FU_DN_PLANES(qdn, e);
#endif
      w.codes = (const unsigned*)uniform_ptr(w.codes);
      w.svh = (const _Float16*)uniform_ptr(w.svh);
      w.suh = (const _Float16*)uniform_ptr(w.suh);
      w.suh1 = (const _Float16*)uniform_ptr(w.suh1);
      w.dn_suh = nullptr;
      const int part = __builtin_amdgcn_readfirstlane(tid / (nt / 2)), hw = nt / 2 / WAVE32;
#if EXL3R4D_WGSTAMP
      if (EXL3R4D_WGSTAMP & 4) wgs_entry(0, d);
      if ((EXL3R4D_WGSTAMP & 16) && first_unit && tid == 0)
        g_wgs_t[0][kWgsMax - 257 - blockIdx.x][1] = __builtin_readsteadycounter();
      first_unit = false;
#endif
      for (int rc = r0; rc < r1 && !(EXL3R4D_GD_ABL & 2); rc += (SW ? 8 : EXL3_BLOCK))
        moe_pass<4, 2, 1, false, false, 0, true, EXL3R4D_FU_PF_DN, false, SW>(qdn, w, rc, r1, lds + part * 2048, 0, 2 * pair + part, true,
                                                                 part * hw);
#if EXL3R4D_WGSTAMP
      if (EXL3R4D_WGSTAMP & 2) wgs_exit(0, d);
#endif
    }
    if (tid == 0) s_find[33] = next;
    FU_BAR();
    t = __builtin_amdgcn_readfirstlane(s_find[33]);
    gw = gw && t < ug;
    FU_BAR();
  }
  if (tid == 0 && atomicAdd(&ctr[1], 1u) == EXL3R4D_FU_NWG(f) - 1) {  // the last to leave: zero the block
    for (int j = 0; j < 2 + nlive && j < 2 + kFuMaxLive; ++j) __atomic_store_n(&ctr[j], 0u, __ATOMIC_RELAXED);
    __atomic_store_n(&ctr[kFuDn], 0u, __ATOMIC_RELAXED);
    for (int j = 0; j < 256; ++j) __atomic_store_n(&ctr[kFuArr + j], 0u, __ATOMIC_RELAXED);
    __atomic_store_n(&ctr[kFuPd], 0u, __ATOMIC_RELAXED);
    __atomic_store_n(&ctr[kFuPd + 1], 0u, __ATOMIC_RELAXED);
    if (EXL3R4D_GD_PX)
      for (int j = 0; j < nlive && j < kFuMaxLive; ++j) __atomic_store_n(&ctr[kFuPd + 2 + j], 0u, __ATOMIC_RELAXED);
  }
