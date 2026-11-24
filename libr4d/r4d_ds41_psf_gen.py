#!/usr/bin/env python3
# r4d_ds41_psf_gen.py -- lever PSF W1 (DRAFTER track rounds 166-168): the bodies of the DSpark attention window's phases, generated
# at BUILD time from libr4d's own sources into the build tree's r4d_ds41_psf_body.inc (CMakeLists.txt), so the window unit
# (r4d_ds41_psf.hip) runs the library's arithmetic line for line and can never drift from it. Copied VERBATIM:
#   r4d_ds41_wmk.hip   the unit's anonymous-namespace section up to gg_launch_wk_t (GgWkArgs, the Wq decoders' use, gg_wk_kernel =
#                      G1 and gg_wk3_kernel = G2, every helper above them);
#   r4d_model_bf16.hip kWave, block_sum, act_f32, rmsnorm_body;
#   r4d_ds41_elem.hip  rope_rows_kernel; the unit's device math (after `using namespace r4d_ds41q;` up to the host-side checks), the
#                      mhc_mix region (kMixCols .. mix_finish_kernel) and rope_rt8_kernel (namespace psfe).
# The ONLY changes, each asserted below: a kernel becomes a __device__ body whose block index comes from the caller (blockIdx.{x,y}
# -> vb.{x,y}, gridDim.y -> vgy; rmsnorm_body's row -> vrow), the dynamic LDS pointer is passed in (the `extern __shared__` line
# dropped; the LDS split's static array -> a pointer into it), R4D_IKA_ENTRY dropped (the window kernel has its own). A phase's
# outputs therefore equal the library launch's byte for byte (rule A; checked on a card against the chain: drafter kit/psf/psf.cpp
# order W, and rad-kbench through the op's `replaces`).
# An anchor that moves fails the build here, not silently in the window.
# usage: r4d_ds41_psf_gen.py LIBR4D_DIR OUT.inc
import re, sys
src, out = sys.argv[1], sys.argv[2]
w = open(f"{src}/r4d_ds41_wmk.hip").read().split("\n")
m = open(f"{src}/r4d_model_bf16.hip").read().split("\n")
def find(lines, pred, start=0, what=""):
    for i in range(start, len(lines)):
        if pred(lines[i]): return i
    raise SystemExit(f"anchor not found: {what}")
ns = find(w, lambda s: s == "namespace {", 0, "namespace {")
nse = find(w, lambda s: s.startswith("}  // namespace"), ns + 1, "namespace end")
lt = find(w, lambda s: s.startswith("int gg_launch_wk_t("), ns, "gg_launch_wk_t")
assert lt < nse
cut = lt
while not w[cut].startswith("template <int T>"): cut -= 1   # the launcher's template line (its comment sits between)
body = w[ns + 1:cut]
txt = "\n".join(body)
def kernel_to_body(txt, name, newname):
    sig = f"__global__ __launch_bounds__(256) void {name}(GgWkArgs A) {{ R4D_IKA_ENTRY();"
    assert txt.count(sig) == 1, (name, txt.count(sig))
    i0 = txt.index(sig)
    # the kernel's extent: from its signature to the next top-level '}' line (the bodies end with "\n}\n")
    i1 = txt.index("\n}\n", i0) + 3
    k = txt[i0:i1]
    nb = k.count("blockIdx")
    k = k.replace(sig, f"__device__ __forceinline__ void {newname}(const GgWkArgs A, const PsfVb vb, uint8_t* gg_smem) {{")
    sm = "    extern __shared__ __attribute__((aligned(16))) uint8_t gg_smem[];\n"
    assert k.count(sm) == 1, name
    k = k.replace(sm, "")
    k = re.sub(r"blockIdx\.([xy])", r"vb.\1", k)
    assert "blockIdx" not in k and "gridDim" not in k, name
    return txt[:i0] + k + txt[i1:], nb
txt, n1 = kernel_to_body(txt, "gg_wk_kernel", "gg_wk_body")
txt, n3 = kernel_to_body(txt, "gg_wk3_kernel", "gg_wk3_body")
# the rmsnorm row body (r4d_model_bf16.hip), verbatim but for the row index
k0 = find(m, lambda s: s.startswith("constexpr uint32_t kWave "), 0, "kWave")
b0 = find(m, lambda s: s.startswith("__device__ __forceinline__ float block_sum("), k0, "block_sum")
b1 = find(m, lambda s: s == "}", b0, "block_sum end") + 1
bs = m[k0] + "\n" + "\n".join(m[b0 - 1:b1])
assert m[b0 - 1].startswith("template <uint32_t NW>")
a0 = find(m, lambda s: s.startswith("__device__ __forceinline__ float act_f32(uint16_t v)"), 0, "act_f32")
r0 = find(m, lambda s: s.startswith("__device__ __forceinline__ void rmsnorm_body("), a0, "rmsnorm_body")
r1 = find(m, lambda s: s == "}", r0, "rmsnorm_body end") + 1
rb = "\n".join(m[a0:a0 + 2]) + "\n" + "\n".join(m[r0 - 1:r1])
assert rb.count("const uint32_t m = blockIdx.x;") == 1
rb = rb.replace("void rmsnorm_body(", "void psf_rmsnorm_body(const uint32_t vrow, ")
rb = rb.replace("const uint32_t m = blockIdx.x;", "const uint32_t m = vrow;")
assert "blockIdx" not in rb
# round 166b: the q rope (r4d_ds41_elem.hip rope_rows_kernel, ds41_rope_rows), verbatim but for the block index and grid.y
e = open(f"{src}/r4d_ds41_elem.hip").read().split("\n")
q0 = find(e, lambda s: s.startswith("__global__ __launch_bounds__(256) void rope_rows_kernel("), 0, "rope_rows_kernel")
q1 = find(e, lambda s: s == "}", q0, "rope_rows_kernel end") + 1
rr = "\n".join(e[q0:q1])
nrr = rr.count("blockIdx") + rr.count("gridDim")
rr = rr.replace("__global__ __launch_bounds__(256) void rope_rows_kernel(", "__device__ __forceinline__ void psf_rope_rows_body(const PsfVb vb, const unsigned vgy, ")
assert rr.count(" R4D_IKA_ENTRY();") == 1
rr = rr.replace(" R4D_IKA_ENTRY();", "")
rr = re.sub(r"blockIdx\.([xy])", r"vb.\1", rr).replace("gridDim.y", "vgy")
assert "blockIdx" not in rr and "gridDim" not in rr
# round 167 (the W1 o segment): r4d_ds41_elem.hip's device math (after `using namespace r4d_ds41q;` up to the host-side checks), the
# mhc_mix region (kMixCols .. mix_finish_kernel: mix_chunk, MixOut, MixPre, mix_pre, mix_finish, kMixSteps, mix_split_kernel,
# mix_finish_row, mix_finish_kernel) and rope_rt8_kernel, verbatim; mix_split_kernel and rope_rt8_kernel become __device__ bodies
# (blockIdx -> vb, gridDim.y -> vgy, R4D_IKA_ENTRY dropped); mix_finish_kernel stays a kernel (the S order's own launch).
u0 = find(e, lambda s: s == "using namespace r4d_ds41q;", 0, "using namespace r4d_ds41q") + 1
u1 = find(e, lambda s: s.startswith("/* ==================================================================== host-side operand checks"), u0, "host-side checks")
emath = "\n".join(e[u0:u1])
x0 = find(e, lambda s: s == "constexpr int kMixCols = 1024;", 0, "kMixCols")
x1 = find(e, lambda s: s.startswith("// Without scratch: one wave a row"), x0, "mix_fused comment")
mx = "\n".join(e[x0:x1])
sig_ms = "__global__ __launch_bounds__(32 * WV) void mix_split_kernel("
assert mx.count(sig_ms) == 1
i0 = mx.index(sig_ms); i1 = mx.index("\n}\n", i0) + 3
k = mx[i0:i1]
nms = k.count("blockIdx") + k.count("gridDim")
assert k.count(" R4D_IKA_ENTRY();") == 1
k = k.replace(sig_ms, "__device__ __forceinline__ void psf_mix_split_body(const PsfVb vb, const unsigned vgy, ").replace(" R4D_IKA_ENTRY();", "")
k = re.sub(r"blockIdx\.([xy])", r"vb.\1", k).replace("gridDim.y", "vgy")
assert "blockIdx" not in k and "gridDim" not in k
mx = mx[:i0] + k + mx[i1:]
# the LDS split (lever MXS, not served) is dropped: the window never takes it
sig_ml = "template <int HC, int R, int WV, int TS>\n__global__ __launch_bounds__(32 * WV) void mix_split_lds_kernel("
assert mx.count(sig_ml) == 1
j0 = mx.index(sig_ml); j1 = mx.index("\n}\n", j0) + 3
# round 167e: the LDS split (lever MXS's body, the stock split's partials) as a __device__ body with its staging rows in the window's
# dynamic LDS (the `__shared__ sh[R][kMixCols]` line -> a pointer into smem): blockIdx -> vb, gridDim.y -> vgy, R4D_IKA_ENTRY dropped
kl = mx[j0:j1]
nml = kl.count("blockIdx") + kl.count("gridDim")
kl = kl.replace("__global__ __launch_bounds__(32 * WV) void mix_split_lds_kernel(", "__device__ __forceinline__ void psf_mix_split_lds_body(const PsfVb vb, const unsigned vgy, uint8_t* smem, ")
assert kl.count(" R4D_IKA_ENTRY();") == 1
kl = kl.replace(" R4D_IKA_ENTRY();", "")
shl = "    __shared__ __align__(16) uint16_t sh[R][kMixCols];   // 16-byte stores below (DECODE pre-review W48 note 1)\n"
assert kl.count(shl) == 1
kl = kl.replace(shl, "    uint16_t (*sh)[kMixCols] = reinterpret_cast<uint16_t (*)[kMixCols]>(smem);   /* psf: the window's dynamic LDS */\n")
kl = re.sub(r"blockIdx\.([xy])", r"vb.\1", kl).replace("gridDim.y", "vgy")
assert "blockIdx" not in kl and "gridDim" not in kl
mx = mx[:j0] + kl + mx[j1:]
r80 = find(e, lambda s: s.startswith("__global__ __launch_bounds__(256) void rope_rt8_kernel("), 0, "rope_rt8_kernel")
r81 = find(e, lambda s: s == "}", r80, "rope_rt8_kernel end") + 1
r8 = "\n".join(e[r80:r81])
nr8 = r8.count("blockIdx") + r8.count("gridDim")
assert r8.count(" R4D_IKA_ENTRY();") == 1
r8 = r8.replace("__global__ __launch_bounds__(256) void rope_rt8_kernel(", "__device__ __forceinline__ void psf_rope_rt8_body(const PsfVb vb, const unsigned vgy, ").replace(" R4D_IKA_ENTRY();", "")
r8 = re.sub(r"blockIdx\.([xy])", r"vb.\1", r8).replace("gridDim.y", "vgy")
assert "blockIdx" not in r8 and "gridDim" not in r8
with open(out, "w") as f:
    f.write("// GENERATED by r4d_ds41_psf_gen.py from %s -- do not edit (gg_wk_kernel %d / gg_wk3_kernel %d blockIdx uses -> vb)\n" % (src, n1, n3))
    f.write("struct PsfVb { int x, y; };\n")
    f.write("namespace {\n" + txt + "\n}  // namespace\n")
    f.write("// ---- r4d_model_bf16.hip kWave + block_sum + act_f32 + rmsnorm_body, verbatim but for the row index\nnamespace psfn {\n")
    f.write(bs + "\n" + rb + "\n")
    f.write("// ---- r4d_ds41_elem.hip rope_rows_kernel, verbatim but for the block index / grid.y (%d uses)\nusing r4d_ds41q::ds_bf; using r4d_ds41q::ds_bf16;\n" % nrr + rr + "\n}  // namespace psfn\n")
    f.write("// ---- round 167: r4d_ds41_elem.hip's device math + the mhc_mix region (mix_split_kernel %d uses -> vb / vgy) + rope_rt8_kernel (%d uses), verbatim\n"
            "namespace psfe {\nusing namespace r4d_ds41q;\n" % (nms, nr8) + emath + "\n" + mx + "\n" + r8 + "\n}  // namespace psfe\n")
print("ok", out, "lines", len(txt.split("\n")), "gg_wk blockIdx", n1, "gg_wk3 blockIdx", n3)
