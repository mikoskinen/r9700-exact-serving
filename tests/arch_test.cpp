/* arch_test.cpp -- the declared graph of the architecture plugins, asserted statically.
 *
 * No GPU, no model file, no core. With two-phase construction (spec §3) the whole model is known
 * between declare and plan, so a unit test can check what a plugin declares. A fake builder
 * records every decl_weight, decl_buffer, decl_op, buffer use and name-map call, and a fake RadCtx
 * records every issue, so the run phase's order and operands are checked too.
 *
 * The fake is deliberately not core/build/'s RadBuilder: a defect there must not fail this test,
 * and a plugin that only works against one builder has an undeclared dependency.
 */
#define RAD_ARCH_NO_EXPORTS 1

#include "arch_fakes.h"

#include <array>
#include <dlfcn.h>
#include <sstream>
#include <thread>

/* ==================================================================== the plugin under test */
#include "../arch/qwen35_bf16/qwen35_bf16.cpp"
/* The production architecture, for its sizing declare (RadBuildCtx::shape_probe). */
#include "../arch/qwen4exp_fp8/qwen4exp_fp8.cpp"
#include "../arch/qwen4exp_fp8/qfn_layers.h"   /* Qwen tp8 S1: a node's layer ranges (host arithmetic) */
/* The LLaMA family, for how it reads its rotary scaling. */
#include "../arch/llama_fp8/llama_fp8.cpp"
/* LFM2, for its own layer schedule and short convolution. */
#include "../arch/lfm2_bf16/lfm2_bf16.cpp"
/* Gemma 4 dense: two attention classes (sliding-window + proportional-RoPE global) on one stream. */
#include "../arch/gemma4_bf16/gemma4_bf16.cpp"
/* The bf16 / fp8-expert Gemma 4 plugin: the 26B-A4B's dense and routed arms side by side. */
#include "../arch/gemma3/gemma3.cpp"
#include "../arch/gemma4/gemma4.cpp"
/* Qwen3-ASR: a Whisper-style audio tower over a dense Qwen3 decoder. */
#include "../arch/qwen3asr_bf16/qwen3asr_bf16.cpp"
/* Unlimited-OCR: the Llama-MoE decoder and its DeepEncoder tower (SAM + CLIP). */
#include "../arch/unlimitedocr_bf16/unlimitedocr_bf16.cpp"
/* The PLE block alone: no architecture here declares it, and what its step() hands the two
 * windowed ops is its own contract (rad_block_ple.h). */
#include <arch/rad_block_ple.h>
/* Qwen3.5 / 3.6 / 3.8 with block-fp8 weights, dense and routed: one source built twice under
 * three macros, as arch/qwen35moe_fp8 builds it. */
#include "../arch/qwen35_fp8/qwen35_fp8.cpp"
#undef QWEN35_MOE
#undef QWEN35_NS
#undef QWEN35_ARCH_ID
#include "../arch/qwen35moe_fp8/qwen35moe_fp8.cpp"
/* The same source a third time, as qwen35_w8a8: the int8 trunk. */
#undef QWEN35_MOE
#undef QWEN35_W8A8
#undef QWEN35_NS
#undef QWEN35_ARCH_ID
#include "../arch/qwen35_w8a8/qwen35_w8a8.cpp"
/* Tencent Hy-Memory: FP8 full attention with Q/K norm and sigmoid-correction MoE. */
#include "../arch/hyv3_fp8/hyv3_fp8.cpp"
#include "../arch/hyv3_bf16/hyv3_bf16.cpp"
#include "../arch/hyv3_gguf/hyv3_gguf.cpp"
#include "hyv3_bf16_fixture.h"
/* The LLaMA family from a dense checkpoint: llama_fp8 under its other descriptor. */
#undef LLAMA_DENSE_SRC
#undef LLAMA_NS
#undef LLAMA_QUANT
#include "../arch/llama_dense_fp8/llama_dense_fp8.cpp"
/* EmbeddingGemma 2: a pooled encoder with no logits. */
#include "../arch/embgemma2/embgemma2.cpp"
/* Nomic BERT: a pooled encoder with dense and routed post-norm layers. */
#include "../arch/nomicbert/nomicbert.cpp"
/* Qwen-Image 2.1: a generator conditioned by Qwen3-VL. */
#include "../arch/qwenimage21/qwenimage21.cpp"
/* Anima: a cross-attention generator conditioned through two tokenizers. */
#include "../arch/anima/anima.cpp"
/* Krea 2: a generator conditioned on twelve tapped layers of Qwen3-VL. */
#include "../arch/krea2/krea2.cpp"

/* ==================================================================== fixtures and helpers */
namespace {

/* Qwen3.8-27B's shape cut to eight layers, so failures stay readable. Eight is the smallest count
 * that exercises the alternation twice: with full_attention_interval 4, layers 3 and 7 are full
 * attention and the other six gated delta net, the 64-layer model's 1:3 ratio.
 *
 * head_dim is 256 while n_embd / n_head is 213, so using the latter would be caught. */
const char* k_keys[] = {
    "qwen35.full_attention_interval",
    "qwen35.rope.dimension_count",
    "qwen35.ssm.state_size",
    "qwen35.ssm.group_count",
    "qwen35.ssm.time_step_rank",
    "qwen35.ssm.inner_size",
    "qwen35.ssm.conv_kernel",
};
const char* k_vals[] = { "4", "64", "128", "16", "48", "6144", "4" };

RadModelMeta qwen35_meta() {
    RadModelMeta m{};
    m.arch_id     = "qwen35";
    m.name        = "test-qwen35-27b";
    m.quant       = "bf16";
    m.n_layers    = 8;
    m.n_embd      = 5120;
    m.n_head      = 24;
    m.n_head_kv   = 4;
    m.head_dim    = 256;
    m.n_ff        = 17408;
    m.n_vocab     = 248320;
    m.n_ctx_train = 262144;
    m.rms_eps     = 1e-6f;
    m.rope_theta  = 1e7f;
    m.rope_scale  = 1.0f;
    m.n_kv        = (int)(sizeof(k_keys) / sizeof(k_keys[0]));
    m.kv_key      = k_keys;
    m.kv_val      = k_vals;
    return m;
}

/* Gemma 4 31B's text geometry cut to twelve layers, the smallest count with two global layers at
 * (l + 1) % 6 == 0 (layers 5 and 11) over ten sliding ones, the model's 5:1 ratio. head_dim 256 is
 * the sliding width; the global class's 512 width and 4 heads are header keys the plugin must
 * read, not RadModelMeta fields. */
const char* k_gem4_keys[] = {
    "sliding_window",
    "global_head_dim",
    "num_global_key_value_heads",
    "rope_parameters.sliding_attention.rope_theta",
    "rope_parameters.full_attention.rope_theta",
    "rope_parameters.full_attention.partial_rotary_factor",
    "num_kv_shared_layers",
    "final_logit_softcapping",
    "full_attention_interval",
    "attention_k_eq_v",
};
const char* k_gem4_vals[] = { "1024", "512", "4", "10000", "1000000", "0.25", "0", "30", "6", "1" };

RadModelMeta gemma4_meta() {
    RadModelMeta m{};
    m.arch_id     = "gemma4";
    m.name        = "test-gemma4-31b";
    m.quant       = "bf16";
    m.n_layers    = 12;
    m.n_embd      = 5376;
    m.n_head      = 32;
    m.n_head_kv   = 16;
    m.head_dim    = 256;
    m.n_ff        = 21504;
    m.n_vocab     = 262144;
    m.n_ctx_train = 262144;
    m.rms_eps     = 1e-6f;
    m.rope_theta  = 1e6f;
    m.rope_scale  = 1.0f;
    m.n_kv        = (int)(sizeof(k_gem4_keys) / sizeof(k_gem4_keys[0]));
    m.kv_key      = k_gem4_keys;
    m.kv_val      = k_gem4_vals;
    return m;
}

/* The same twelve layers with Gemma's assistant head merged under `draft.` as
 * `rad-convert --draft-model` writes it: the head's config flattened, its text config under
 * `draft.text_config.`. The 31B's head: width 1024, four layers (three sliding, one full), the
 * trunk's head geometry and window, and its own 262144-row tied table. */
const char* k_gem4d_keys[] = {
    "sliding_window", "global_head_dim", "num_global_key_value_heads",
    "rope_parameters.sliding_attention.rope_theta", "rope_parameters.full_attention.rope_theta",
    "rope_parameters.full_attention.partial_rotary_factor", "num_kv_shared_layers",
    "final_logit_softcapping", "full_attention_interval", "attention_k_eq_v",
    "draft.architectures", "draft.backbone_hidden_size", "draft.use_ordered_embeddings",
    "draft.text_config.hidden_size", "draft.text_config.num_hidden_layers",
    "draft.text_config.layer_types", "draft.text_config.num_attention_heads",
    "draft.text_config.num_key_value_heads", "draft.text_config.num_global_key_value_heads",
    "draft.text_config.head_dim", "draft.text_config.global_head_dim",
    "draft.text_config.intermediate_size", "draft.text_config.sliding_window",
    "draft.text_config.vocab_size", "draft.text_config.rms_norm_eps",
    "draft.text_config.rope_parameters.sliding_attention.rope_theta",
    "draft.text_config.rope_parameters.full_attention.rope_theta",
    "draft.text_config.rope_parameters.full_attention.partial_rotary_factor",
};
const char* k_gem4d_vals[] = {
    "1024", "512", "4", "10000", "1000000", "0.25", "0", "30", "6", "1",
    "Gemma4AssistantForCausalLM", "5376", "0",
    "1024", "4",
    "sliding_attention sliding_attention sliding_attention full_attention", "32",
    "16", "4",
    "256", "512",
    "8192", "1024",
    "262144", "1e-06",
    "10000", "1000000", "0.25",
};

RadModelMeta gemma4_draft_meta() {
    RadModelMeta m = gemma4_meta();
    m.n_kv   = (int)(sizeof(k_gem4d_keys) / sizeof(k_gem4d_keys[0]));
    m.kv_key = k_gem4d_keys;
    m.kv_val = k_gem4d_vals;
    return m;
}

/* The gated attention layer's ops, listed once for every test.
 *
 * The fused qk_norm_rope_gate is not declared: its schema requires a precomputed cos/sin table
 * rather than theta, and this plugin has none (see rad_block_attn_gated.h). Declaring it with
 * parameters its schema lacks would fail declare outright rather than fall back to the four ops it
 * stands for. */
std::vector<std::string> attn_layer_ops(bool tp) {
    std::vector<std::string> v = { "rmsnorm", "gemm_nt", "gemm_nt", "gemm_nt" };
    v.push_back("rmsnorm"); v.push_back("rmsnorm");
    v.push_back("rope");    v.push_back("rope");
    v.push_back("attn_paged");
    v.push_back("kv_store");
    v.push_back("sigmoid");
    v.push_back("mul");
    v.push_back("gemm_nt");
    if (tp) v.push_back("all_reduce");
    v.push_back("add");
    return v;
}

std::vector<std::string> gdn_layer_ops(bool tp) {
    std::vector<std::string> v = { "rmsnorm", "gemm_nt", "gemm_nt",
                                   "gdn_conv_prep", "gdn_kkt_solve", "gdn_chunk_scan",
                                   "gdn_gated_rmsnorm",
                                   "gdn_conv_update", "gdn_recurrent_update",
                                   "gemm_nt" };
    if (tp) v.push_back("all_reduce");
    v.push_back("add");
    return v;
}

std::vector<std::string> mlp_ops(bool tp) {
    std::vector<std::string> v = { "rmsnorm", "gemm_nt", "silu_mul", "gemm_nt" };
    if (tp) v.push_back("all_reduce");
    v.push_back("add");
    return v;
}

void append(std::vector<std::string>& v, const std::vector<std::string>& t) {
    v.insert(v.end(), t.begin(), t.end());
}

/* The whole declared program for the 8-layer fixture: layers 3 and 7 are full attention. */
std::vector<std::string> program_ops(bool tp) {
    std::vector<std::string> v = { "embed_lookup" };
    /* The embedding table is vocab-sharded: a rank gathers only ids in its slice and zero-fills
     * the rest, and this collective sums the ranks into x. Hence 2 all_reduces per layer plus
     * one. */
    if (tp) v.push_back("all_reduce");
    for (int l = 0; l < 8; ++l) {
        if ((l + 1) % 4 == 0) append(v, attn_layer_ops(tp));
        else                  append(v, gdn_layer_ops(tp));
        append(v, mlp_ops(tp));
    }
    v.push_back("rmsnorm");
    /* gather_rows before the lm_head: the sampler needs one row per sequence, and the widest GEMM
     * over every prefill token would be n_tok/n_seq times the work and an 8 GiB logits buffer
     * (docs/OPS.md). */
    v.push_back("gather_rows");
    v.push_back("logits_gemm");
    return v;
}

}  /* namespace */

/* ==================================================================== tests */

TEST(declare_is_a_qwen35_trunk) {
    RadBuilder b;
    RadModelMeta meta = qwen35_meta();
    RadBuildCtx  ctx  = build_ctx();
    CHECK_OK(qwen35_bf16::declare(&b, &meta, &ctx));

    CHECK_EQ(join(op_names(b)), join(program_ops(/*tp=*/false)));

    /* Six gated delta net layers to two full attention ones, the interval's 1:3 ratio. */
    CHECK_EQ(count_op(b, "gdn_chunk_scan"), 6);
    CHECK_EQ(count_op(b, "attn_paged"), 2);
    /* The fused gate op is not declared (see attn_layer_ops), so each attention layer runs two
     * per-head rmsnorms and two ropes instead. */
    CHECK_EQ(count_op(b, "qk_norm_rope_gate"), 0);
    CHECK_EQ(count_op(b, "rope"), 4);
    /* One MLP per layer, the same block for both layer kinds. */
    CHECK_EQ(count_op(b, "silu_mul"), 8);
}

TEST(qwen35_bf16_yarn_reaches_every_text_rotary_op) {
    RadModelMeta meta = qwen35_meta();
    std::vector<const char*> keys(meta.kv_key, meta.kv_key + meta.n_kv);
    std::vector<const char*> vals(meta.kv_val, meta.kv_val + meta.n_kv);
    keys.insert(keys.end(), {"rope_parameters.rope_type", "rope_parameters.factor",
                            "rope_parameters.original_max_position_embeddings"});
    vals.insert(vals.end(), {"yarn", "2", "262144"});
    meta.n_kv = (int)keys.size(); meta.kv_key = keys.data(); meta.kv_val = vals.data();
    RadBuildCtx ctx = build_ctx();
    RadBuilder b;
    CHECK_OK(qwen35_bf16::declare(&b, &meta, &ctx));
    int rotary = 0;
    for (const auto& op : b.ops) if (op.op == "rope") {
        ++rotary;
        int found = 0;
        for (const auto& p : op.p) {
            if (p.key == "yarn_factor") { CHECK_EQ(p.dval, 2.0); ++found; }
            if (p.key == "yarn_magnitude") { CHECK_NEAR(p.dval, 1.069314718, 1e-7); ++found; }
            if (p.key == "scale") CHECK_EQ(p.dval, 1.0);
        }
        CHECK_EQ(found, 2);
    }
    CHECK_EQ(rotary, 4);
    vals[vals.size()-2] = "nan";
    RadBuilder invalid;
    CHECK_EQ(qwen35_bf16::declare(&invalid, &meta, &ctx), RAD_E_INVAL);
}

/* The LLaMA family reads rotary scaling through the same reader. Llama 3.1's `rope_type: llama3`
 * with factor 8, read as a bare factor, would be a linear position divide by 8, so it is refused
 * by name at declare. Linear stays linear and YaRN reaches the rope op. */
TEST(llama_reads_its_rotary_scaling_by_type) {
    auto declare = [](const char* type, const char* factor, RadBuilder* b) {
        const char* keys[] = {"rope_scaling.rope_type", "rope_scaling.factor",
                              "rope_scaling.original_max_position_embeddings"};
        const char* vals[] = {type, factor, "8192"};
        RadModelMeta m{};
        m.arch_id = "llama"; m.name = "test-llama"; m.quant = "fp8_e4m3";
        m.n_layers = 2; m.n_embd = 1024; m.n_head = 8; m.n_head_kv = 2; m.head_dim = 128;
        m.n_ff = 2048; m.n_vocab = 32000; m.n_ctx_train = 8192;
        m.rms_eps = 1e-5f; m.rope_theta = 5e5f; m.rope_scale = 1.0f;
        m.n_kv = type ? 3 : 0; m.kv_key = keys; m.kv_val = vals;
        RadBuildCtx c = build_ctx();
        return llama_fp8::declare(b, &m, &c);
    };
    for (const char* refused : {"llama3", "longrope", "dynamic"}) {
        RadBuilder b;
        CHECK_EQ(declare(refused, "8", &b), RAD_E_UNSUPPORTED);
    }
    {
        RadBuilder b;
        CHECK_OK(declare("linear", "2", &b));
        CHECK(count_op(b, "rope") > 0);
        for (const auto& op : b.ops) if (op.op == "rope") {
            CHECK_EQ(pflt(&op, "scale"), 2.0);
            CHECK(!param(&op, "yarn_factor"));
        }
    }
    {
        RadBuilder b;
        CHECK_OK(declare("yarn", "4", &b));
        CHECK(count_op(b, "rope") > 0);
        for (const auto& op : b.ops) if (op.op == "rope") {
            CHECK_EQ(pflt(&op, "scale"), 1.0);
            CHECK_EQ(pflt(&op, "yarn_factor"), 4.0);
        }
    }
    {
        RadBuilder b;
        CHECK_OK(declare(nullptr, "", &b));
        for (const auto& op : b.ops) if (op.op == "rope") {
            CHECK_EQ(pflt(&op, "scale"), 1.0);
            CHECK(!param(&op, "yarn_factor"));
        }
    }
}

TEST(fp8_qk_attention_normalizes_before_neox_rope) {
    using namespace rad::arch;
    RadModelMeta meta{};
    meta.arch_id = "hyv3"; meta.name = "test-hyv3"; meta.quant = "fp8";
    meta.n_layers = 1; meta.n_embd = 2048; meta.n_head = 32; meta.n_head_kv = 4;
    meta.head_dim = 128; meta.n_ff = 6912; meta.n_vocab = 120832;
    meta.n_ctx_train = 262144; meta.rms_eps = 1e-5f; meta.rope_theta = 11158840.0f;
    RadBuildCtx ctx = build_ctx();
    Geom g{};
    CHECK_OK(geom_from(g, &meta, &ctx, "bf16", RAD_BF16));

    RadBuilder b;
    b.refuse.insert("qkv_norm_rope_kv_store"); // exercise the original unfused order
    Names nm("");
    RadKVGroupDecl kd{};
    kd.kind = RAD_KV_FULL; kd.dtype = RAD_BF16; kd.n_head_kv = g.n_head_kv;
    kd.head_dim = g.head_dim;
    const rad_kvgroup kv = rad_decl_kv_group(&b, "kv_attn", &kd);
    CHECK_OK(rad_bind_layer_kv(&b, 0, kv));

    AttnQKFP8::Wire w{};
    w.x = decl_b(&b, nm.f("x"), RAD_BF16, {g.max_tok, g.n_embd});
    w.h.x = decl_b(&b, nm.f("h"), RAD_BF16, {g.max_tok, g.n_embd});
    CHECK_OK(w.h.declare_qs(&b, nm, g, "h", g.n_embd));
    w.q = decl_b(&b, nm.f("q"), RAD_BF16, {g.max_tok, g.q_dim()});
    w.k = decl_b(&b, nm.f("k"), RAD_BF16, {g.max_tok, g.kv_dim()});
    w.v = decl_b(&b, nm.f("v"), RAD_BF16, {g.max_tok, g.kv_dim()});
    w.attn.x = decl_b(&b, nm.f("attn"), RAD_BF16, {g.max_tok, g.q_dim()});
    CHECK_OK(w.attn.declare_qs(&b, nm, g, "attn", g.q_dim()));
    const rad_op init = rw(&b, RAD_OP(&b, "fill",
                             RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                        RAD_STR("dtype", g.dtype), RAD_F64("value", 0.0)),
                             RAD_NOWEIGHTS),
                         {}, {w.x});

    AttnQKFP8::Src src{};
    src.norm = nm.ckpt("model.layers.0.input_layernorm.weight");
    src.q = nm.ckpt("model.layers.0.self_attn.q_proj.weight");
    src.k = nm.ckpt("model.layers.0.self_attn.k_proj.weight");
    src.v = nm.ckpt("model.layers.0.self_attn.v_proj.weight");
    src.q_norm = nm.ckpt("model.layers.0.self_attn.q_norm.weight");
    src.k_norm = nm.ckpt("model.layers.0.self_attn.k_norm.weight");
    src.o = nm.ckpt("model.layers.0.self_attn.o_proj.weight");
    AttnQKFP8 attn;
    CHECK_OK(attn.declare(&b, nm, g, 0, kv, w, src));

    const RecWeight* qw = find_w(b, "blk.0.attn_q.weight");
    const RecWeight* kw = find_w(b, "blk.0.attn_k.weight");
    const RecWeight* qn = find_w(b, "blk.0.attn_q_norm.weight");
    CHECK(qw && kw && qn);
    CHECK_EQ(qw->d.shape[0], 4096); CHECK_EQ(qw->d.shape[1], 2048);
    CHECK_EQ(kw->d.shape[0], 512); CHECK_EQ(kw->d.shape[1], 2048);
    CHECK_EQ(qn->d.shape[0], 128); CHECK_EQ(qn->d.dtype, (uint32_t)RAD_F32);
    CHECK_EQ(qn->d.shard, RAD_SHARD_NONE);
    int q_norms = 0, k_norms = 0;
    for (const auto& op : b.ops) if (op.op == "rmsnorm" && pint(&op, "n") == 128) {
        if (op.w.size() == 1 && op.w[0] == attn.w_q_norm) ++q_norms;
        if (op.w.size() == 1 && op.w[0] == attn.w_k_norm) ++k_norms;
    }
    CHECK_EQ(q_norms, 1); CHECK_EQ(k_norms, 1);

    RadBatch batch = decode_batch();
    RadCtx run{}; run.b = &b; run.batch = &batch;
    RAD_ISSUE(&run, init, brows(w.x, batch.n_tok));
    attn.step(&run, &batch);
    auto issue_of = [&](rad_op h) {
        for (size_t i = 0; i < run.issues.size(); ++i)
            if (run.issues[i].op == h) return (int)i;
        return -1;
    };
    const int q_norm_issue = issue_of(attn.op_q_norm), k_norm_issue = issue_of(attn.op_k_norm);
    const int q_rope_issue = issue_of(attn.op_rope_q), k_rope_issue = issue_of(attn.op_rope_k);
    const int attn_issue = issue_of(attn.op_attn);
    CHECK(q_norm_issue >= 0); CHECK(k_norm_issue >= 0); CHECK(attn_issue >= 0);
    CHECK(q_rope_issue >= 0); CHECK(k_rope_issue >= 0);
    CHECK(q_norm_issue < q_rope_issue); CHECK(k_norm_issue < k_rope_issue);
    CHECK(q_rope_issue < attn_issue); CHECK(k_rope_issue < attn_issue);
    const auto lint = lint_step(b, {&run});
    CHECK(lint.empty());
}

static RadModelMeta hyv3_fp8_test_meta() {
    static const char* keys[] = {
        "qk_norm", "moe_router_use_sigmoid", "moe_router_enable_expert_bias", "route_norm",
        "enable_moe_fp32_combine", "attention_bias", "mlp_bias", "first_k_dense_replace",
        "num_experts", "num_experts_per_tok", "num_shared_experts", "expert_hidden_dim",
        "moe_intermediate_size", "router_scaling_factor", "mlp_layer_types",
        "hyv3.kv_cache.0.k_scale", "hyv3.kv_cache.0.v_scale",
        "hyv3.kv_cache.1.k_scale", "hyv3.kv_cache.1.v_scale",
    };
    static const char* vals[] = {
        "1", "1", "1", "1", "1", "0", "0", "1", "128", "8", "1", "768", "1536",
        "2.826", "dense sparse", "0.0376674123", "0.0004359654",
        "0.0224609375", "0.0005318778",
    };
    RadModelMeta meta{};
    meta.arch_id = "hyv3"; meta.name = "test-hyv3"; meta.quant = "fp8";
    meta.n_layers = 2; meta.n_embd = 2048; meta.n_head = 32; meta.n_head_kv = 4;
    meta.head_dim = 128; meta.n_ff = 6912; meta.n_vocab = 120832;
    meta.n_ctx_train = 262144; meta.rms_eps = 1e-5f; meta.rope_theta = 11158840.0f;
    meta.n_expert = 128; meta.n_expert_used = 8;
    meta.n_kv = (int)(sizeof(keys) / sizeof(keys[0])); meta.kv_key = keys; meta.kv_val = vals;
    return meta;
}

TEST(hyv3_bf16_declares_checkpoint_geometry_and_plain_moe) {
    RadModelMeta meta = hyv3_fp8_test_meta();
    meta.quant = "";
    RadArchProbe probe{};
    CHECK_OK(hyv3_bf16::probe(&meta, &probe));
    RadBuilder b;
    const RadEncoding plain = rad_enc_plain(RAD_BF16);
    b.encs = {
        { "attn_q.weight", plain }, { "attn_k.weight", plain },
        { "attn_v.weight", plain }, { "attn_output.weight", plain },
        { "ffn_gate_up.weight", plain }, { "ffn_down.weight", plain },
        { "ffn_gate_up_exps", plain }, { "ffn_down_exps", plain },
        { "ffn_gate_up_shexp.weight", plain }, { "ffn_down_shexp.weight", plain },
        { "output.weight", plain },
    };
    RadBuildCtx ctx = build_ctx();
    const int rc = hyv3_bf16::declare(&b, &meta, &ctx);
    CHECK_EQ(rc, RAD_OK);
    if (rc < 0) return;
    const RecWeight* q_norm = find_w(b, "blk.0.attn_q_norm.weight");
    const RecWeight* k_norm = find_w(b, "blk.0.attn_k_norm.weight");
    const RecWeight* q = find_w(b, "blk.0.attn_q.weight");
    const RecWeight* k = find_w(b, "blk.0.attn_k.weight");
    const RecWeight* v = find_w(b, "blk.0.attn_v.weight");
    const RecWeight* o = find_w(b, "blk.0.attn_output.weight");
    const RecWeight* dense = find_w(b, "blk.0.ffn_gate_up.weight");
    const RecWeight* dense_down = find_w(b, "blk.0.ffn_down.weight");
    const RecWeight* expert = find_w(b, "blk.1.ffn_gate_up_exps.0.weight");
    const RecWeight* expert_down = find_w(b, "blk.1.ffn_down_exps.0.weight");
    const RecWeight* shared = find_w(b, "blk.1.ffn_gate_up_shexp.weight");
    const RecWeight* shared_down = find_w(b, "blk.1.ffn_down_shexp.weight");
    const RecWeight* router = find_w(b, "blk.1.glm_router.weight");
    const RecWeight* correction = find_w(b, "blk.1.glm_router.correction");
    REQUIRE(q_norm && k_norm && q && k && v && o && dense && dense_down && expert &&
            expert_down && shared && shared_down && router && correction);
    CHECK_EQ(q_norm->d.shape[0], hyv3_bf16_fixture::q_norm[0]);
    CHECK_EQ(k_norm->d.shape[0], hyv3_bf16_fixture::k_norm[0]);
    CHECK_EQ(router->d.shape[0], hyv3_bf16_fixture::router[0]);
    CHECK_EQ(router->d.shape[1], hyv3_bf16_fixture::router[1]);
    CHECK_EQ(correction->d.shape[0], hyv3_bf16_fixture::correction[0]);
    CHECK_EQ(q->d.shape[0], hyv3_bf16_fixture::q_proj[0]);
    CHECK_EQ(q->d.shape[1], hyv3_bf16_fixture::q_proj[1]);
    CHECK_EQ(k->d.shape[0], hyv3_bf16_fixture::k_proj[0]);
    CHECK_EQ(k->d.shape[1], hyv3_bf16_fixture::k_proj[1]);
    CHECK_EQ(v->d.shape[0], hyv3_bf16_fixture::v_proj[0]);
    CHECK_EQ(v->d.shape[1], hyv3_bf16_fixture::v_proj[1]);
    CHECK_EQ(o->d.shape[0], hyv3_bf16_fixture::o_proj[0]);
    CHECK_EQ(o->d.shape[1], hyv3_bf16_fixture::o_proj[1]);
    CHECK_EQ(dense->d.shape[0], hyv3_bf16_fixture::dense_gate[0] +
                                  hyv3_bf16_fixture::dense_up[0]);
    CHECK_EQ(dense->d.shape[1], hyv3_bf16_fixture::dense_gate[1]);
    CHECK_EQ(dense_down->d.shape[0], hyv3_bf16_fixture::dense_down[0]);
    CHECK_EQ(dense_down->d.shape[1], hyv3_bf16_fixture::dense_down[1]);
    CHECK_EQ(expert->d.shape[0], hyv3_bf16_fixture::expert_gate[0] +
                                  hyv3_bf16_fixture::expert_up[0]);
    CHECK_EQ(expert->d.shape[1], hyv3_bf16_fixture::expert_gate[1]);
    CHECK_EQ(expert_down->d.shape[0], hyv3_bf16_fixture::expert_down[0]);
    CHECK_EQ(expert_down->d.shape[1], hyv3_bf16_fixture::expert_down[1]);
    CHECK_EQ(shared->d.shape[0], hyv3_bf16_fixture::shared_gate[0] +
                                  hyv3_bf16_fixture::shared_up[0]);
    CHECK_EQ(shared->d.shape[1], hyv3_bf16_fixture::shared_gate[1]);
    CHECK_EQ(shared_down->d.shape[0], hyv3_bf16_fixture::shared_down[0]);
    CHECK_EQ(shared_down->d.shape[1], hyv3_bf16_fixture::shared_down[1]);
    const auto& moe = hyv3_bf16::models[0].layers[1].moe;
    CHECK_EQ(moe.c.n_ff_exp, 768);
    CHECK_EQ(moe.c.n_ff_shared, 768);
    CHECK_EQ(moe.c.expert_bf16, 1);
    RadBatch batch = decode_batch();
    RadCtx run{}; run.b = &b; run.batch = &batch;
    hyv3_bf16::step(&run, &batch);
    CHECK(lint_step(b, {&run}).empty());
}

TEST(hyv3_gguf_maps_llamacpp_moe_tensors_and_lints_tp2) {
    RadModelMeta meta = hyv3_fp8_test_meta();
    meta.quant = "gguf_ftype_15";
    RadArchProbe probe{};
    CHECK_OK(hyv3_gguf::probe(&meta, &probe));
    const RadEncoding plain = rad_enc_plain(RAD_BF16);
    for (int rank = 0; rank < 2; ++rank) {
        RadBuilder b;
        b.encs = {
            { "attn_q.weight", plain }, { "attn_k.weight", plain },
            { "attn_v.weight", plain }, { "attn_output.weight", plain },
            { "ffn_gate_up.weight", plain }, { "ffn_down.weight", plain },
            { "ffn_gate_up_exps", plain }, { "ffn_down_exps", plain },
            { "ffn_gate_up_shexp.weight", plain }, { "ffn_down_shexp.weight", plain },
            { "output.weight", plain },
        };
        RadBuildCtx ctx = build_ctx(rank, 2);
        const int rc = hyv3_gguf::declare(&b, &meta, &ctx);
        CHECK_EQ(rc, RAD_OK);
        if (rc < 0) continue;
        auto mapped = [&](const char* target, const char* source) {
            for (const RecMap& m : b.maps)
                if (m.declared == target && m.src.size() == 1 && m.src[0] == source) return true;
            return false;
        };
        CHECK(mapped("blk.0.attn_q.weight", "blk.0.attn_q.weight"));
        CHECK(mapped("blk.1.glm_router.weight", "blk.1.ffn_gate_inp.weight"));
        CHECK(mapped("blk.1.glm_router.correction", "blk.1.exp_probs_b"));
        CHECK(mapped("token_embd.weight", "token_embd.weight"));
        const std::string expert_name =
            "blk.1.ffn_gate_up_exps." + std::to_string(rank * 64) + ".weight";
        const std::string down_name =
            "blk.1.ffn_down_exps." + std::to_string(rank * 64) + ".weight";
        bool expert_gate_up = false, expert_down = false, shared_gate_up = false;
        for (const RecMap& m : b.maps) {
            if (m.declared == expert_name && m.src.size() == 2 &&
                m.src[0] == "blk.1.ffn_gate_exps.weight" &&
                m.src[1] == "blk.1.ffn_up_exps.weight") expert_gate_up = true;
            if (m.declared == down_name && m.src.size() == 1 &&
                m.src[0] == "blk.1.ffn_down_exps.weight") expert_down = true;
            if (m.declared == "blk.1.ffn_gate_up_shexp.weight" && m.src.size() == 2 &&
                m.src[0] == "blk.1.ffn_gate_shexp.weight" &&
                m.src[1] == "blk.1.ffn_up_shexp.weight") shared_gate_up = true;
        }
        CHECK(expert_gate_up); CHECK(expert_down); CHECK(shared_gate_up);
        const auto& moe = hyv3_gguf::models[rank].layers[1].moe;
        CHECK_EQ(moe.c.expert_bf16, 1);
        RadBatch batch = decode_batch();
        RadCtx run{}; run.b = &b; run.batch = &batch;
        hyv3_gguf::step(&run, &batch);
        CHECK(lint_step(b, {&run}).empty());
    }
}

TEST(hyv3_bf16_selects_native_int4_expert_kernels_from_recipe_encodings) {
    RadModelMeta meta = hyv3_fp8_test_meta();
    meta.quant = "";
    const RadEncoding plain = rad_enc_plain(RAD_BF16);
    const RadEncoding w4 = rad_enc_affine(RAD_I4, RAD_BF16, 1, 128);
    RadEncoding w4a = rad_enc_affine(RAD_U4, RAD_F16, 1, 128);
    rad_enc_add_plane(&w4a, "zero", RAD_U8, 1, 128);
    for (int rank = 0; rank < 2; ++rank) {
        RadBuilder b;
        b.encs = {
            { "attn_q.weight", w4a }, { "attn_k.weight", w4a },
            { "attn_v.weight", w4a }, { "attn_output.weight", w4a },
            { "ffn_gate_up.weight", w4a }, { "ffn_down.weight", w4a },
            { "ffn_gate_up_exps", w4 }, { "ffn_down_exps", w4 },
            { "ffn_gate_up_shexp.weight", plain }, { "ffn_down_shexp.weight", plain },
            { "output.weight", plain },
        };
        RadBuildCtx ctx = build_ctx(rank, 2);
        const int rc = hyv3_bf16::declare(&b, &meta, &ctx);
        CHECK_EQ(rc, RAD_OK);
        if (rc < 0) continue;
        const auto& moe = hyv3_bf16::models[rank].layers[1].moe;
        CHECK_EQ(moe.c.expert_w4, 1);
        CHECK_EQ(moe.c.expert_bf16, 0);
        CHECK_EQ(moe.c.n_ff_exp, 768);
        CHECK_EQ(moe.c.expert_base, rank * 64);
        int asym_w4_gemms = 0;
        for (const RecOp& op : b.ops) {
            const RecParam* dtype = op.op == "gemm_nt_q" ? param(&op, "dtype") : nullptr;
            if (dtype && dtype->sval == "w4a8i8_asym") ++asym_w4_gemms;
        }
        CHECK(asym_w4_gemms > 0);
        RadBatch batch = decode_batch();
        RadCtx run{}; run.b = &b; run.batch = &batch;
        hyv3_bf16::step(&run, &batch);
        CHECK(lint_step(b, {&run}).empty());
    }
}

TEST(hyv3_bf16_supports_int8_linear_recipes_at_tp2) {
    RadModelMeta meta = hyv3_fp8_test_meta();
    meta.quant = "";
    const RadEncoding plain = rad_enc_plain(RAD_BF16);
    const RadEncoding w8 = rad_enc_affine(RAD_I8, RAD_BF16, 1, 128);
    for (int rank = 0; rank < 2; ++rank) {
        RadBuilder b;
        b.encs = {
            { "attn_q.weight", w8 }, { "attn_k.weight", w8 },
            { "attn_v.weight", w8 }, { "attn_output.weight", w8 },
            { "ffn_gate_up.weight", w8 }, { "ffn_down.weight", w8 },
            { "ffn_gate_up_exps", plain }, { "ffn_down_exps", plain },
            { "ffn_gate_up_shexp.weight", w8 }, { "ffn_down_shexp.weight", w8 },
            { "output.weight", w8 },
        };
        RadBuildCtx ctx = build_ctx(rank, 2);
        const int rc = hyv3_bf16::declare(&b, &meta, &ctx);
        CHECK_EQ(rc, RAD_OK);
        if (rc < 0) continue;
        int i8_gemms = 0;
        for (const RecOp& op : b.ops) {
            const RecParam* dtype = op.op == "gemm_nt_q" ? param(&op, "dtype") : nullptr;
            if (dtype && dtype->sval == "i8a8") ++i8_gemms;
        }
        CHECK(i8_gemms > 0);
        CHECK_EQ(find_w(b, "output.weight")->d.dtype, (uint32_t)RAD_I8);
        const auto& moe = hyv3_bf16::models[rank].layers[1].moe;
        CHECK_EQ(moe.c.expert_bf16, 1);
        RadBatch batch = decode_batch();
        RadCtx run{}; run.b = &b; run.batch = &batch;
        hyv3_bf16::step(&run, &batch);
        CHECK(lint_step(b, {&run}).empty());
    }
}

TEST(hyv3_bf16_selects_block_fp8_and_mxfp4_expert_formats) {
    RadModelMeta meta = hyv3_fp8_test_meta();
    meta.quant = "";
    const RadEncoding plain = rad_enc_plain(RAD_BF16);
    const RadEncoding fp8 = rad_enc_affine(RAD_F8E4M3, RAD_F32, 128, 128);
    const RadEncoding mx = rad_enc_affine(RAD_FP4E2M1, RAD_E8M0, 1, 32);
    for (int format = 0; format < 2; ++format) {
        const RadEncoding encoded = format == 0 ? fp8 : mx;
        for (int rank = 0; rank < 2; ++rank) {
            RadBuilder b;
            b.encs = {
                { "attn_q.weight", encoded }, { "attn_k.weight", encoded },
                { "attn_v.weight", encoded }, { "attn_output.weight", encoded },
                { "ffn_gate_up.weight", encoded }, { "ffn_down.weight", encoded },
                { "ffn_gate_up_exps", encoded }, { "ffn_down_exps", encoded },
                { "ffn_gate_up_shexp.weight", encoded }, { "ffn_down_shexp.weight", encoded },
                { "output.weight", plain },
            };
            RadBuildCtx ctx = build_ctx(rank, 2);
            const int rc = hyv3_bf16::declare(&b, &meta, &ctx);
            CHECK_EQ(rc, RAD_OK);
            if (rc < 0) continue;
            const auto& moe = hyv3_bf16::models[rank].layers[1].moe;
            CHECK_EQ(moe.c.expert_f32_scale, format == 0 ? 1 : 0);
            CHECK_EQ(moe.c.expert_mx, format == 0 ? 0 : 1);
            RadBatch batch = decode_batch();
            RadCtx run{}; run.b = &b; run.batch = &batch;
            hyv3_bf16::step(&run, &batch);
            CHECK(lint_step(b, {&run}).empty());
        }
    }
}

TEST(hyv3_folds_residual_adds_into_the_next_norm_but_materializes_the_final_output) {
    RadModelMeta meta = hyv3_fp8_test_meta();
    meta.quant = "";
    meta.n_layers = 3; // dense, a non-final MoE, and the final MoE
    std::vector<const char*> vals(meta.kv_val, meta.kv_val + meta.n_kv);
    for (int i = 0; i < meta.n_kv; ++i)
        if (std::string(meta.kv_key[i]) == "mlp_layer_types") vals[(size_t)i] = "dense sparse sparse";
    meta.kv_val = vals.data();
    RadEncoding w4a = rad_enc_affine(RAD_U4, RAD_F16, 1, 128);
    rad_enc_add_plane(&w4a, "zero", RAD_U8, 1, 128);
    const RadEncoding w4 = rad_enc_affine(RAD_I4, RAD_BF16, 1, 128);
    const RadEncoding plain = rad_enc_plain(RAD_BF16);
    for (int world : { 1, 2 }) for (int rank = 0; rank < world; ++rank) {
        RadBuilder b;
        b.encs = {
            { "attn_q.weight", w4a }, { "attn_k.weight", w4a },
            { "attn_v.weight", w4a }, { "attn_output.weight", w4a },
            { "ffn_gate_up.weight", w4a }, { "ffn_down.weight", w4a },
            { "ffn_gate_up_exps", w4 }, { "ffn_down_exps", w4 },
            { "ffn_gate_up_shexp.weight", plain }, { "ffn_down_shexp.weight", plain },
            { "output.weight", plain },
        };
        RadBuildCtx ctx = build_ctx(rank, world);
        ctx.max_tok = 4096;
        REQUIRE_EQ(hyv3_bf16::declare(&b, &meta, &ctx), RAD_OK);
        const auto& m = hyv3_bf16::models[rank];
        CHECK_EQ(m.layers[0].attn.nq_h.res, (rad_buf)0);
        CHECK_EQ(m.layers[0].attn.nq_h.src, m.x);
        CHECK_EQ(m.layers[0].dense_mlp.nq_h.res, m.x);
        CHECK_EQ(m.layers[0].dense_mlp.op_add, (rad_op)0);
        CHECK_EQ(m.shared_one != 0, world == 1);
        for (size_t l = 0; l < m.layers.size(); ++l) {
            CHECK_EQ(m.layers[l].attn.op_add, (rad_op)0);
            if (l == 0) continue;
            CHECK_EQ(m.layers[l].attn.nq_h.src, m.h.x);
            CHECK_EQ(m.layers[l].attn.nq_h.res, m.x);
            CHECK_EQ(m.layers[l].moe.nq_h.src, m.h.x);
            CHECK_EQ(m.layers[l].moe.nq_h.res, m.x);
            CHECK_EQ(m.layers[l].moe.op_add != 0, l + 1 == m.layers.size());
            CHECK_EQ(m.layers[l].moe.op_combine != 0, world > 1);
            CHECK_EQ(m.layers[l].moe.gfold, world == 1); // both arms still round before adding
            const RecOp* norm = b.op_of(m.layers[l].moe.nq_h.op);
            REQUIRE(norm);
            CHECK(std::find(norm->reads.begin(), norm->reads.end(), m.x) != norm->reads.end());
            CHECK(std::find(norm->writes.begin(), norm->writes.end(), m.x) != norm->writes.end());
        }
        CHECK_EQ(count_op(b, "add"), world > 1 ? 3 : 1); // TP2 combines each reduced arm separately
        for (int rows : { 1, 8, 65, 2049, 4096 }) {
            RadBatch batch = decode_batch(); batch.n_tok = rows; batch.max_q_len = rows;
            RadCtx run{}; run.b = &b; run.batch = &batch; run.rank = rank;
            hyv3_bf16::step(&run, &batch);
            CHECK(lint_step(b, {&run}).empty());
            int final_adds = 0, ones = 0;
            for (const auto& issue : run.issues) {
                if (issue.op == m.layers.back().moe.op_add) ++final_adds;
                if (issue.op == m.shared_one) ++ones;
                for (size_t l = 1; l < m.layers.size(); ++l)
                    CHECK(issue.op != m.layers[l].moe.op_sgate); // no per-layer ones fills
            }
            CHECK_EQ(final_adds, (rows + 2047) / 2048);
            CHECK_EQ(ones, world == 1 ? 1 : 0);
        }
    }
}

TEST(hyv3_decode_fuses_qk_norm_rope_and_store_with_unfused_fallbacks) {
    for (int form = 0; form < 3; ++form) {
        RadModelMeta meta = hyv3_fp8_test_meta();
        RadBuildCtx ctx = build_ctx();
        RadBuilder b;
        if (form == 1) b.refuse.insert("qkv_norm_rope_kv_store");
        if (form == 2) ctx.kv_dtype = RAD_F8E4M3;
        CHECK_OK(hyv3_fp8::declare(&b, &meta, &ctx));
        const auto& a = hyv3_fp8::models[0].layers[0].attn;
        CHECK_EQ(a.op_qkr_store != 0, form == 0);
        for (const int rows : {1, 64, 65}) {
            RadBatch batch = decode_batch();
            batch.n_tok = rows; batch.max_q_len = rows;
            RadCtx run{}; run.b = &b; run.batch = &batch;
            hyv3_fp8::step(&run, &batch);
            auto issued = [&](rad_op h) {
                return std::any_of(run.issues.begin(), run.issues.end(),
                                   [&](const auto& i) { return i.op == h; });
            };
            const bool folded = form == 0 && rows <= 64;
            CHECK_EQ(issued(a.op_qkr_store), folded);
            CHECK_EQ(issued(a.op_q_norm), !folded);
            CHECK_EQ(issued(a.op_k_norm), !folded);
            CHECK_EQ(issued(a.op_rope_q), !folded);
            CHECK_EQ(issued(a.op_rope_k), !folded);
            CHECK_EQ(issued(a.op_kv_store), !folded);
            CHECK(lint_step(b, {&run}).empty());
        }
    }
}

TEST(hyv3_fp8_declares_dense_then_sigmoid_moe_with_fp32_combine) {
    RadModelMeta meta = hyv3_fp8_test_meta();
    RadBuildCtx ctx = build_ctx();
    RadBuilder b;
    RadArchProbe probe{};
    CHECK_OK(hyv3_fp8::probe(&meta, &probe));
    const int rc = hyv3_fp8::declare(&b, &meta, &ctx);
    CHECK_EQ(rc, RAD_OK);
    if (rc < 0) return;

    const RecWeight* q_norm = find_w(b, "blk.0.attn_q_norm.weight");
    const RecWeight* dense = find_w(b, "blk.0.ffn_gate_up.weight");
    const RecWeight* expert = find_w(b, "blk.1.ffn_gate_up_exps.0.weight");
    const RecMap* expert_map = find_map(b, "blk.1.ffn_gate_up_exps.0.weight");
    const RecWeight* shared = find_w(b, "blk.1.ffn_gate_up_shexp.weight");
    const RecWeight* router = find_w(b, "blk.1.glm_router.weight");
    const RecWeight* bias = find_w(b, "blk.1.glm_router.correction");
    CHECK(q_norm && dense && expert && expert_map && shared && router && bias);
    CHECK_EQ(expert_map->src.size(), 2u);
    CHECK_EQ(expert_map->src[0], std::string("model.layers.1.mlp.experts.0.gate_proj.weight"));
    CHECK_EQ(expert_map->src[1], std::string("model.layers.1.mlp.experts.0.up_proj.weight"));
    CHECK_EQ(q_norm->d.shape[0], 128);
    CHECK_EQ(dense->d.shape[0], 13824); CHECK_EQ(dense->d.shape[1], 2048);
    CHECK_EQ(expert->d.shape[0], 1536); CHECK_EQ(expert->d.shape[1], 2048);
    CHECK_EQ(shared->d.shape[0], 1536); CHECK_EQ(shared->d.shape[1], 2048);
    CHECK_EQ(router->d.shape[0], 128); CHECK_EQ(router->d.shape[1], 2048);
    CHECK_EQ(bias->d.shape[0], 128); CHECK_EQ(bias->d.dtype, (uint32_t)RAD_F32);

    auto& model = hyv3_fp8::models[0];
    auto& moe = model.layers[1].moe;
    CHECK_EQ(moe.c.n_ff_exp, 768); CHECK_EQ(moe.c.n_ff_shared, 768);
    CHECK_EQ(moe.c.expert_f32_scale, 1);
    CHECK_EQ(moe.c.route_scale, 2.826); CHECK_EQ(moe.c.sigmoid_router, 1);
    CHECK_EQ(moe.c.shared_fp32_combine, 1); CHECK_EQ(moe.gfold, true);
    const RecOp* gather = b.op_of(moe.op_gather);
    CHECK(gather != nullptr);
    CHECK_EQ(gather->writes.size(), 1u);
    CHECK_EQ(gather->writes[0], moe.w.h.x);
    CHECK_EQ(moe.op_combine, (rad_op)0);
    CHECK(model.shared_one != 0);
    CHECK(gather->reads == (std::vector<rad_buf>{moe.w.edn, moe.w.ew,
                                               moe.gather_inv ? moe.w.inv : moe.w.sorted,
                                               moe.w.sout, moe.w.sgate}));

    RadBatch batch = decode_batch();
    RadCtx run{}; run.b = &b; run.batch = &batch;
    hyv3_fp8::step(&run, &batch);
    auto issue_of = [&](rad_op h) {
        for (size_t i = 0; i < run.issues.size(); ++i)
            if (run.issues[i].op == h) return (int)i;
        return -1;
    };
    const int gather_i = issue_of(moe.op_gather), add_i = issue_of(moe.op_add);
    CHECK(gather_i >= 0 && add_i >= 0 && gather_i < add_i);
    REQUIRE(moe.op_sigmoid_scatter);
    CHECK(issue_of(moe.op_sigmoid_scatter) >= 0);
    CHECK_EQ(issue_of(moe.op_scatter), -1);
    CHECK_EQ(issue_of(moe.op_topk), -1);
    const auto lint = lint_step(b, {&run});
    CHECK(lint.empty());
}

/* tp8 loop D42 (SDF, rad_block_moe_fp8.h kMoeSdfBit): bit 2 of MoeFP8::shexp_lane's word moves the shared arm's down
 * ahead of the routed down at a pass of T <= kMoeShexpLaneRows and changes nothing else -- the same issues (op, n,
 * lane, every operand) with one block moved, so the same kernels over the same operands (the bytes cannot move); at a
 * wider pass and with the bit clear the issue list is today's. Control: the block really moved (the lists differ). */
TEST(sdf_moves_only_the_shared_down_ahead_of_the_routed_down) {
    RadModelMeta meta = hyv3_fp8_test_meta();
    RadBuildCtx ctx = build_ctx();
    RadBuilder b;
    RadArchProbe probe{};
    CHECK_OK(hyv3_fp8::probe(&meta, &probe));
    const int rc = hyv3_fp8::declare(&b, &meta, &ctx);
    CHECK_EQ(rc, RAD_OK);
    if (rc < 0) return;
    auto& moe = hyv3_fp8::models[0].layers[1].moe;
    REQUIRE(moe.op_sgate != 0 && moe.op_dn != 0 && moe.sh_down.op != 0);
    static std::atomic<int> word{0};
    const std::atomic<int>* const keep = moe.shexp_lane;
    moe.shexp_lane = &word;
    auto run = [&](int v, RadBatch batch) {
        word.store(v);
        RadCtx c{};
        c.b = &b;
        c.batch = &batch;
        hyv3_fp8::step(&c, &batch);
        return c.issues;
    };
    auto same = [](const RecIssue& x, const RecIssue& y) {
        if (x.op != y.op || x.n != y.n || x.lane != y.lane || x.opd.size() != y.opd.size()) return false;
        for (size_t i = 0; i < x.opd.size(); ++i) {
            const RadOperand &p = x.opd[i], &q = y.opd[i];
            if (p.kind != q.kind || p.dtype != q.dtype || p.handle != q.handle || p.raw != q.raw || p.offset != q.offset ||
                p.rows != q.rows || p.cols != q.cols)
                return false;
        }
        return true;
    };
    auto same_list = [&](const std::vector<RecIssue>& x, const std::vector<RecIssue>& y) {
        if (x.size() != y.size()) return false;
        for (size_t i = 0; i < x.size(); ++i)
            if (!same(x[i], y[i])) return false;
        return true;
    };
    auto first_of = [](const std::vector<RecIssue>& v, rad_op h) {
        for (size_t i = 0; i < v.size(); ++i)
            if (v[i].op == h) return (int)i;
        return -1;
    };
    const rad_op gather = moe.op_gar ? moe.op_gar : moe.op_gather;
    for (const RadBatch& batch : { decode_batch(), prefill_batch() }) {   /* 4 and 64 rows: both in the band */
        const std::vector<RecIssue> a = run(0, batch), b4 = run(4, batch), a2 = run(2, batch), b6 = run(6, batch);
        CHECK(!a.empty());
        /* today's order: ... routed down, the shared down's launches, the gather */
        const int dn = first_of(a, moe.op_dn), g = first_of(a, gather), sd = first_of(a, moe.sh_down.op);
        CHECK(dn >= 0 && g > dn && sd > dn && sd < g);
        if (!(dn >= 0 && g > dn && sd > dn && sd < g)) continue;
        /* the expected list: the block (dn, g) moved in front of the routed down */
        std::vector<RecIssue> want(a.begin(), a.begin() + dn);
        want.insert(want.end(), a.begin() + dn + 1, a.begin() + g);
        want.push_back(a[(size_t)dn]);
        want.insert(want.end(), a.begin() + g, a.end());
        CHECK(same_list(b4, want));
        CHECK(!same_list(b4, a));   /* control: the bit did move it */
        const int sd4 = first_of(b4, moe.sh_down.op), dn4 = first_of(b4, moe.op_dn);
        CHECK(sd4 >= 0 && dn4 > sd4);
        /* the lane form's own bits keep their meaning: 2 (F4P, prefill-height only) at these heights = 0, and 6 = 4 */
        CHECK(same_list(a2, a));
        CHECK(same_list(b6, b4));
    }
    /* a pass above the band (128 rows): the bit changes nothing */
    RadBatch wide = prefill_batch();
    wide.n_tok = 128;
    wide.n_seq = 2;
    wide.max_q_len = 64;
    wide.max_ctx_len = 64;
    static const int32_t kWideOut[] = { 63, 127 };
    wide.out_ids = kWideOut;
    {
        const std::vector<RecIssue> a = run(0, wide), b4 = run(4, wide);
        CHECK(!a.empty());
        CHECK(same_list(b4, a));
    }
    word.store(0);
    moe.shexp_lane = keep;
}

TEST(hyv3_fp8_tensor_parallel_partitions_experts_and_shared_width) {
    RadModelMeta meta = hyv3_fp8_test_meta();
    for (int rank = 0; rank < 2; ++rank) {
        RadBuildCtx ctx = build_ctx(rank, 2);
        ctx.kv_dtype = RAD_F8E4M3;
        RadBuilder b;
        const int rc = hyv3_fp8::declare(&b, &meta, &ctx);
        CHECK_EQ(rc, RAD_OK);
        if (rc < 0) continue;
        auto& model = hyv3_fp8::models[rank];
        const auto& moe = model.layers[1].moe;
        CHECK_EQ(moe.c.n_expert, 64);
        CHECK_EQ(moe.c.expert_base, rank * 64);
        CHECK_EQ(moe.c.n_ff_shared, 384);
        CHECK_EQ(moe.c.shared_lo, rank * 384);
        CHECK_EQ(moe.c.shared_hi, (rank + 1) * 384);
        CHECK(moe.op_moe_ar && moe.op_shared_ar && !moe.op_ar);
        CHECK(moe.op_combine && !moe.gfold && !model.shared_one);
        CHECK(find_w(b, rank == 0 ? "blk.1.ffn_gate_up_exps.0.weight"
                                   : "blk.1.ffn_gate_up_exps.64.weight") != nullptr);
        CHECK_EQ(model.g.n_ff, 3456);
        RadBatch batch = decode_batch();
        RadCtx run{}; run.b = &b; run.batch = &batch; run.rank = rank;
        hyv3_fp8::step(&run, &batch);
        auto issue_of = [&](rad_op h) {
            for (size_t i = 0; i < run.issues.size(); ++i)
                if (run.issues[i].op == h) return (int)i;
            return -1;
        };
        CHECK(issue_of(moe.op_gather) < issue_of(moe.op_moe_ar));
        CHECK(issue_of(moe.op_moe_ar) < issue_of(moe.op_combine));
        CHECK(issue_of(moe.op_shared_ar) < issue_of(moe.op_combine));
        CHECK(lint_step(b, {&run}).empty());
    }
}

TEST(hyv3_fp8_uses_static_layerwise_fp8_kv_descales) {
    RadModelMeta meta = hyv3_fp8_test_meta();
    RadBuildCtx ctx = build_ctx();
    ctx.kv_dtype = RAD_F8E4M3;
    RadBuilder b;
    const int rc = hyv3_fp8::declare(&b, &meta, &ctx);
    CHECK_EQ(rc, RAD_OK);
    if (rc < 0) return;
    CHECK_EQ(b.kv_groups[0].d.dtype, (uint32_t)RAD_F8E4M3);
    auto& attn = hyv3_fp8::models[0].layers[0].attn;
    CHECK(attn.op_k_descale && attn.op_v_descale);
    CHECK(attn.k_descale && attn.v_descale);
    const RecWeight* q = find_w(b, "blk.0.attn_q.weight");
    CHECK(q != nullptr);
    if (q) CHECK_EQ(q->d.shape[0], 4096);
    const RecOp* k_fill = b.op_of(attn.op_k_descale);
    const RecOp* v_fill = b.op_of(attn.op_v_descale);
    CHECK(k_fill != nullptr && v_fill != nullptr);
    if (k_fill) CHECK(std::fabs(pflt(k_fill, "value") - 0.0376674123) < 1e-9);
    if (v_fill) CHECK(std::fabs(pflt(v_fill, "value") - 0.0004359654) < 1e-10);
    const RecOp* store = b.op_of(attn.op_kv_store);
    CHECK(store != nullptr);
    if (store) {
        CHECK(std::fabs(pflt(store, "k_scale") - 0.0376674123) < 1e-9);
        CHECK(std::fabs(pflt(store, "v_scale") - 0.0004359654) < 1e-10);
    }
    const auto& attn1 = hyv3_fp8::models[0].layers[1].attn;
    const RecOp* store1 = b.op_of(attn1.op_kv_store);
    CHECK(store1 != nullptr);
    if (store1) {
        CHECK(std::fabs(pflt(store1, "k_scale") - 0.0224609375) < 1e-10);
        CHECK(std::fabs(pflt(store1, "v_scale") - 0.0005318778) < 1e-10);
    }
    RadBatch batch = decode_batch();
    RadCtx run{}; run.b = &b; run.batch = &batch;
    hyv3_fp8::step(&run, &batch);
    auto issue_of = [&](rad_op h) {
        for (size_t i = 0; i < run.issues.size(); ++i)
            if (run.issues[i].op == h) return (int)i;
        return -1;
    };
    CHECK(issue_of(attn.op_k_descale) < issue_of(attn.op_attn));
    CHECK(issue_of(attn.op_v_descale) < issue_of(attn.op_attn));
    CHECK(lint_step(b, {&run}).empty());
}

TEST(the_alternation_puts_full_attention_at_3_and_7) {
    RadBuilder b;
    RadModelMeta meta = qwen35_meta();
    RadBuildCtx  ctx  = build_ctx();
    CHECK_OK(qwen35_bf16::declare(&b, &meta, &ctx));

    /* The weight manifest shows a layer's kind: full attention has a q|gate projection, linear
     * attention an in-projection, never both. */
    for (int l = 0; l < 8; ++l) {
        const bool full = ((l + 1) % 4 == 0);
        const std::string qg  = "blk." + std::to_string(l) + ".attn_qg.weight";
        const std::string in  = "blk." + std::to_string(l) + ".ssm_in.weight";
        CHECK_EQ(find_w(b, qg) != nullptr, full);
        CHECK_EQ(find_w(b, in) != nullptr, !full);
        /* Both kinds share the pre-norm name and feed-forward. */
        CHECK(find_w(b, "blk." + std::to_string(l) + ".attn_norm.weight") != nullptr);
        CHECK(find_w(b, "blk." + std::to_string(l) + ".ffn_gate_up.weight") != nullptr);
    }
}

TEST(attention_shapes_at_the_27b_dimensions) {
    RadBuilder b;
    RadModelMeta meta = qwen35_meta();
    RadBuildCtx  ctx  = build_ctx();
    CHECK_OK(qwen35_bf16::declare(&b, &meta, &ctx));

    /* q_dim = 24 * 256 = 6144; the projection is twice that, query and gate interleaved. */
    const RecWeight* qg = find_w(b, "blk.3.attn_qg.weight");
    CHECK(qg != nullptr);
    CHECK_EQ(qg->d.rank, 2u);
    CHECK_EQ(qg->d.shape[0], 12288);
    CHECK_EQ(qg->d.shape[1], 5120);
    CHECK_EQ(qg->d.dtype, (uint32_t)RAD_BF16);
    CHECK_EQ(qg->d.shard, RAD_SHARD_ROW);
    CHECK_EQ(qg->d.access, RAD_ACCESS_PER_TOKEN);

    /* k and v are separate projections, 4 kv heads of 256. */
    const RecWeight* kw = find_w(b, "blk.3.attn_k.weight");
    const RecWeight* vw = find_w(b, "blk.3.attn_v.weight");
    CHECK(kw != nullptr && vw != nullptr);
    CHECK_EQ(kw->d.shape[0], 1024);
    CHECK_EQ(vw->d.shape[0], 1024);
    CHECK_EQ(kw->d.shard, RAD_SHARD_ROW);

    const RecWeight* o = find_w(b, "blk.3.attn_output.weight");
    CHECK(o != nullptr);
    CHECK_EQ(o->d.shape[0], 5120);
    CHECK_EQ(o->d.shape[1], 6144);
    CHECK_EQ(o->d.shard, RAD_SHARD_COL);

    /* Per-head gains are head_dim wide and replicated, one vector shared by all heads. */
    const RecWeight* qn = find_w(b, "blk.3.attn_q_norm.weight");
    CHECK(qn != nullptr);
    CHECK_EQ(qn->d.shape[0], 256);
    CHECK_EQ(qn->d.shard, RAD_SHARD_NONE);
    CHECK_EQ(qn->d.dtype, (uint32_t)RAD_F32);

    /* The interleaved projection buffer is rank 3, [tokens, heads, 2*head_dim], so query and gate
     * are addressable as column slices. */
    const RecBuf* qgb = find_b(b, "attn_qg");
    CHECK(qgb != nullptr);
    CHECK_EQ(qgb->d.rank, 3u);
    CHECK_EQ(qgb->d.shape[0], 256);
    CHECK_EQ(qgb->d.shape[1], 24);
    CHECK_EQ(qgb->d.shape[2], 512);

    /* qk_norm_rope_gate must stay undeclared until something builds its cos/sin table (see
     * attn_layer_ops); the four ops it stands for carry the same numbers. */
    CHECK(find_op(b, "qk_norm_rope_gate") == nullptr);

    const RecOp* qn2 = find_op(b, "rope");
    CHECK(qn2 != nullptr);
    if (qn2) {
        CHECK_EQ(pint(qn2, "head_dim"), 256);
        CHECK_EQ(pint(qn2, "rotary_dim"), 64);   /* partial_rotary_factor 0.25 of 256 */
        CHECK_EQ(pstr(qn2, "mode"), std::string("mrope"));
        CHECK_NEAR(pflt(qn2, "theta"), 1e7, 1.0);
    }
    const RecOp* at = find_op(b, "attn_paged");
    CHECK_EQ(pint(at, "head_dim"), 256);
    CHECK_EQ(pint(at, "gqa"), 6);
    CHECK_EQ(pint(at, "causal"), 1);
    CHECK_EQ(pint(at, "window"), 0);
    /* block_size is declared deliberately. It is RAD_DERIVED (kernel-supplied) and every libr4d
     * attention row pins C_EQ("block_size", 16), so 16 changes nothing on the accelerated path.
     * But a geometry no accelerated row serves (e.g. head_dim 256 at gqa 4) resolves to libref,
     * which accepts any block size and names none, leaving the KV group unsizable. The block size
     * belongs to the cache the model asks for, so the model declares it. */
    CHECK_EQ(pint(at, "block_size"), 16);

    /* ...and it reaches kv_store, which needs it as a parameter. */
    const RecOp* ks = find_op(b, "kv_store");
    CHECK_EQ(pint(ks, "block_size"), 16);
    CHECK_EQ(pint(ks, "n_head_kv"), 4);

    /* The gate: a per-head sigmoid over head_dim, then an elementwise multiply over the attention
     * output, `out = attn * sigmoid(gate)`. */
    const RecOp* sg = find_op(b, "sigmoid");
    CHECK_EQ(pint(sg, "n"), 256);
    CHECK_EQ(param(sg, "M")->ihi, 256LL * 24);
    const RecOp* mu = find_op(b, "mul");
    CHECK_EQ(pint(mu, "n"), 6144);
}

TEST(gdn_shapes_and_both_paths) {
    RadBuilder b;
    RadModelMeta meta = qwen35_meta();
    RadBuildCtx  ctx  = build_ctx();
    CHECK_OK(qwen35_bf16::declare(&b, &meta, &ctx));

    /* conv_dim = 2*16*128 + 48*128 = 10240, followed by one `a` and one `b` per value head:
     * 10240 + 96 = 10336. The fusion lets gdn_conv_prep read the decay and beta inputs from `x`. */
    const RecWeight* in = find_w(b, "blk.0.ssm_in.weight");
    CHECK(in != nullptr);
    CHECK_EQ(in->d.shape[0], 10336);
    CHECK_EQ(in->d.shape[1], 5120);
    CHECK_EQ(in->d.shard, RAD_SHARD_ROW);

    const RecWeight* z = find_w(b, "blk.0.ssm_z.weight");
    CHECK(z != nullptr);
    CHECK_EQ(z->d.shape[0], 6144);            /* 48 value heads of 128 */

    const RecWeight* cv = find_w(b, "blk.0.ssm_conv1d.weight");
    CHECK(cv != nullptr);
    CHECK_EQ(cv->d.rank, 2u);
    CHECK_EQ(cv->d.shape[0], 10240);          /* depthwise: one filter per convolved channel */
    CHECK_EQ(cv->d.shape[1], 4);
    CHECK_EQ(cv->d.shard, RAD_SHARD_ROW);
    /* Must be BF16, and nothing else checks it: libr4d's conv reads this pointer as bf16, so an
     * f32 plane would be misread on the device path only (libref reads the operand's own dtype). */
    CHECK_EQ(cv->d.dtype, (uint32_t)RAD_BF16);
    /* Qwen3.5's conv1d has no bias, so none is declared; the operand is passed absent. */
    CHECK(find_w(b, "blk.0.ssm_conv1d.bias") == nullptr);

    /* The decay weight is named for its convention: it is a log and the kernels take exp(). */
    const RecWeight* al = find_w(b, "blk.0.ssm_a_log");
    CHECK(al != nullptr);
    CHECK_EQ(al->d.shape[0], 48);
    CHECK_EQ(al->d.dtype, (uint32_t)RAD_F32);
    CHECK(find_w(b, "blk.0.ssm_a") == nullptr);

    const RecWeight* on = find_w(b, "blk.0.ssm_norm.weight");
    CHECK(on != nullptr);
    CHECK_EQ(on->d.shape[0], 128);            /* over head_v, shared by every head */
    CHECK_EQ(on->d.shard, RAD_SHARD_NONE);

    const RecWeight* ow = find_w(b, "blk.0.ssm_out.weight");
    CHECK(ow != nullptr);
    CHECK_EQ(ow->d.shape[0], 5120);
    CHECK_EQ(ow->d.shape[1], 6144);
    CHECK_EQ(ow->d.shard, RAD_SHARD_COL);

    /* Both the chunked and recurrent paths are declared, so both appear in the graph dump and
     * resolve at declare. */
    CHECK_EQ(count_op(b, "gdn_conv_prep"), 6);
    CHECK_EQ(count_op(b, "gdn_kkt_solve"), 6);
    CHECK_EQ(count_op(b, "gdn_chunk_scan"), 6);
    CHECK_EQ(count_op(b, "gdn_gated_rmsnorm"), 6);
    CHECK_EQ(count_op(b, "gdn_conv_update"), 6);
    CHECK_EQ(count_op(b, "gdn_recurrent_update"), 6);

    const RecOp* cp = find_op(b, "gdn_conv_prep");
    CHECK_EQ(pint(cp, "head_k"), 128);
    CHECK_EQ(pint(cp, "head_v"), 128);
    CHECK_EQ(pint(cp, "conv_width"), 4);
    CHECK_EQ(pint(cp, "chunk"), 64);
    CHECK_EQ(param(cp, "M")->kind, RAD_P_RANGE);
    /* Weight operands: the conv weight and the two per-head vectors; no bias. */
    CHECK_EQ((int)cp->w.size(), 3);

    /* chunk is RAD_DERIVED (kernel-chosen) on the two ops that tile on it. */
    CHECK(param(find_op(b, "gdn_kkt_solve"), "chunk") == nullptr);
    CHECK(param(find_op(b, "gdn_chunk_scan"), "chunk") == nullptr);

    /* The recurrent path is ranged on q_len, since a speculative verify carries n_spec+1 rows per
     * sequence, and states n_head_v explicitly: with 48 value heads against 16 key heads, inferring
     * it from a flattened view gives a plausible wrong answer. */
    const RecOp* ru = find_op(b, "gdn_recurrent_update");
    CHECK_EQ(param(ru, "q_len")->kind, RAD_P_RANGE);
    CHECK_EQ(pint(ru, "n_head_v"), 48);
    CHECK_EQ(pstr(ru, "act"), std::string("silu"));
    CHECK_EQ(pint(find_op(b, "gdn_conv_update"), "conv_width"), 4);

    /* q and k have 16 heads and v 48: the 3:1 sharing is in the buffer shapes. */
    const RecBuf* gq = find_b(b, "gdn_q");
    const RecBuf* gv = find_b(b, "gdn_v");
    CHECK(gq != nullptr && gv != nullptr);
    CHECK_EQ(gq->d.shape[1], 16);
    CHECK_EQ(gq->d.shape[2], 128);
    CHECK_EQ(gv->d.shape[1], 48);
    CHECK_EQ(gv->d.shape[2], 128);
    /* Decay and beta are f32: the gate is a cumulative sum spanning hundreds of nats, and every
     * decay factor is an exponent of it.
     *
     * The chunk inverse is bf16 by contract: libr4d's gdn_kkt_solve writes it and gdn_chunk_scan
     * reads it as bf16, so f32 would double its size and misread every element. libref reads each
     * operand's own dtype, so only the device path would show it. */
    CHECK_EQ(find_b(b, "gdn_g")->d.dtype, (uint32_t)RAD_F32);
    CHECK_EQ(find_b(b, "gdn_beta")->d.dtype, (uint32_t)RAD_F32);
    CHECK_EQ(find_b(b, "gdn_kkt")->d.dtype, (uint32_t)RAD_BF16);
    CHECK_EQ(find_b(b, "gdn_kkt")->d.shape[2], 64);
}

TEST(three_kv_groups_with_every_layer_bound) {
    RadBuilder b;
    RadModelMeta meta = qwen35_meta();
    RadBuildCtx  ctx  = build_ctx();
    CHECK_OK(qwen35_bf16::declare(&b, &meta, &ctx));

    CHECK_EQ((int)b.kv_groups.size(), 3);
    CHECK_EQ(b.kv_groups[0].name, std::string("kv_attn"));
    CHECK_EQ(b.kv_groups[1].name, std::string("kv_gdn_state"));
    CHECK_EQ(b.kv_groups[2].name, std::string("kv_gdn_conv"));

    const RadKVGroupDecl& f = b.kv_groups[0].d;
    CHECK_EQ(f.kind, RAD_KV_FULL);
    CHECK_EQ(f.n_head_kv, 4);
    CHECK_EQ(f.head_dim, 256);
    CHECK_EQ(f.dtype, (uint32_t)RAD_BF16);

    /* 48 heads of 128x128 fp32: 3 MiB per layer, 144 MiB per sequence across the real model's 48
     * linear layers. fp32 because that is the state width libr4d has a kernel for. */
    const RadKVGroupDecl& s = b.kv_groups[1].d;
    CHECK_EQ(s.kind, RAD_KV_LINEAR);
    CHECK_EQ(s.n_head_kv, 48);
    CHECK_EQ(s.state_dim[0], 128);
    CHECK_EQ(s.state_dim[1], 128);
    CHECK_EQ(s.dtype, (uint32_t)RAD_F32);

    /* The conv window is counted in heads (2*16 + 48 of width 128 = 10240 channels), so a
     * tensor-parallel split never straddles a q/k/v boundary. */
    const RadKVGroupDecl& c = b.kv_groups[2].d;
    CHECK_EQ(c.kind, RAD_KV_CONV);
    CHECK_EQ(c.n_head_kv, 80);
    CHECK_EQ(c.head_dim, 128);
    CHECK_EQ(c.conv_width, 4);

    /* Every layer is bound to the groups it owns state in; a linear layer owns two. */
    std::map<rad_kvgroup, std::set<int>> bound;
    for (const auto& p : b.binds) bound[p.second].insert(p.first);
    CHECK_EQ((int)bound[1].size(), 2);          /* full attention: layers 3 and 7 */
    CHECK_EQ((int)bound[2].size(), 6);
    CHECK_EQ((int)bound[3].size(), 6);
    CHECK(bound[1].count(3) && bound[1].count(7));
    CHECK(bound[2].count(0) && bound[2].count(6));
    CHECK(bound[2] == bound[3]);                /* the two GDN groups cover the same layers */
    for (int l = 0; l < 8; ++l)
        CHECK_EQ(bound[1].count(l) + bound[2].count(l), (size_t)1);
}

TEST(the_name_map_owns_both_sides) {
    RadBuilder b;
    RadModelMeta meta = qwen35_meta();
    RadBuildCtx  ctx  = build_ctx();
    CHECK_OK(qwen35_bf16::declare(&b, &meta, &ctx));

    /* The interleaved query-and-gate projection is one checkpoint tensor and one declared weight. */
    const RecMap* qg = find_map(b, "blk.3.attn_qg.weight");
    CHECK(qg != nullptr);
    CHECK_EQ(qg->mode, RAD_MAP_COPY);
    CHECK_EQ((int)qg->src.size(), 1);
    CHECK_EQ(qg->src[0],
             std::string("model.language_model.layers.3.self_attn.q_proj.weight"));

    /* The GDN in-projection is a convert-time fusion of qkv, a and b, in gdn_conv_prep's row
     * order. */
    const RecMap* in = find_map(b, "blk.0.ssm_in.weight");
    CHECK(in != nullptr);
    CHECK_EQ(in->mode, RAD_MAP_CONCAT);
    CHECK_EQ((int)in->src.size(), 3);
    CHECK_EQ(in->src[0],
             std::string("model.language_model.layers.0.linear_attn.in_proj_qkv.weight"));
    CHECK_EQ(in->src[1],
             std::string("model.language_model.layers.0.linear_attn.in_proj_a.weight"));
    CHECK_EQ(in->src[2],
             std::string("model.language_model.layers.0.linear_attn.in_proj_b.weight"));
    CHECK_EQ(in->concat_dim, 0);

    /* A_log maps straight through; the checkpoint tensor is already a log. */
    const RecMap* al = find_map(b, "blk.0.ssm_a_log");
    CHECK(al != nullptr);
    CHECK_EQ(al->src[0], std::string("model.language_model.layers.0.linear_attn.A_log"));

    /* gate and up are one weight and one GEMM. */
    const RecMap* gu = find_map(b, "blk.1.ffn_gate_up.weight");
    CHECK(gu != nullptr);
    CHECK_EQ(gu->mode, RAD_MAP_CONCAT);
    CHECK_EQ((int)gu->src.size(), 2);
    CHECK_EQ(gu->src[0], std::string("model.language_model.layers.1.mlp.gate_proj.weight"));
    CHECK_EQ(gu->src[1], std::string("model.language_model.layers.1.mlp.up_proj.weight"));

    /* The feed-forward's norm is the post-attention norm, not the input norm. */
    const RecMap* fn = find_map(b, "blk.1.ffn_norm.weight");
    CHECK(fn != nullptr);
    CHECK_EQ(fn->src[0],
             std::string("model.language_model.layers.1.post_attention_layernorm.weight"));

    /* This model does not tie its lm_head; the second source serves family members that do. */
    const RecMap* lm = find_map(b, "output.weight");
    CHECK(lm != nullptr);
    CHECK_EQ(lm->mode, RAD_MAP_COPY);
    CHECK_EQ((int)lm->src.size(), 2);
    CHECK_EQ(lm->src[0], std::string("lm_head.weight"));
    CHECK_EQ(lm->src[1], std::string("model.language_model.embed_tokens.weight"));

    /* Every declared weight has a map entry, so rad-convert can fill all of them. */
    for (const auto& w : b.weights)
        CHECK(find_map(b, w.name) != nullptr);
}

TEST(every_op_declares_the_buffers_it_touches) {
    RadBuilder b;
    RadModelMeta meta = qwen35_meta();
    RadBuildCtx  ctx  = build_ctx();
    CHECK_OK(qwen35_bf16::declare(&b, &meta, &ctx));

    /* A transient without declared uses has no liveness, so the planner must keep it live for the
     * whole program. A GDN layer has eleven intermediates, so this decides the arena size. */
    for (const auto& o : b.ops)
        if (o.resolved) CHECK(o.uses_declared);

    const RecOp* cp = find_op(b, "gdn_conv_prep");
    CHECK_EQ((int)cp->reads.size(), 1);      /* the fused projection row */
    CHECK_EQ((int)cp->writes.size(), 5);     /* q, k, v, g, beta */

    /* kv_store writes the group's pool, not a declared buffer, so its write set is empty by
     * design; it reads the two projections it stores. */
    const RecOp* ks = find_op(b, "kv_store");
    CHECK_EQ((int)ks->reads.size(), 2);
    CHECK_EQ((int)ks->writes.size(), 0);

    /* The residual add reads the stream and the block output and writes the stream. */
    const RecOp* ad = find_op(b, "add");
    CHECK_EQ((int)ad->reads.size(), 2);
    CHECK_EQ((int)ad->writes.size(), 1);
    CHECK_EQ(ad->writes[0], ad->reads[0]);
}

/* The gated attention layer runs the four ops the undeclared fused op stands for; no refusal in
 * the fake hierarchy is needed to reach this sequence. */
TEST(the_gated_attention_layer_runs_the_unfused_sequence) {
    RadBuilder b;
    RadModelMeta meta = qwen35_meta();
    RadBuildCtx  ctx  = build_ctx();
    CHECK_OK(qwen35_bf16::declare(&b, &meta, &ctx));

    CHECK_EQ(join(op_names(b)), join(program_ops(/*tp=*/false)));

    /* The per-head norms are rmsnorm over head_dim with M ranged over tokens x heads. The q norm
     * reads the strided interleaved projection and writes the contiguous q buffer, de-interleaving
     * and normalising in one pass. */
    const RecOp* an = nullptr;      /* the first attention layer's q norm */
    for (size_t i = 0; i + 1 < b.ops.size(); ++i)
        if (b.ops[i].op == "rope") { an = &b.ops[i - 2]; break; }
    CHECK(an != nullptr);
    if (!an) return;
    CHECK_EQ(an->op, std::string("rmsnorm"));
    CHECK_EQ(pint(an, "n"), 256);
    CHECK_EQ(param(an, "M")->ihi, 256LL * 24);
    CHECK_EQ((an + 1)->op, std::string("rmsnorm"));
    CHECK_EQ(param(an + 1, "M")->ihi, 256LL * 4);

    const RecOp* rq = an + 2;
    CHECK_EQ(rq->op, std::string("rope"));
    CHECK_EQ(pint(rq, "head_dim"), 256);
    CHECK_EQ(pint(rq, "n_head"), 24);
    CHECK_EQ(pint(rq, "n_head_kv"), 0);      /* q only: no k or v heads */
    CHECK_EQ(pint(rq, "rotary_dim"), 64);
    CHECK_EQ(pstr(rq, "mode"), std::string("mrope"));
    CHECK_NEAR(pflt(rq, "theta"), 1e7, 1.0);

    const RecOp* rk = an + 3;
    CHECK_EQ(rk->op, std::string("rope"));
    CHECK_EQ(pint(rk, "n_head"), 4);         /* the k row, 4 heads */
    CHECK_EQ(pint(rk, "n_head_kv"), 0);

    /* The step issues them, once per full-attention layer. */
    RadBatch batch = decode_batch();
    RadCtx c{ .b = &b, .batch = &batch };
    qwen35_bf16::step(&c, &batch);
    CHECK_LINT(b, &c);
    int n_rope = 0;
    for (const auto& i : c.issues)
        if (b.op_of(i.op) && b.op_of(i.op)->op == "rope") ++n_rope;
    CHECK_EQ(n_rope, 4);                     /* two per attention layer, two layers */

    /* The sigmoid reads the interleaved projection: a column slice at offset head_dim, width
     * head_dim, of the buffer whose declared width is the pitch. */
    for (const auto& i : c.issues) {
        const RecOp* o = b.op_of(i.op);
        if (!o || o->op != "sigmoid") continue;
        CHECK_EQ(i.opd[0].kind, (uint8_t)RAD_OPK_BUF);
        CHECK_EQ(i.opd[0].offset, 256);      /* the gate half of the head's pair */
        CHECK_EQ(i.opd[0].cols, 256);
        CHECK_EQ(i.opd[0].rows, batch.n_tok);
    }
}

TEST(tensor_parallel_divides_dimensions_and_places_the_collectives) {
    RadBuilder b0, b1;
    RadModelMeta meta = qwen35_meta();
    RadBuildCtx  c0 = build_ctx(0, 2), c1 = build_ctx(1, 2);
    CHECK_OK(qwen35_bf16::declare(&b0, &meta, &c0));
    CHECK_OK(qwen35_bf16::declare(&b1, &meta, &c1));

    /* Declare runs once per rank, and the plugin declares already-divided dimensions. */
    const RecWeight* qg = find_w(b0, "blk.3.attn_qg.weight");
    CHECK_EQ(qg->d.shape[0], 6144);           /* 12 heads x 256 x 2 */
    CHECK_EQ(qg->d.shape[1], 5120);           /* the residual stream is not sharded */
    CHECK_EQ(find_w(b0, "blk.3.attn_k.weight")->d.shape[0], 512);      /* 2 kv heads */
    const RecWeight* o = find_w(b0, "blk.3.attn_output.weight");
    CHECK_EQ(o->d.shape[0], 5120);
    CHECK_EQ(o->d.shape[1], 3072);
    CHECK_EQ(o->d.shard, RAD_SHARD_COL);

    /* The GDN row halves by head: 8 key and 24 value heads give 2*8*128 + 24*128 = 5120 convolved
     * channels, plus 48 for a and b. */
    const RecWeight* in = find_w(b0, "blk.0.ssm_in.weight");
    CHECK_EQ(in->d.shape[0], 5168);
    CHECK_EQ(find_w(b0, "blk.0.ssm_z.weight")->d.shape[0], 3072);
    CHECK_EQ(find_w(b0, "blk.0.ssm_conv1d.weight")->d.shape[0], 5120);
    CHECK_EQ(find_w(b0, "blk.0.ssm_a_log")->d.shape[0], 24);
    CHECK_EQ(find_w(b0, "blk.0.ssm_out.weight")->d.shape[1], 3072);
    /* The gain vectors are head-width and stay whole. */
    CHECK_EQ(find_w(b0, "blk.0.ssm_norm.weight")->d.shape[0], 128);
    CHECK_EQ(find_w(b0, "blk.3.attn_q_norm.weight")->d.shape[0], 256);

    const RecWeight* gu = find_w(b0, "blk.0.ffn_gate_up.weight");
    CHECK_EQ(gu->d.shape[0], 17408);          /* 2 * (17408 / 2) */
    CHECK_EQ(find_w(b0, "blk.0.ffn_down.weight")->d.shape[1], 8704);

    /* gqa and head width are rank-invariant. */
    CHECK_EQ(pint(find_op(b0, "attn_paged"), "gqa"), 6);
    CHECK_EQ(pint(find_op(b0, "gdn_conv_prep"), "head_k"), 128);
    CHECK_EQ(pint(find_op(b0, "gdn_recurrent_update"), "n_head_v"), 24);

    /* The KV groups halve with the heads they hold. */
    CHECK_EQ(b0.kv_groups[0].d.n_head_kv, 2);
    CHECK_EQ(b0.kv_groups[1].d.n_head_kv, 24);
    CHECK_EQ(b0.kv_groups[2].d.n_head_kv, 40);   /* 2*8 + 24 */

    /* Two collectives per layer (the block's and the feed-forward's column-parallel projections)
     * plus one for the vocab-sharded embedding, and no others. */
    CHECK_EQ(count_op(b0, "all_reduce"), 17);
    CHECK_EQ(join(op_names(b0)), join(program_ops(/*tp=*/true)));

    const RecOp* ar = find_op(b0, "all_reduce");
    CHECK_EQ(pint(ar, "world_size"), 2);
    CHECK_EQ(pint(ar, "exact"), 1);           /* must be stated, or no kernel matches */
    CHECK_EQ(param(ar, "numel")->kind, RAD_P_RANGE);
    CHECK_EQ(param(ar, "numel")->ihi, 256LL * 5120);

    /* The vocabulary split is ragged: ceil(total/world) rows on every rank but the last, which
     * takes the rest. This must match the rule core/engine.cpp restates and checks; since 248320
     * divides by two, the sum and shard are asserted rather than a value "floor" would also give. */
    const RecWeight* lm0 = find_w(b0, "output.weight");
    const RecWeight* lm1 = find_w(b1, "output.weight");
    CHECK_EQ(lm0->d.shape[0] + lm1->d.shape[0], 248320);
    CHECK_EQ(lm0->d.shape[0], (248320 + 1) / 2);
    CHECK_EQ(lm0->d.shard, RAD_SHARD_ROW);
    CHECK_EQ(lm1->d.shard, RAD_SHARD_ROW);
    CHECK_EQ(pint(find_op(b0, "logits_gemm"), "n_vocab"), lm0->d.shape[0]);
    /* The draft head stays whole on every rank: its argmax is a row_topk over one rank's plane
     * that bypasses the sampler's merge, so a sharded plane would only propose tokens from that
     * rank's half. */
    if (const RecWeight* dh = find_w(b0, "mtp.draft_head.weight")) {
        CHECK_EQ(dh->d.shape[0], 248320);
        CHECK_EQ(dh->d.shard, RAD_SHARD_NONE);
    }
    /* The embedding uses the same ragged split as the lm_head (whole, it would be gigabytes of
     * replicated bf16 per card). The shards sum to the vocabulary and each rank's embed_lookup gets
     * its slice's vocab_offset. */
    const RecWeight* te0 = find_w(b0, "token_embd.weight");
    const RecWeight* te1 = find_w(b1, "token_embd.weight");
    CHECK_EQ(te0->d.shape[0] + te1->d.shape[0], 248320);
    CHECK_EQ(te0->d.shape[0], (248320 + 1) / 2);
    CHECK_EQ(te0->d.shard, RAD_SHARD_ROW);
    CHECK_EQ(te1->d.shard, RAD_SHARD_ROW);
    CHECK_EQ(te0->d.access, RAD_ACCESS_VOCAB);
    CHECK_EQ(pint(find_op(b0, "embed_lookup"), "n_vocab"), te0->d.shape[0]);
    CHECK_EQ(pint(find_op(b0, "embed_lookup"), "vocab_offset"), 0);
    CHECK_EQ(pint(find_op(b1, "embed_lookup"), "vocab_offset"), te0->d.shape[0]);

    /* A rank count that does not divide the heads is refused, not rounded. */
    RadBuilder b5;
    RadBuildCtx c5 = build_ctx(0, 5);
    CHECK_EQ(qwen35_bf16::declare(&b5, &meta, &c5), RAD_E_INVAL);

    /* With one rank there are no collectives. */
    RadBuilder bs;
    RadBuildCtx cs = build_ctx(0, 1);
    CHECK_OK(qwen35_bf16::declare(&bs, &meta, &cs));
    CHECK_EQ(count_op(bs, "all_reduce"), 0);
}

TEST(a_decode_step_issues_both_layer_types_in_order) {
    RadBuilder b;
    RadModelMeta meta = qwen35_meta();
    RadBuildCtx  ctx  = build_ctx();
    CHECK_OK(qwen35_bf16::declare(&b, &meta, &ctx));

    RadBatch batch = decode_batch();
    RadCtx c{ .b = &b, .batch = &batch };
    qwen35_bf16::step(&c, &batch);
    CHECK_LINT(b, &c);

    std::vector<std::string> want = { "embed_lookup" };
    for (int l = 0; l < 8; ++l) {
        if ((l + 1) % 4 == 0) {
            /* Issue order differs from declare order in one place: kv_store writes the cache
             * before attn_paged reads it. */
            const char* seq[] = { "rmsnorm", "gemm_nt", "gemm_nt", "gemm_nt",
                                  "rmsnorm", "rmsnorm", "rope", "rope",
                                  "kv_store", "attn_paged",
                                  "sigmoid", "mul", "gemm_nt", "add" };
            for (const char* s : seq) want.push_back(s);
        } else {
            /* Decode takes the recurrent path, which folds in the gated norm. */
            const char* seq[] = { "rmsnorm", "gemm_nt", "gemm_nt",
                                  "gdn_conv_update", "gdn_recurrent_update", "gemm_nt", "add" };
            for (const char* s : seq) want.push_back(s);
        }
        for (const char* s : { "rmsnorm", "gemm_nt", "silu_mul", "gemm_nt", "add" })
            want.push_back(s);
    }
    want.push_back("rmsnorm");
    want.push_back("gather_rows");
    want.push_back("logits_gemm");
    CHECK_EQ(join(issued_ops(b, c)), join(want));

    /* The ranged value: RAD_N_BATCH for token-ranged ops, the query length for q_len-banded ops,
     * an explicit row count where rows are tokens x heads, and n_out for the two vocabulary ops,
     * whose band is the number of sampled rows, not n_tok. */
    for (const auto& i : c.issues) {
        const RecOp* o = b.op_of(i.op);
        if (!o) continue;
        if (o->op == "attn_paged" || o->op == "gdn_conv_update" ||
            o->op == "gdn_recurrent_update")
            CHECK_EQ(i.n, (int64_t)batch.max_q_len);
        else if (o->op == "sigmoid")
            CHECK_EQ(i.n, batch.n_tok * 24);
        else if (o->op == "rmsnorm")
            /* Three rmsnorm row counts: layer pre-norms over tokens (RAD_N_BATCH), and the
             * per-head q and k norms at tokens x n_head and tokens x n_head_kv. */
            CHECK(i.n == RAD_N_BATCH || i.n == batch.n_tok * 24 || i.n == batch.n_tok * 4);
        else if (o->op == "gather_rows" || o->op == "logits_gemm")
            CHECK_EQ(i.n, batch.n_out);
        else
            CHECK_EQ(i.n, RAD_N_BATCH);
    }

    /* Every operand is a declared handle or a batch pointer, and every buffer operand carries the
     * step's row count, not the declared extent: kernels read extents from operands, so an
     * un-narrowed operand would compute a one-row decode over the whole arena. */
    for (const auto& i : c.issues)
        for (const auto& od : i.opd) {
            if (od.kind == RAD_OPK_BUF) {
                CHECK(od.handle >= 1 && od.handle <= b.bufs.size());
                CHECK_EQ(od.rows, batch.n_tok);
            }
            if (od.kind == RAD_OPK_WEIGHT) CHECK(od.handle >= 1 && od.handle <= b.weights.size());
        }
}

TEST(a_prefill_step_takes_the_chunked_gdn_path) {
    RadBuilder b;
    RadModelMeta meta = qwen35_meta();
    RadBuildCtx  ctx  = build_ctx();
    CHECK_OK(qwen35_bf16::declare(&b, &meta, &ctx));

    RadBatch batch = prefill_batch();
    RadCtx c{ .b = &b, .batch = &batch };
    qwen35_bf16::step(&c, &batch);
    CHECK_LINT(b, &c);

    std::vector<std::string> got = issued_ops(b, c);
    int n_prep = 0, n_scan = 0, n_recur = 0, n_gnorm = 0;
    for (const auto& s : got) {
        if (s == "gdn_conv_prep")        ++n_prep;
        if (s == "gdn_chunk_scan")       ++n_scan;
        if (s == "gdn_recurrent_update") ++n_recur;
        if (s == "gdn_gated_rmsnorm")    ++n_gnorm;
    }
    CHECK_EQ(n_prep, 6);
    CHECK_EQ(n_scan, 6);
    CHECK_EQ(n_gnorm, 6);
    CHECK_EQ(n_recur, 0);      /* declared but not issued in prefill */

    /* The decay and beta inputs are the last 2*n_head_v columns of the projection row: read
     * inside gdn_conv_prep on the chunked path, as strided views on the recurrent one. */
    const RecOp* cp = nullptr;
    for (const auto& i : c.issues) {
        const RecOp* o = b.op_of(i.op);
        if (o && o->op == "gdn_conv_prep") {
            cp = o;
            /* Sixteen operands, inputs before outputs (docs/OPS.md, "Linear attention").
             * `a` and `b_gate` (the recurrent path's strided views) are passed although optional:
             * libr4d dereferences them and `cache_idx` unconditionally, so omitting them would
             * silently resolve the layer to libref. */
            CHECK_EQ((int)i.opd.size(), 16);
            CHECK_EQ(i.opd[2].kind, (uint8_t)RAD_OPK_NONE);   /* no conv bias on this model */
            CHECK_EQ(i.opd[5].kind, (uint8_t)RAD_OPK_KV);     /* the conv state */
            CHECK_EQ(i.opd[6].rows, batch.n_seq + 1);         /* cu_seqlens */
            CHECK_EQ(i.opd[7].offset, 10240);                 /* a */
            CHECK_EQ(i.opd[7].cols, 48);
            CHECK_EQ(i.opd[8].offset, 10288);                 /* b_gate */
            CHECK_EQ(i.opd[10].rows, batch.n_seq);            /* has_init == ctx_lens */
            break;
        }
    }
    CHECK(cp != nullptr);

    /* The scan reads and writes the recurrent state group, as h0 and ht. */
    for (const auto& i : c.issues) {
        const RecOp* o = b.op_of(i.op);
        if (o && o->op == "gdn_chunk_scan") {
            /* Eleven: the state index after the two KV operands makes the scan write the
             * sequence's manager-assigned slot, not its batch row. */
            CHECK_EQ((int)i.opd.size(), 11);
            CHECK_EQ(i.opd[6].kind, (uint8_t)RAD_OPK_KV);
            CHECK_EQ(i.opd[9].kind, (uint8_t)RAD_OPK_KV);
            CHECK_EQ(i.opd[10].rows, batch.n_seq);
            break;
        }
    }
}

TEST(the_recurrent_path_slices_a_and_b_out_of_the_projection_row) {
    RadBuilder b;
    RadModelMeta meta = qwen35_meta();
    RadBuildCtx  ctx  = build_ctx();
    CHECK_OK(qwen35_bf16::declare(&b, &meta, &ctx));

    RadBatch batch = decode_batch();
    RadCtx c{ .b = &b, .batch = &batch };
    qwen35_bf16::step(&c, &batch);
    CHECK_LINT(b, &c);

    bool seen = false;
    for (const auto& i : c.issues) {
        const RecOp* o = b.op_of(i.op);
        if (!o || o->op != "gdn_recurrent_update") continue;
        seen = true;
        /* Sixteen, as both kernel registries declare for gdn_recurrent_update and
         * core/runtime/issue.cpp requires. The count comes from the schema, since this harness
         * only records operands. The last two (the folded out-projection quantiser) are unused by
         * the bf16 block; operands are positional, so an absent optional operand is a null
         * operand, not a shorter list. */
        CHECK_EQ((int)i.opd.size(), 16);
        CHECK_EQ(i.opd[14].kind, (uint8_t)RAD_OPK_NONE);
        CHECK_EQ(i.opd[15].kind, (uint8_t)RAD_OPK_NONE);
        CHECK_EQ(i.opd[3].offset, 10240);      /* a: first column after the conv row */
        CHECK_EQ(i.opd[3].cols, 48);
        CHECK_EQ(i.opd[4].offset, 10288);      /* b: one per value head after a */
        CHECK_EQ(i.opd[4].cols, 48);
        CHECK_EQ(i.opd[7].kind, (uint8_t)RAD_OPK_KV);
        break;
    }
    CHECK(seen);
}

TEST(what_the_plugin_refuses) {
    RadModelMeta meta = qwen35_meta();

    /* A drafter would need a second set of per-rank handles and name-map namespace; nothing
     * unimplemented returns success (spec §17). */
    RadBuilder bd;
    RadBuildCtx cd = build_ctx();
    cd.is_draft = 1;
    CHECK_EQ(qwen35_bf16::declare(&bd, &meta, &cd), RAD_E_UNSUPPORTED);

    /* A routed (MoE) checkpoint is a different graph. */
    RadBuilder bm;
    RadModelMeta moe = meta;
    moe.n_expert = 128;
    moe.n_expert_used = 8;
    RadBuildCtx cm = build_ctx();
    CHECK_EQ(qwen35_bf16::declare(&bm, &moe, &cm), RAD_E_UNSUPPORTED);

    /* A container that does not describe the linear layers is refused, not defaulted; a guessed
     * head count would load and produce wrong text. */
    RadBuilder bn;
    RadModelMeta bare = meta;
    bare.n_kv = 2;                 /* interval and rope width only; no ssm keys */
    RadBuildCtx cn = build_ctx();
    CHECK_EQ(qwen35_bf16::declare(&bn, &bare, &cn), RAD_E_INVAL);

    /* So is one that omits the rotary width. */
    RadBuilder br;
    RadModelMeta norot = meta;
    static const char* rk[] = { "qwen35.full_attention_interval", "qwen35.ssm.state_size",
                                "qwen35.ssm.group_count", "qwen35.ssm.time_step_rank",
                                "qwen35.ssm.inner_size", "qwen35.ssm.conv_kernel" };
    static const char* rv[] = { "4", "128", "16", "48", "6144", "4" };
    norot.n_kv = 6; norot.kv_key = rk; norot.kv_val = rv;
    RadBuildCtx cr = build_ctx();
    CHECK_EQ(qwen35_bf16::declare(&br, &norot, &cr), RAD_E_INVAL);
}

TEST(the_mtp_layer_sits_beside_the_trunk_and_not_inside_it) {
    /* `nextn_predict_layers` is not part of the layer count in this family: Qwen3.8-27B-FP8 sets
     * num_hidden_layers = 64, lists 64 layer_types, ships layers 0..63 under
     * `model.language_model.layers`, and keeps its MTP block in a separate file under `mtp.`.
     * Subtracting it would drop the last (full-attention) trunk layer and silently run one layer
     * short. So every declared layer is a trunk layer and `nextn` does not change the graph. */
    RadBuilder b;
    RadModelMeta meta = qwen35_meta();
    static const char* mk[] = { "qwen35.full_attention_interval", "qwen35.rope.dimension_count",
                                "qwen35.ssm.state_size", "qwen35.ssm.group_count",
                                "qwen35.ssm.time_step_rank", "qwen35.ssm.inner_size",
                                "qwen35.ssm.conv_kernel", "qwen35.nextn_predict_layers" };
    static const char* mv[] = { "4", "64", "128", "16", "48", "6144", "4", "1" };
    meta.n_kv = 8; meta.kv_key = mk; meta.kv_val = mv;
    RadBuildCtx ctx = build_ctx();
    CHECK_OK(qwen35_bf16::declare(&b, &meta, &ctx));

    /* The same graph as without nextn. */
    CHECK_EQ(join(op_names(b)), join(program_ops(/*tp=*/false)));
    /* The last trunk layer, blk.7, is declared; (7 + 1) % 4 == 0 makes it full attention, the
     * layer a subtraction would drop. */
    CHECK(find_w(b, "blk.7.attn_norm.weight") != nullptr);
    CHECK(find_w(b, "blk.8.attn_norm.weight") == nullptr);
}

/* The PLE windowed ops are issued once per half of the step, and the halves differ in whether the
 * ops see `num_accepted`, which picks their write-back layout. Decode rows may reject drafts, so
 * `ngram_ids` and `ple_conv` must see it; a prefill chunk commits everything, so they must not, and
 * the chunk's tail stays at offset zero for the scheduler's `num_accepted` of 1 next step. A mixed
 * step therefore needs two issues; a pure step issues one. */
TEST(the_ple_windows_are_issued_once_per_half_of_a_step) {
    using namespace rad::arch;
    RadBuilder b;
    Names nm("");
    Geom g{};
    g.n_layer = 1; g.n_embd = 64; g.max_tok = 64; g.max_seqs = 4; g.max_spec = 3;
    RadBufDecl hd{};
    hd.dtype = RAD_BF16; hd.rank = 2; hd.shape[0] = g.max_tok; hd.shape[1] = 4 * g.n_embd;
    PleLayer::Wire w{};
    w.h = rad_decl_buffer(&b, "h", &hd);
    PleLayer::Config pc{};
    pc.hc = 4; pc.embed_dim = 32; pc.heads = 4; pc.ngram = 3; pc.eos = 7; pc.rows = 1000;
    pc.shards = 2; pc.conv_width = 4; pc.dilation = 3;
    PleLayer::Src src{};
    src.shard_prefix = "ple.shard_"; src.shard_suffix = ".weight"; src.mult = "ple.mult";
    src.vocab_sizes = "ple.vsz"; src.offsets = "ple.off"; src.key_proj = "ple.k";
    src.value_proj = "ple.v"; src.norm_key = "ple.nk"; src.norm_query = "ple.nq";
    src.norm_conv = "ple.nc"; src.conv1d = "ple.conv";
    PleLayer ple;
    CHECK_OK(ple.declare(&b, nm, g, pc, 0, w, src));

    /* Two decode rows (a verify of 4 and a plain decode of 1) and one prefill chunk of 6. */
    static const int32_t tok[11] = { 1, 2, 3, 4, 5, 10, 11, 12, 13, 14, 15 };
    static const int32_t cu[4]   = { 0, 4, 5, 11 };
    static const int32_t ctxl[3] = { 40, 30, 12 };
    static const int32_t nacc[3] = { 2, 1, 1 };
    static int32_t tk_idx[3] = { 5, 6, 7 }, cv_idx[3] = { 1, 2, 3 };
    RadKVGroupBatch kv[2]{};
    kv[0].group = ple.kv_tok;  kv[0].state_index = tk_idx;
    kv[1].group = ple.kv_conv; kv[1].state_index = cv_idx;

    RadBatch mixed{};
    mixed.phase = RAD_PHASE_MIXED;
    mixed.n_tok = 11; mixed.n_seq = 3;
    mixed.n_seq_decode = 2; mixed.n_tok_decode = 5;
    mixed.token_ids = tok; mixed.cu_seqlens = cu; mixed.ctx_lens = ctxl;
    mixed.num_accepted = nacc;
    mixed.n_kv_groups = 2; mixed.kv = kv;

    RadCtx c{ .b = &b, .batch = &mixed };
    /* The hash is issued at the top of the step and the rest at the layer. */
    ple.ids(&c, &mixed);
    ple.step(&c, &mixed);

    const char* want[] = { "ngram_ids", "ngram_ids", "embed_lookup_q", "cast", "gemm_nt",
                           "gemm_nt", "ple_gate", "ple_conv", "ple_conv", "add" };
    std::vector<std::string> wv(want, want + 10);
    CHECK_EQ(join(issued_ops(b, c)), join(wv));
    REQUIRE(c.issues.size() == 10);

    /* The projections read the gather's rows from the card: the copy reads the gather's output
     * and both GEMMs read the copy, never the host buffer. */
    {
        const RecIssue& gth = c.issues[2];
        const RecIssue& cp  = c.issues[3];
        REQUIRE(gth.opd.size() == 5 && cp.opd.size() == 2);
        CHECK_EQ(cp.opd[0].handle, gth.opd[3].handle);
        CHECK_EQ(cp.opd[0].rows, (int64_t)11);
        CHECK(cp.opd[1].handle != gth.opd[3].handle);
        CHECK_EQ(c.issues[4].opd[0].handle, cp.opd[1].handle);
        CHECK_EQ(c.issues[5].opd[0].handle, cp.opd[1].handle);
    }

    /* ngram_ids: tok, state, cu, 3 weights, cache_idx, has_init, num_accepted, ids, ahead_ids. */
    {
        const RecIssue& d = c.issues[0];
        const RecIssue& p = c.issues[1];
        REQUIRE(d.opd.size() == 11 && p.opd.size() == 11);
        /* No following prompt (n_ahead 0); a decode half never has one. */
        CHECK_EQ(d.opd[10].kind, (uint8_t)RAD_OPK_NONE);
        CHECK_EQ(p.opd[10].kind, (uint8_t)RAD_OPK_NONE);
        CHECK_EQ(d.n, (int64_t)5);
        CHECK_EQ(d.opd[0].rows, (int64_t)5);
        CHECK(d.opd[2].raw == (void*)cu);             CHECK_EQ(d.opd[2].rows, (int64_t)3);
        CHECK(d.opd[6].raw == (void*)tk_idx);         CHECK_EQ(d.opd[6].rows, (int64_t)2);
        CHECK(d.opd[7].raw == (void*)ctxl);
        CHECK_EQ(d.opd[8].kind, (uint8_t)RAD_OPK_RAW);
        CHECK(d.opd[8].raw == (void*)nacc);           CHECK_EQ(d.opd[8].rows, (int64_t)2);
        CHECK_EQ(d.opd[9].rows, (int64_t)5);

        CHECK_EQ(p.n, (int64_t)11);
        CHECK_EQ(p.opd[0].rows, (int64_t)11);         /* token operands stay at their base */
        CHECK(p.opd[2].raw == (void*)(cu + 2));       CHECK_EQ(p.opd[2].rows, (int64_t)2);
        CHECK(p.opd[6].raw == (void*)(tk_idx + 2));   CHECK_EQ(p.opd[6].rows, (int64_t)1);
        CHECK(p.opd[7].raw == (void*)(ctxl + 2));
        CHECK_EQ(p.opd[8].kind, (uint8_t)RAD_OPK_NONE);
        CHECK_EQ(p.opd[9].rows, (int64_t)11);
    }
    /* ple_conv: x, w, state, cu, resid, cache_idx, has_init, num_accepted, y. */
    {
        const RecIssue& d = c.issues[7];
        const RecIssue& p = c.issues[8];
        REQUIRE(d.opd.size() == 9 && p.opd.size() == 9);
        CHECK_EQ(d.n, (int64_t)5);
        CHECK_EQ(d.opd[0].rows, (int64_t)5);
        CHECK(d.opd[3].raw == (void*)cu);
        CHECK(d.opd[5].raw == (void*)cv_idx);
        CHECK(d.opd[7].raw == (void*)nacc);
        CHECK_EQ(d.opd[8].rows, (int64_t)5);

        CHECK_EQ(p.n, (int64_t)11);
        CHECK_EQ(p.opd[0].rows, (int64_t)11);
        CHECK(p.opd[3].raw == (void*)(cu + 2));
        CHECK(p.opd[5].raw == (void*)(cv_idx + 2));
        CHECK(p.opd[6].raw == (void*)(ctxl + 2));
        CHECK_EQ(p.opd[7].kind, (uint8_t)RAD_OPK_NONE);
        CHECK_EQ(p.opd[8].rows, (int64_t)11);
    }

    /* A pure step issues one half: a decode step passes `num_accepted`, a prefill step does not. */
    for (int phase : { (int)RAD_PHASE_DECODE, (int)RAD_PHASE_PREFILL }) {
        RadBatch pure = mixed;
        pure.phase = phase;
        pure.n_seq_decode = 0; pure.n_tok_decode = 0;   /* the phase decides, not these counts */
        RadCtx cp{ .b = &b, .batch = &pure };
        ple.ids(&cp, &pure);
        ple.step(&cp, &pure);
        int n_ids = 0, n_conv = 0;
        for (const auto& i : cp.issues) {
            const RecOp* o = b.op_of(i.op);
            if (!o) continue;
            const bool ids = o->op == "ngram_ids", conv = o->op == "ple_conv";
            if (!ids && !conv) continue;
            n_ids += ids; n_conv += conv;
            CHECK_EQ(i.n, (int64_t)11);
            const RadOperand& na = i.opd[ids ? 8 : 7];
            if (phase == RAD_PHASE_DECODE) CHECK(na.kind == RAD_OPK_RAW && na.raw == (void*)nacc);
            else                           CHECK_EQ(na.kind, (uint8_t)RAD_OPK_NONE);
        }
        CHECK_EQ(n_ids, 1);
        CHECK_EQ(n_conv, 1);
    }

    /* A following prompt rides the prefill half only: its ngram_ids reads `tok` that many tokens
     * further and writes their ids into the `ple_ids` rows after the step's, which the gather also
     * gets. The decode half never sees them. */
    {
        RadBatch ahead = mixed;
        ahead.n_ahead = 7;
        RadCtx ca{ .b = &b, .batch = &ahead };
        ple.ids(&ca, &ahead);
        ple.step(&ca, &ahead);
        REQUIRE(ca.issues.size() == 10);
        const RecIssue& d = ca.issues[0];
        const RecIssue& p = ca.issues[1];
        const RecIssue& gth = ca.issues[2];
        CHECK_EQ(d.opd[0].rows, (int64_t)5);
        CHECK_EQ(d.opd[10].kind, (uint8_t)RAD_OPK_NONE);
        CHECK_EQ(p.n, (int64_t)11);
        CHECK_EQ(p.opd[0].rows, (int64_t)(11 + 7));
        CHECK_EQ(p.opd[9].rows, (int64_t)11);
        CHECK_EQ(p.opd[10].kind, (uint8_t)RAD_OPK_BUF);
        CHECK_EQ(p.opd[10].rows, (int64_t)7);
        CHECK_EQ(p.opd[10].offset, (int64_t)(11 * pc.heads));
        REQUIRE(gth.opd.size() == 5);
        CHECK_EQ(gth.opd[4].kind, (uint8_t)RAD_OPK_BUF);
        CHECK_EQ(gth.opd[4].handle, p.opd[10].handle);
        CHECK_EQ(gth.opd[4].rows, (int64_t)7);
        CHECK_EQ(gth.opd[4].offset, (int64_t)(11 * pc.heads));
    }
}

/* ==================================================================== the sizing declare
 *
 * The activation arena is lent out by level, and a level is the plugin declaring again at a
 * smaller max_tok. The plugin must keep this safe: the sizing declare must not replace the state
 * its step reads (written at the real size), and must describe the same buffers with only their
 * rows smaller, since every other extent is a stride the real kernels were chosen for.
 *
 * Qwen3.8-Flash-Next's metadata, cut to eight layers. */
namespace {
const char* q4_keys[] = {
    "full_attention_interval", "hc_count", "hc_lowrank", "heads_per_ngram",
    "hidden_act", "indexer_budget", "indexer_compress_ratio", "indexer_head_dim",
    "indexer_n_heads", "layer_types", "linear_conv_kernel_dim", "linear_key_head_dim",
    "linear_num_key_heads", "linear_num_value_heads", "linear_value_head_dim",
    "make_ngram_vocab_size_divisible_by",
    "moe_intermediate_size", "mtp_num_hidden_layers", "ngram_size", "ngram_vocab_size_base",
    "num_experts", "num_experts_per_tok", "output_gate_type", "partial_rotary_factor",
    "ple_conv_kernel_size", "ple_embed_dim", "ple_layer_ids", "shared_expert_intermediate_size",
    "split_ngram_parts", "rope_parameters.partial_rotary_factor", "eos_token_id",
};
const char* q4_vals[] = {
    "4", "4", "320", "8",
    "silu", "2048", "4", "128",
    "4",
    "linear_attention linear_attention linear_attention full_attention "
    "linear_attention linear_attention linear_attention full_attention",
    "4", "128",
    "16", "48", "128", "128",
    "640", "1", "3", "20000000",
    "512", "10", "sigmoid", "0.25",
    "4", "2560", "2", "640",
    "128", "0.25", "248044",
};

RadModelMeta qwen4exp_meta() {
    RadModelMeta m{};
    m.arch_id     = "qwen4exp";
    m.name        = "test-q38-flashnext";
    m.quant       = "";
    m.n_layers    = 8;
    m.n_embd      = 2560;
    m.n_head      = 24;
    m.n_head_kv   = 2;
    m.head_dim    = 256;
    m.n_ff        = 640;
    m.n_vocab     = 248320;
    m.n_ctx_train = 262144;
    m.rms_eps     = 1e-6f;
    m.rope_theta  = 1e7f;
    m.rope_scale  = 1.0f;
    m.n_kv        = (int)(sizeof(q4_keys) / sizeof(q4_keys[0]));
    m.kv_key      = q4_keys;
    m.kv_val      = q4_vals;
    return m;
}
}  /* namespace */

/* ------------------------- fn4 BI's tracer: the request rule (RADIANCE_FN4_BITRACE) -------------------------
 *
 * Digest 17.12. item 1 (Qwen 4's short-prompt batch divergence): the census is one card run of a prompt ALONE and the
 * same prompt 2 / 4 / 8 times in a batch, compared row by row. Its whole value rests on the tracer following each of
 * those requests as its own request, whatever the step's other sequences are, and on the run SAYING SO when a request
 * is too wide or off-window to be traced -- otherwise an empty trace reads as an identical one. bt_plan is the rule
 * bt_flush writes from (the plugin calls it for every step), so what it decides here is what a card run carries. */
namespace {
/* One step as bt_flush hands it to bt_plan: sequence i runs on slot slots[i] at context ctx[i] with lens[i] query rows
 * from position pos0[i]; the rows of the sequences in order, cu ascending (the core's layout, decode sequences first
 * when `decode` counts them). */
struct BtrStep {
    std::vector<int32_t> cu, sid, pos, ql, cl;
    int64_t T = 0, S = 0, seqdec = 0;
    BtrStep(std::vector<int32_t> slots, std::vector<int32_t> ctx, std::vector<int32_t> pos0, std::vector<int32_t> lens)
        : sid(std::move(slots)), ql(std::move(lens)), cl(std::move(ctx)), S((int64_t)sid.size()) {
        cu.push_back(0);
        for (int64_t s = 0; s < S; ++s) {
            for (int32_t k = 0; k < ql[(size_t)s]; ++k) pos.push_back(pos0[(size_t)s] + k);
            cu.push_back((int32_t)pos.size());
        }
        T = (int64_t)pos.size();
    }
    void plan(qwen4exp_fp8::BiTr& t, qwen4exp_fp8::BiTrPlan& p) {
        qwen4exp_fp8::bt_plan(t, T, S, seqdec, cu.data(), sid, pos.data(), ql.data(), cl.data(), p);
    }
};
BtrStep btr_repeat(int n, int32_t slot0, int32_t ctx, int32_t len) {
    std::vector<int32_t> slots, ctxs, pos0, lens;
    for (int i = 0; i < n; ++i) {
        slots.push_back(slot0 + i);
        ctxs.push_back(ctx);
        pos0.push_back(ctx);
        lens.push_back(len);
    }
    return BtrStep(std::move(slots), std::move(ctxs), std::move(pos0), std::move(lens));
}
}  /* namespace */

TEST(qwen4exp_bitrace_plan_traces_one_request_alone_and_the_same_one_2_4_8_times_alike) {
    /* the item's cells: c1 / c2 / c4 / c8 of a short prompt, each request its own serial and every row traced */
    for (int n : {1, 2, 4, 8}) {
        qwen4exp_fp8::BiTr t{};
        BtrStep st = btr_repeat(n, /*slot0*/ 5, /*ctx*/ 0, /*len*/ 40);
        qwen4exp_fp8::BiTrPlan p;
        st.plan(t, p);
        CHECK(p.notes.empty());
        REQUIRE_EQ((int)p.fol.size(), n);
        REQUIRE_EQ((int)p.sel.size(), 40 * n);
        REQUIRE_EQ((int)p.selq.size(), 40 * n);
        for (int i = 0; i < n; ++i) {
            CHECK_EQ((int)p.fol[(size_t)i], 1);
            CHECK_EQ(st.sid[(size_t)i], i + 1);           /* serials 1..n, one a request, in slot order */
            for (int k = 0; k < 40; ++k) {                /* every row of every sequence, in its own sequence */
                const int row = i * 40 + k;
                CHECK_EQ(p.sel[(size_t)row], row);
                CHECK_EQ(p.selq[(size_t)row], i);
                CHECK_EQ(st.pos[(size_t)row], k);
            }
        }
    }
}

TEST(qwen4exp_bitrace_plan_keeps_a_serial_across_steps_and_gives_a_reused_slot_a_new_one) {
    qwen4exp_fp8::BiTr t{};
    qwen4exp_fp8::BiTrPlan p;
    BtrStep prefill = btr_repeat(1, 5, 0, 40);          /* the request's prefill: context 0, first row at 0 */
    prefill.plan(t, p);
    CHECK_EQ(prefill.sid[0], 1);
    CHECK_EQ((int)p.sel.size(), 40);
    BtrStep decode({5}, {40}, {40}, {1});                   /* its decode at position 40: the same request */
    decode.plan(t, p);
    CHECK_EQ(decode.sid[0], 1);
    CHECK_EQ((int)p.fol[0], 1);
    CHECK_EQ((int)p.sel.size(), 1);
    CHECK(p.notes.empty());
    BtrStep next = btr_repeat(1, 5, 0, 30);              /* the slot reused by a new request: a new serial */
    next.plan(t, p);
    CHECK_EQ(next.sid[0], 2);
    CHECK_EQ((int)p.sel.size(), 30);
}

TEST(qwen4exp_bitrace_plan_says_why_a_request_is_not_traced) {
    qwen4exp_fp8::BiTr t{};
    qwen4exp_fp8::BiTrPlan p;
    /* a query wider than PLEN (128) is a long prefill, refused whole -- and said, not silently absent */
    BtrStep wide = btr_repeat(1, 5, 0, 200);
    wide.plan(t, p);
    CHECK_EQ((int)p.fol[0], 0);
    CHECK(p.sel.empty());
    REQUIRE_EQ((int)p.notes.size(), 1);
    CHECK_EQ(p.notes[0].why, 2);
    CHECK_EQ((int)p.notes[0].ctx, 0);
    CHECK_EQ((int)p.notes[0].ql, 200);
    /* a request first seen mid-stream (its first row is not where its context puts it) is not a probe */
    qwen4exp_fp8::BiTr t2{};
    BtrStep mid({5}, {100}, {100}, {1});
    mid.plan(t2, p);
    CHECK_EQ((int)p.fol[0], 0);
    REQUIRE_EQ((int)p.notes.size(), 1);
    CHECK_EQ(p.notes[0].why, 1);
    CHECK_EQ((int)p.notes[0].pos, 100);
    /* followed, but every row below PMIN (a run with PMIN set beside a cold request): traced is not carried */
    qwen4exp_fp8::BiTr t3{};
    t3.pmin = 300;
    BtrStep past({5}, {0}, {0}, {4});
    past.plan(t3, p);
    CHECK_EQ((int)p.fol[0], 1);
    CHECK(p.sel.empty());
    REQUIRE_EQ((int)p.notes.size(), 1);
    CHECK_EQ(p.notes[0].why, 3);
    /* the window's own edge: a hit sibling at 250, 12 rows, PMIN 250 / PMAX 256 carries 250..255 */
    qwen4exp_fp8::BiTr t4{};
    t4.pmin = 250;
    BtrStep edge({5}, {250}, {250}, {12});
    edge.plan(t4, p);
    CHECK_EQ((int)p.fol[0], 1);
    REQUIRE_EQ((int)p.sel.size(), 6);
    CHECK_EQ(edge.pos[(size_t)p.sel[0]], 250);
    CHECK_EQ(edge.pos[(size_t)p.sel[5]], 255);
    CHECK(p.notes.empty());
}

TEST(qwen4exp_bitrace_plan_follows_a_prefix_hit_sibling_only_with_pmin) {
    /* the server's prefix cache hands requests 2..8 a hit: without PMIN they are not probes (and the run says so),
     * with PMIN they are, from the hit's first position */
    qwen4exp_fp8::BiTr t{};
    qwen4exp_fp8::BiTrPlan p;
    BtrStep hit = btr_repeat(2, 5, 32, 40);
    hit.plan(t, p);
    CHECK_EQ((int)p.sel.size(), 0);
    REQUIRE_EQ((int)p.notes.size(), 2);
    CHECK_EQ(p.notes[0].why, 1);
    qwen4exp_fp8::BiTr t2{};
    t2.pmin = 32;                                          /* a run with RADIANCE_FN4_BITRACE_PMIN=32 */
    BtrStep hit2 = btr_repeat(2, 5, 32, 40);
    hit2.plan(t2, p);
    CHECK(p.notes.empty());
    CHECK_EQ((int)p.sel.size(), 80);
    CHECK_EQ((int)p.fol[0], 1);
    CHECK_EQ((int)p.fol[1], 1);
    CHECK_EQ(hit2.sid[0], 1);
    CHECK_EQ(hit2.sid[1], 2);
    CHECK_EQ(hit2.pos[(size_t)p.sel[0]], 32);
}

TEST(qwen4exp_bitrace_plan_follows_a_newcomer_beside_decodes_of_a_mixed_step) {
    /* c4 of a short prompt arriving while three others decode: the newcomer is its own request and its rows are traced
     * (this is the shape the 2/4/8 cells meet when the batch is not built in one step) */
    qwen4exp_fp8::BiTr t{};
    qwen4exp_fp8::BiTrPlan p;
    BtrStep first = btr_repeat(3, 5, 0, 40);             /* three requests prefilled together */
    first.plan(t, p);
    CHECK_EQ(first.sid[2], 3);
    BtrStep mixed({5, 6, 7}, {40, 40, 0}, {40, 40, 0}, {1, 1, 40});
    mixed.seqdec = 2;                                      /* the core lays decode sequences first */
    mixed.plan(t, p);
    CHECK(p.notes.empty());
    CHECK_EQ(mixed.sid[0], 1);                             /* the decoders keep their serials */
    CHECK_EQ(mixed.sid[1], 2);
    CHECK_EQ(mixed.sid[2], 4);                             /* the newcomer takes the next one */
    REQUIRE_EQ((int)p.fol.size(), 3);
    CHECK_EQ((int)p.fol[0], 1);
    CHECK_EQ((int)p.fol[1], 1);
    CHECK_EQ((int)p.fol[2], 1);
    REQUIRE_EQ((int)p.sel.size(), 42);                     /* 1 + 1 decode rows and the newcomer's 40 */
    CHECK_EQ(p.selq[0], 0);
    CHECK_EQ(p.selq[1], 1);
    CHECK_EQ(p.selq[2], 2);
}

TEST(qwen4exp_pass_key_reuses_only_proven_uniform_prefill_grids) {
    RadModelMeta meta = qwen4exp_meta();
    RadBuildCtx build = build_ctx(0, 1);
    build.max_tok = 64; build.max_seqs = 2; build.max_spec = 0; build.max_ctx = 65536;
    RadBuilder graph;
    REQUIRE_EQ(qwen4exp_fp8::declare(&graph, &meta, &build), RAD_OK);
    rad_kvgroup kv_full = 0;
    for (size_t i = 0; i < graph.kv_groups.size(); ++i)
        if (graph.kv_groups[i].name.find("kv_attn") != std::string::npos) {
            kv_full = (rad_kvgroup)(i + 1);
            break;
        }
    REQUIRE(kv_full != 0);

    RadCtx ctx{};
    RadKVGroupBatch group{};
    group.group = kv_full;
    RadBatch batch{};
    batch.phase = RAD_PHASE_PREFILL;
    batch.n_tok = 64; batch.n_seq = 1; batch.max_q_len = 64;
    /* The split law uses the declared launch context, not this rounded live-batch bound. */
    batch.max_ctx_len = 1024; batch.n_kv_groups = 1; batch.kv = &group;
    int32_t used[1] = {2304};
    const uint64_t key6 = qwen4exp_fp8::pass_key(&ctx, &batch, used);
    CHECK(key6 != 0);
    used[0] = 2305;
    CHECK_EQ(qwen4exp_fp8::pass_key(&ctx, &batch, used), key6);
    used[0] = 3072;
    CHECK(qwen4exp_fp8::pass_key(&ctx, &batch, used) != key6);

    /* Same rounded live bound, different exact grids under the launcher's model context. */
    used[0] = 896;
    const uint64_t key_896 = qwen4exp_fp8::pass_key(&ctx, &batch, used);
    used[0] = 1152;
    CHECK(qwen4exp_fp8::pass_key(&ctx, &batch, used) != key_896);

    /* A shorter one-sequence chunk still proves q_len = n_tok; do not require the model max_tok. */
    used[0] = 2304;
    batch.n_tok = 32; batch.max_q_len = 32;
    const uint64_t key_chunk = qwen4exp_fp8::pass_key(&ctx, &batch, used);
    CHECK(key_chunk != 0);
    CHECK(key_chunk != key6);
    batch.n_tok = 64; batch.max_q_len = 64;

    batch.phase = RAD_PHASE_MIXED;
    CHECK_EQ(qwen4exp_fp8::pass_key(&ctx, &batch, used), (uint64_t)0);
    batch.phase = RAD_PHASE_PREFILL; batch.draft_pass = 0; batch.n_seq = 2;
    CHECK_EQ(qwen4exp_fp8::pass_key(&ctx, &batch, used), (uint64_t)0);
    batch.n_seq = 1; used[0] = 0;
    CHECK_EQ(qwen4exp_fp8::pass_key(&ctx, &batch, used), (uint64_t)0);
}

/* Decode, verify and draft passes are recorded, keyed by the cap their live KV length puts on a
 * split launcher (eight 48-key tiles a split, binding below 64 splits): one key within a level, another
 * across it, the same past the last level, and none without a host summary or in a mixed pass. A pass
 * left unkeyed (0) is issued op by op on every step (issue #402). */
TEST(qwen4exp_pass_key_keys_decode_verify_and_draft_by_the_split_cap) {
    RadModelMeta meta = qwen4exp_meta();
    RadBuildCtx build = build_ctx(0, 1);
    build.max_tok = 64; build.max_seqs = 2; build.max_spec = 5; build.max_ctx = 65536;
    RadBuilder graph;
    REQUIRE_EQ(qwen4exp_fp8::declare(&graph, &meta, &build), RAD_OK);
    rad_kvgroup kv_full = 0;
    for (size_t i = 0; i < graph.kv_groups.size(); ++i)
        if (graph.kv_groups[i].name.find("kv_attn") != std::string::npos) {
            kv_full = (rad_kvgroup)(i + 1);
            break;
        }
    REQUIRE(kv_full != 0);

    RadCtx ctx{};
    RadKVGroupBatch group{};
    group.group = kv_full;
    RadBatch batch{};
    batch.phase = RAD_PHASE_DECODE; batch.n_spec = 5;
    batch.n_tok = 6; batch.n_seq = 1; batch.max_q_len = 6;
    batch.max_ctx_len = 1024; batch.n_kv_groups = 1; batch.kv = &group;
    int32_t used[1] = {400};                      /* 9 tiles: level 1 (337-720 keys) */
    const uint64_t verify1 = qwen4exp_fp8::pass_key(&ctx, &batch, used);
    CHECK(verify1 != 0);
    used[0] = 720;
    CHECK_EQ(qwen4exp_fp8::pass_key(&ctx, &batch, used), verify1);
    used[0] = 721;                                /* 16 tiles: level 2 */
    CHECK(qwen4exp_fp8::pass_key(&ctx, &batch, used) != verify1);
    used[0] = 300;                                /* 7 tiles: level 0 */
    CHECK(qwen4exp_fp8::pass_key(&ctx, &batch, used) != verify1);
    used[0] = 30000;                              /* past 64 splits' 24,576 keys: one key */
    const uint64_t verify_long = qwen4exp_fp8::pass_key(&ctx, &batch, used);
    used[0] = 60000;
    CHECK_EQ(qwen4exp_fp8::pass_key(&ctx, &batch, used), verify_long);

    used[0] = 400;
    batch.n_spec = 0; batch.n_tok = 1; batch.max_q_len = 1;
    CHECK(qwen4exp_fp8::pass_key(&ctx, &batch, used) != 0);   /* plain decode */
    batch.draft_pass = -1;
    CHECK(qwen4exp_fp8::pass_key(&ctx, &batch, used) != 0);   /* the MTP head's draft pass */

    used[0] = 0;
    CHECK_EQ(qwen4exp_fp8::pass_key(&ctx, &batch, used), (uint64_t)0);
    used[0] = 400; batch.draft_pass = 0; batch.phase = RAD_PHASE_MIXED;
    CHECK_EQ(qwen4exp_fp8::pass_key(&ctx, &batch, used), (uint64_t)0);
}

/* Qwen loop round 72, QUEUE Q152 (FINDINGS TEST note 04:05: lever VBA's answers beside load differed from alone, then an audit stopped
 * the engine: 'draft pass 0 at 96 tokens issued differently from its recording'): a decode step whose sequences verify at different
 * depths issues by each sequence's rows (att_bi's per-sequence launches, the lm_head's alone height classes, the final read), so its
 * recording key must carry that pattern -- n_tok / n_seq do not (12 rows over 4 sequences is '3 a sequence' whatever the split). */
TEST(ideas_vba_uneven_decode_steps_key_their_depth_pattern) {
    auto& abf = rad::arch::fn4_attbi_flag();
    auto& vba = rad::arch::fn4_vba_flag();
    const int ab0 = abf.load(), vb0 = vba.load();
    RadModelMeta meta = qwen4exp_meta();
    RadBuildCtx build = build_ctx(0, 1);
    build.max_tok = 64; build.max_seqs = 4; build.max_spec = 3; build.max_ctx = 65536;
    RadBuilder graph;
    REQUIRE_EQ(qwen4exp_fp8::declare(&graph, &meta, &build), RAD_OK);
    rad_kvgroup kv_full = 0;
    for (size_t i = 0; i < graph.kv_groups.size(); ++i)
        if (graph.kv_groups[i].name.find("kv_attn") != std::string::npos) {
            kv_full = (rad_kvgroup)(i + 1);
            break;
        }
    REQUIRE(kv_full != 0);
    int32_t su[4] = { 900, 1200, 30000, 400 };
    RadCtx ctx{};
    RadKVGroupBatch group{};
    group.group = kv_full;
    group.seqused_h = su;
    RadBatch batch{};
    batch.phase = RAD_PHASE_DECODE; batch.n_spec = 3;
    batch.n_tok = 12; batch.n_seq = 4; batch.max_q_len = 4;
    batch.max_ctx_len = 30000; batch.n_kv_groups = 1; batch.kv = &group;
    int32_t used[1] = { 30000 };
    const int32_t uni[5] = { 0, 3, 6, 9, 12 }, pa[5] = { 0, 4, 6, 9, 12 }, pb[5] = { 0, 2, 6, 9, 12 }, pc[5] = { 0, 4, 5, 9, 12 };
    auto key = [&](const int32_t* cu) { batch.cu_seqlens = cu; return qwen4exp_fp8::pass_key(&ctx, &batch, used); };
    for (int ab : { 0, 6, 7 }) {
        abf.store(ab);
        vba.store(0);   /* NEGATIVE CONTROL = the defect: every 12-row split of 4 sequences one key */
        const uint64_t u0 = key(uni);
        CHECK(u0 != 0);
        CHECK_EQ(key(pa), u0);
        CHECK_EQ(key(pb), u0);
        vba.store(1);
        CHECK_EQ(key(uni), u0);                    /* a uniform step keeps today's key word for word */
        const uint64_t ka = key(pa), kb = key(pb), kc = key(pc);
        CHECK(ka != 0); CHECK(kb != 0); CHECK(kc != 0);
        CHECK(ka != u0); CHECK(kb != u0); CHECK(kc != u0);
        CHECK(ka != kb); CHECK(ka != kc); CHECK(kb != kc);
        CHECK_EQ(key(pa), ka);                     /* the same pattern, the same key */
        CHECK_EQ(ka & 0xffull, u0 & 0xffull);      /* the split-cap level byte is kept */
        std::fprintf(stderr, "  VBA pass key att_bi %d: uniform %016llx | 4,2,3,3 %016llx | 2,4,3,3 %016llx | 4,1,4,3 %016llx\n", ab,
                     (unsigned long long)u0, (unsigned long long)ka, (unsigned long long)kb, (unsigned long long)kc);
    }
    abf.store(ab0); vba.store(vb0);
}

TEST(qwen4exp_yarn_reaches_attention_indexer_and_compressed_keys) {
    RadModelMeta meta = qwen4exp_meta();
    std::vector<const char*> keys(meta.kv_key, meta.kv_key + meta.n_kv);
    std::vector<const char*> vals(meta.kv_val, meta.kv_val + meta.n_kv);
    keys.insert(keys.end(), {"text_config.rope_parameters.rope_type", "text_config.rope_parameters.factor",
                            "text_config.rope_parameters.original_max_position_embeddings"});
    vals.insert(vals.end(), {"yarn", "2", "262144"});
    meta.n_kv = (int)keys.size(); meta.kv_key = keys.data(); meta.kv_val = vals.data();
    RadBuildCtx c = build_ctx(0, 1);
    c.max_tok = 2048; c.max_seqs = 8; c.max_spec = 3; c.max_ctx = 524288;
    RadBuilder b;
    REQUIRE_EQ(qwen4exp_fp8::declare(&b, &meta, &c), RAD_OK);
    int direct = 0, table = 0, compressed = 0;
    for (const auto& op : b.ops) {
        if (op.op == "rope") ++direct;
        else if (op.op == "rope_table") ++table;
        else if (op.op == "qsa_block_key") ++compressed;
        else continue;
        int found = 0;
        for (const auto& p : op.p) {
            if (p.key == "yarn_factor") { CHECK_EQ(p.dval, 2.0); ++found; }
            if (p.key == "yarn_magnitude") { CHECK_NEAR(p.dval, 1.069314718, 1e-7); ++found; }
            if (p.key == "scale") CHECK_EQ(p.dval, 1.0);
        }
        CHECK_EQ(found, 2);
    }
    CHECK(direct > 0); CHECK(table > 0); CHECK(compressed > 0);
}

/* A streamed attention group's selection must be made resident and rewritten between
 * `qsa_select` and the sparse attention, and the layer's KV store must come first: a block this
 * step writes may not be in the ring, and the resolve copies such a block whole out of the host
 * mirror, so the mirror write precedes the resolve. The order per layer is therefore
 * store -> resolve -> attention, with the same `sel` buffer in the resolve and the attention, and
 * exactly one resolve per attention launch -- a second one for one launch would read slots as block
 * ids, and one for an earlier launch would let a later launch's evictions move the blocks it names.
 *
 * The indexer issues none: it produces `sel`, and a resolve between `qsa_select` and the store
 * would copy the mirror before this step's tokens reached it. */
TEST(a_streamed_qwen4exp_group_stores_then_resolves_then_attends) {
    RadModelMeta meta = qwen4exp_meta();
    RadBuildCtx c = build_ctx(0, 1);
    c.max_tok = 64; c.max_seqs = 4; c.max_spec = 3; c.max_ctx = 200000;
    RadBuilder b;
    REQUIRE_EQ(qwen4exp_fp8::declare(&b, &meta, &c), RAD_OK);

    /* The parity configuration's declaration: blocks == slots and the block's own byte pitch. */
    const RecOp* rop = nullptr;
    for (const RecOp& o : b.ops) if (o.op == "kv_resolve") { rop = &o; break; }
    REQUIRE(rop != nullptr);
    int64_t blocks = 0, bbytes = 0, pitch = 0;
    for (const RecParam& p : rop->p) {
        if (p.key == "blocks")      blocks = p.ival;
        if (p.key == "block_bytes") bbytes = p.ival;
        if (p.key == "sel_pitch")   pitch  = p.ival;
    }
    REQUIRE(blocks > 0);
    REQUIRE(bbytes > 0);
    REQUIRE(pitch > 0);

    std::unique_ptr<Kit> k = kit(b, { 1 }, {});
    std::vector<int32_t> res((size_t)blocks, -1), sblk((size_t)blocks, -1),
                         sst((size_t)blocks * 2, 0), ctl(16, 0);
    RadKVStream st{};
    st.host              = (uint8_t*)res.data();
    st.res               = res.data();
    st.slot_block        = sblk.data();
    st.slot_state        = sst.data();
    st.ctl               = ctl.data();
    st.block_bytes       = bbytes;
    st.host_layer_stride = blocks * bbytes;
    st.slots             = blocks;
    st.host_bytes        = blocks * bbytes * (int64_t)b.kv_groups.size();
    int streamed = 0;
    for (size_t gi = 0; gi < b.kv_groups.size(); ++gi)
        if (b.kv_groups[gi].name.find("kv_attn") != std::string::npos) {
            k->kv[gi].stream = &st;
            ++streamed;
        }
    CHECK_EQ(streamed, 1);

    RadCtx ctx;
    ctx.b = &b;
    ctx.batch = &k->b;
    qwen4exp_fp8::step(&ctx, &k->b);

    int selects = 0, stores = 0, resolves = 0, attn = 0;
    size_t last_select = 0, last_store = 0;
    for (size_t i = 0; i < ctx.issues.size(); ++i) {
        const RecOp* o = b.op_of(ctx.issues[i].op);
        if (!o) continue;
        if (o->op == "qsa_select") { ++selects; last_select = i; }
        else if (o->op == "kv_store_streamed" ||
                 o->op == "qk_norm_rope_gate_kv_store_streamed") {
            ++stores;
            last_store = i;
            /* The mirror and the residency map are the stream's raw planes, and they are the
             * operands the layer's KV reaches storage through. A streamed group's store is folded
             * into the prologue whenever the fused pair resolves and the step fits its rows, so
             * both forms are accepted and each is checked at its own operand positions. */
            const bool folded = o->op == "qk_norm_rope_gate_kv_store_streamed";
            const int ro = folded ? 12 : 4, ho = folded ? 13 : 5;
            CHECK_EQ(ctx.issues[i].opd[ro].kind, (int)RAD_OPK_RAW);   /* res */
            CHECK_EQ(ctx.issues[i].opd[ro].dtype, (uint32_t)RAD_I32);
            CHECK_EQ(ctx.issues[i].opd[ro].rows, blocks);
            CHECK_EQ(ctx.issues[i].opd[ho].kind, (int)RAD_OPK_RAW);   /* host, this layer's row */
            CHECK_EQ(ctx.issues[i].opd[ho].dtype, (uint32_t)RAD_U8);
            CHECK_EQ(ctx.issues[i].opd[ho].rows, blocks);
            CHECK_EQ(ctx.issues[i].opd[ho].cols, bbytes);
        } else if (o->op == "kv_resolve") {
            ++resolves;
            CHECK(i > last_store);                  /* the mirror write precedes the copy */
            CHECK(i > last_select);                 /* and the selection precedes the rewrite */
            CHECK_EQ(ctx.issues[i].opd[0].handle, ctx.issues[last_select].opd[5].handle);
            CHECK_EQ(ctx.issues[i].opd[0].offset, ctx.issues[last_select].opd[5].offset);
            CHECK_EQ(ctx.issues[i].opd[1].kind, (int)RAD_OPK_BUF);   /* nsel, its row count */
            /* One resolve per attention launch: the launch that follows reads exactly its rows. */
            size_t j = i + 1;
            for (; j < ctx.issues.size(); ++j) {
                const RecOp* n = b.op_of(ctx.issues[j].op);
                if (!n) continue;
                if (n->op == "attn_paged" || n->op == "attn_paged_gate_quant") break;
            }
            REQUIRE(j < ctx.issues.size());
            CHECK_EQ(ctx.issues[j].opd[2].handle, ctx.issues[i].opd[0].handle);
            CHECK_EQ(ctx.issues[j].opd[2].offset, ctx.issues[i].opd[0].offset);
            CHECK_EQ(ctx.issues[j].opd[2].rows,   ctx.issues[i].opd[0].rows);
        } else if (o->op == "attn_paged" || o->op == "attn_paged_gate_quant") {
            ++attn;
            CHECK(ctx.issues[i].opd[2].handle == ctx.issues[last_select].opd[5].handle);
            CHECK_EQ(ctx.issues[i].opd[2].offset, ctx.issues[last_select].opd[5].offset);
        }
    }
    CHECK(selects > 0);
    CHECK_EQ(stores, 2);           /* one store a full-attention layer, before its attention */
    CHECK_EQ(attn, stores);
    CHECK_EQ(resolves, attn);      /* exactly one resolve per attention launch, never two */
}

/* The parity configuration's stream: a ring as wide as the group's context and an identity map, so
 * a resolve may rewrite a selection but can never copy. Only the rewrite is under test here, so
 * the maps alias one allocation and no kernel runs. */
struct StreamRig {
    std::vector<int32_t> res, slot_block, slot_state, ctl;
    RadKVStream st{};
};

/* `blocks` and `block_bytes` come from the declaration's own `kv_resolve`, so the rig is exactly
 * what the plugin planned for. The group is reached by name because `kv_attn` is the only full
 * group a stream flows through (the indexer's own block keys stay resident). */
void attach_stream(const RadBuilder& b, Kit& k, StreamRig& r, int64_t blocks, int64_t bbytes) {
    r.res.assign((size_t)blocks, -1);
    r.slot_block.assign((size_t)blocks, -1);
    r.slot_state.assign((size_t)blocks * 2, 0);
    r.ctl.assign(16, 0);
    r.st.host              = (uint8_t*)r.res.data();
    r.st.res               = r.res.data();
    r.st.slot_block        = r.slot_block.data();
    r.st.slot_state        = r.slot_state.data();
    r.st.ctl               = r.ctl.data();
    r.st.block_bytes       = bbytes;
    r.st.host_layer_stride = blocks * bbytes;
    r.st.slots             = blocks;
    r.st.host_bytes        = blocks * bbytes * (int64_t)b.kv_groups.size();
    int streamed = 0;
    for (size_t gi = 0; gi < b.kv_groups.size(); ++gi)
        if (b.kv_groups[gi].name.find("kv_attn") != std::string::npos) {
            k.kv[gi].stream = &r.st;
            ++streamed;
        }
    CHECK_EQ(streamed, 1);
}

/* The `blocks`, `block_bytes` and `sel_pitch` the plugin declared for `kv_resolve`. */
void resolve_geom(const RadBuilder& b, int64_t* blocks, int64_t* bbytes, int64_t* pitch) {
    for (const RecOp& o : b.ops)
        if (o.op == "kv_resolve")
            for (const RecParam& p : o.p) {
                if (p.key == "blocks")      *blocks = p.ival;
                if (p.key == "block_bytes") *bbytes = p.ival;
                if (p.key == "sel_pitch")   *pitch  = p.ival;
            }
}

/* The `slots` the plugin declared for `kv_resolve`: the ceiling a ring may not pass. */
int64_t resolve_slots(const RadBuilder& b) {
    int64_t slots = 0;
    for (const RecOp& o : b.ops)
        if (o.op == "kv_resolve")
            for (const RecParam& p : o.p)
                if (p.key == "slots") slots = p.ival;
    return slots;
}

/* The declared slot domain covers a ring the engine raised, not just the flag's own number. The
 * engine raises --kv-resident to the smallest ring one decode step can name when the operator asks
 * for less (kvstream_ring, kvstream/plan.h), and the resolve refuses a pool deeper than its declared
 * `slots` (libref/ref_kvstream.cpp: the parameter is the ceiling the operand may not pass). So the
 * declaration states that step bound: max_seqs x (1 + n_spec) x sel_pitch, the same product
 * kvstream_ceiling_blocks states on the engine's side. With nothing streaming it stays the context,
 * which is what an undeclared ring has always meant. */
TEST(the_declared_slot_ceiling_covers_a_ring_raised_to_one_decode_step) {
    RadModelMeta meta = qwen4exp_meta();
    RadBuildCtx c = build_ctx(0, 1);
    c.max_tok = 64; c.max_seqs = 4; c.max_spec = 3; c.max_ctx = 200000;
    c.kv_resident_blocks = 8192;              /* 2048 blocks of 4: under one step's selection */
    RadBuilder b;
    REQUIRE_EQ(qwen4exp_fp8::declare(&b, &meta, &c), RAD_OK);
    int64_t blocks = 0, bbytes = 0, pitch = 0;
    resolve_geom(b, &blocks, &bbytes, &pitch);
    REQUIRE(blocks > 0);
    REQUIRE(pitch > 0);
    const int64_t slots = resolve_slots(b);
    CHECK_EQ(slots, c.max_seqs * (1 + c.max_spec) * pitch);
    CHECK(slots > c.kv_resident_blocks / 4);  /* the raised depth, not the flag's */
    CHECK(slots < blocks);

    /* Nothing streaming: the ring covers the context, so the declaration is the context. */
    c.kv_resident_blocks = 0;
    RadBuilder b2;
    REQUIRE_EQ(qwen4exp_fp8::declare(&b2, &meta, &c), RAD_OK);
    CHECK_EQ(resolve_slots(b2), blocks);
}

/* A streamed group's prefill stage: every layer's mirror row is copied into the one-layer stage
 * view after that layer's store and before its attention, in layer order. The stage is the whole
 * context at identity addressing, so the attention reads block ids straight out of it and issues
 * no resolve. Both the sparse path (above qsa_exact_to) and the dense path (below it, which has no
 * resolve at all) must stage; a skipped stage would read the previous layer's bytes.
 *
 * A staged store is two writers: `kv_store_streamed` (the mirror, and the ring only where the
 * residency map says the block is resident) and then `kv_store` at the same slots (the identity
 * copy the stage view reads). Without the second, a prefill before the group's first decode
 * advances the mirror and not the pool, and the attention reads the previous layer's bytes. This
 * test counts both and pins their order. */
TEST(a_staged_prefill_copies_each_layer_before_its_attention) {
    for (int dense = 0; dense < 2; ++dense) {
        RadModelMeta meta = qwen4exp_meta();
        RadBuildCtx c = build_ctx(0, 1);
        c.max_tok = 64; c.max_seqs = 4; c.max_spec = 3; c.max_ctx = 200000;
        RadBuilder b;
        REQUIRE_EQ(qwen4exp_fp8::declare(&b, &meta, &c), RAD_OK);
        int64_t blocks = 0, bbytes = 0, pitch = 0;
        resolve_geom(b, &blocks, &bbytes, &pitch);
        REQUIRE(blocks > 0);
        REQUIRE(bbytes > 0);

        /* 100 tokens of history is below qsa_exact_to (dense); 5000 is above it (sparse). */
        auto k = kit(b, {}, { 32 }, dense ? 100 : 5000);
        StreamRig rig;
        attach_stream(b, *k, rig, blocks, bbytes);

        RadCtx ctx;
        ctx.b = &b;
        ctx.batch = &k->b;
        ctx.stage_on = true;
        qwen4exp_fp8::step(&ctx, &k->b);

        int stores = 0, identity = 0, attn = 0;
        size_t last_store = 0;
        int last_slot_opd = -1;
        for (size_t i = 0; i < ctx.issues.size(); ++i) {
            const RecOp* o = b.op_of(ctx.issues[i].op);
            if (!o) continue;
            if (o->op == "kv_store_streamed" ||
                o->op == "qk_norm_rope_gate_kv_store_streamed") {
                ++stores;
                last_store = i;
                /* The streamed store's slot operand: 2 for the separate store, 10 for the folded
                 * prologue (qg, k, cos/sin, pos, two norm weights, q, k, the v gap, v, slot,
                 * cache, res, host). */
                last_slot_opd = o->op == "kv_store_streamed" ? 2 : 10;
            } else if (o->op == "kv_store") {
                /* A staged pass writes the pool at block-id identity, and kv_store_streamed writes
                 * its device copy only where the residency map says the block is resident. Before
                 * a decode the map is empty, so the stage would hold the previous layer's bytes
                 * unless the identity store follows the mirror writer with the same slots. */
                ++identity;
                CHECK(last_slot_opd >= 0);                     /* a streamed store came first */
                CHECK(i > last_store);
                CHECK_EQ(ctx.issues[i].opd[2].kind,
                         ctx.issues[last_store].opd[last_slot_opd].kind);
                CHECK_EQ(ctx.issues[i].opd[2].handle,
                         ctx.issues[last_store].opd[last_slot_opd].handle);
                CHECK_EQ(ctx.issues[i].opd[2].offset,
                         ctx.issues[last_store].opd[last_slot_opd].offset);
            } else if (o->op == "attn_paged" || o->op == "attn_paged_gate_quant") {
                ++attn;
            }
        }
        CHECK(stores > 0);
        CHECK_EQ(identity, stores);                    /* one identity store a staged store */
        CHECK_EQ(attn, stores);
        CHECK_EQ(ctx.stages.size(), (size_t)stores);   /* one stage a layer, no repeats */

        /* The stage copy's wait is immediately before the layer's store, not after it: the copy
         * reads the mirror, which the store has not written yet (core/kvstream/stage.h). */
        int prev_layer = -1;
        for (size_t s = 0; s < ctx.stages.size(); ++s) {
            const StageRec& r = ctx.stages[s];
            CHECK(r.layer > prev_layer);               /* layers in order */
            prev_layer = r.layer;
            REQUIRE(r.issue < ctx.issues.size());
            const RecOp* next = b.op_of(ctx.issues[r.issue].op);
            REQUIRE(next != nullptr);
            /* The wait sits immediately before the layer's store, which is either the separate
             * streamed store or the prologue that has it folded in (a step narrow enough for the
             * fused prologue). */
            CHECK(next->op == "kv_store_streamed" ||
                  next->op == "qk_norm_rope_gate_kv_store_streamed");
            if (s + 1 < ctx.stages.size())
                CHECK(ctx.stages[s + 1].issue > r.issue);
        }
        /* And the next layer's copy is handed over after every attention launch of this one, so the
         * ride it waits on is behind all of them. */
        CHECK_EQ(ctx.stages_next.size(), (size_t)stores);
        for (size_t s = 0; s < ctx.stages_next.size(); ++s) {
            const StageRec& r = ctx.stages_next[s];
            CHECK_EQ(r.layer, ctx.stages[s].layer);
            int seen = 0;
            for (size_t i = 0; i < r.issue && i < ctx.issues.size(); ++i) {
                const RecOp* o = b.op_of(ctx.issues[i].op);
                if (o && (o->op == "attn_paged" || o->op == "attn_paged_gate_quant")) ++seen;
            }
            /* This layer's own attention (at least) is behind the hand-over; a layer wider than a
             * launch has more than one. */
            CHECK(seen >= (int)s + 1);
        }
    }
}

/* Qwen build lane, lever KVSC (core/kvstream/slotc.h): on the slot view the core hands the pass a block table of slots and
 * rad_kv_stage_slots the pass's flat slots translated the same way. The identity store (kv_store after the streamed store)
 * must take those translated slots -- it writes the pass's own tokens where its attention reads them -- while the streamed
 * store keeps the batch's real slots (it addresses the host mirror and the ring by block id). Off the slot view
 * (rad_kv_stage_slots null) both take the batch's slots: today's issue list operand for operand. Both reaches (sparse and
 * dense), and a pass with the slot view must issue exactly the ops and launch shapes of the same pass without it. */
TEST(a_slot_view_pass_stores_its_own_tokens_at_the_translated_slots_and_nothing_else_moves) {
    for (int dense = 0; dense < 2; ++dense) {
        RadModelMeta meta = qwen4exp_meta();
        RadBuildCtx c = build_ctx(0, 1);
        c.max_tok = 64; c.max_seqs = 4; c.max_spec = 3; c.max_ctx = 200000;
        RadBuilder b;
        REQUIRE_EQ(qwen4exp_fp8::declare(&b, &meta, &c), RAD_OK);
        int64_t blocks = 0, bbytes = 0, pitch = 0;
        resolve_geom(b, &blocks, &bbytes, &pitch);
        REQUIRE(blocks > 0);
        auto run = [&](const int32_t* tslots, std::vector<RecIssue>* out, const int32_t** batch_slot) {
            auto k = kit(b, {}, { 32 }, dense ? 100 : 5000);
            StreamRig rig;
            attach_stream(b, *k, rig, blocks, bbytes);
            RadCtx ctx;
            ctx.b = &b;
            ctx.batch = &k->b;
            ctx.stage_on = true;
            ctx.stage_ret = 2;          /* staged beside the ring, as the slot view answers */
            ctx.stage_slots = tslots;
            qwen4exp_fp8::step(&ctx, &k->b);
            *out = ctx.issues;
            *batch_slot = nullptr;
            for (size_t gi = 0; gi < b.kv_groups.size(); ++gi)
                if (b.kv_groups[gi].name.find("kv_attn") != std::string::npos) *batch_slot = k->kv[gi].slot_mapping;
            CHECK(ctx.step_fail.empty());
        };
        static int32_t translated[64];
        std::vector<RecIssue> on, off;
        const int32_t *bs_on = nullptr, *bs_off = nullptr;
        run(translated, &on, &bs_on);
        run(nullptr, &off, &bs_off);
        REQUIRE(bs_on != nullptr);
        REQUIRE_EQ(on.size(), off.size());
        int identity = 0, streamed = 0;
        for (size_t i = 0; i < on.size(); ++i) {
            CHECK_EQ(on[i].op, off[i].op);
            CHECK_EQ(on[i].n, off[i].n);
            REQUIRE_EQ(on[i].opd.size(), off[i].opd.size());
            const RecOp* o = b.op_of(on[i].op);
            if (!o) continue;
            if (o->op == "kv_store") {
                ++identity;
                CHECK_EQ(on[i].opd[2].kind, (int)RAD_OPK_RAW);
                CHECK(on[i].opd[2].raw == (void*)translated);     /* on the slot view: the translated slots */
                CHECK(off[i].opd[2].raw == (void*)bs_off);        /* off it: the batch's own, as today */
            } else if (o->op == "kv_store_streamed" || o->op == "qk_norm_rope_gate_kv_store_streamed") {
                ++streamed;
                const int so = o->op == "kv_store_streamed" ? 2 : 10;
                CHECK(on[i].opd[(size_t)so].raw == (void*)bs_on);  /* the mirror and the ring by block id */
            }
            /* every other operand of every op is the same (the table operand is the batch's either way: the core swaps
             * the pointer in the batch itself) */
            if (o->op != "kv_store")
                for (size_t j = 0; j < on[i].opd.size(); ++j) {
                    CHECK_EQ(on[i].opd[j].kind, off[i].opd[j].kind);
                    CHECK_EQ(on[i].opd[j].handle, off[i].opd[j].handle);
                    CHECK_EQ(on[i].opd[j].offset, off[i].opd[j].offset);
                    CHECK_EQ(on[i].opd[j].rows, off[i].opd[j].rows);
                    CHECK_EQ(on[i].opd[j].cols, off[i].opd[j].cols);
                }
        }
        CHECK(identity > 0);
        CHECK_EQ(identity, streamed);
    }
}

/* Below `qsa_exact_to` a prefill takes the dense attention, which reads the block table and never
 * `sel`. The selection is still produced, but a resolve there would be read by nothing: work on the
 * step path whose only other effect is on the residency map's epoch, in a configuration the design
 * says never sees the op. So the dense step must issue none. */
/* qfn-on-ds round 56, Form A step (1) lever RIDE (RADIANCE_FN4_KVS_RIDE; core/kvstream/stage.cpp kvstream_ride_step): a trunk
 * MIXED pass on a streamed group staged beside the ring whose stage holds only the prefill sequences' blocks
 * (rad_kv_stage_layer answers 3). Two verify-depth decode sequences + one 24-row prefill chunk over 5,000 tokens: every
 * attention launch over the decode rows takes the RING operand (cols -1) behind a kv_resolve of its rows, every launch over
 * the prefill rows the stage (no resolve); the control (answer 2 = today's staged MIXED pass beside the ring) reads every row
 * on the stage and resolves nothing; a riding pass that cannot take the per-sequence launches (att_bi 0) fails the step
 * (fail closed: its decode rows have no staged blocks).
 * Round 61 (FINDINGS TEST note 10:58, agx38bt's BITRACE): every riding kv_resolve copies a missed block INTO THE RING (its
 * cache operand cols -1): the pass is staged, so kv_cache() is the stage, and a copy there left the ring slot the maps name
 * holding its previous block's bytes. Arm 4 = fn4_ride_stagedst_flag 1 (the form before, the negative control): every
 * riding resolve names the stage. */
TEST(ride_a_mixed_pass_attends_its_decode_rows_on_the_ring_and_its_prefill_rows_on_the_stage) {
    auto& abf = rad::arch::fn4_attbi_flag();
    auto& kbf = rad::arch::fn4_kvsbi_flag();
    auto& rsd = rad::arch::fn4_ride_stagedst_flag();
    const int ab0 = abf.load(), kb0 = kbf.load(), rs0 = rsd.load();
    for (int arm : { 2, 3, 4, 0 }) {
        abf.store(arm == 0 ? 0 : 6);
        kbf.store(3);
        rsd.store(arm == 4 ? 1 : 0);
        RadModelMeta meta = qwen4exp_meta();
        RadBuildCtx c = build_ctx(0, 1);
        c.max_tok = 64; c.max_seqs = 4; c.max_spec = 3; c.max_ctx = 200000;
        RadBuilder b;
        REQUIRE_EQ(qwen4exp_fp8::declare(&b, &meta, &c), RAD_OK);
        int64_t blocks = 0, bbytes = 0, pitch = 0;
        resolve_geom(b, &blocks, &bbytes, &pitch);
        REQUIRE(blocks > 8);
        auto k = kit(b, { 4, 4 }, { 24 }, 5000);
        StreamRig rig;
        attach_stream(b, *k, rig, blocks, bbytes);
        rig.st.slots = blocks / 4;                                   /* a ring smaller than the id space */
        int attn_gi = -1;
        for (size_t gi = 0; gi < b.kv_groups.size(); ++gi) {
            k->kv[gi].seqused_h = k->used.data();
            if (b.kv_groups[gi].name.find("kv_attn") != std::string::npos) attn_gi = (int)gi;
        }
        REQUIRE(attn_gi >= 0);
        k->b.positions_h = k->pos.data();
        RadCtx ctx;
        ctx.b = &b;
        ctx.batch = &k->b;
        ctx.stage_on = true;
        ctx.stage_ret = arm == 2 ? 2 : 3;
        qwen4exp_fp8::step(&ctx, &k->b);
        if (arm == 0) {
            CHECK(ctx.step_fail.find("lever RIDE") != std::string::npos);
            continue;
        }
        CHECK(ctx.step_fail.empty());
        int ring = 0, stage = 0, resolves = 0, unresolved_ring = 0, order_bad = 0, res_ring = 0, res_stage = 0;
        bool resolved_since = false;
        int64_t max_ring_q = -1;
        for (size_t i = 0; i < ctx.issues.size(); ++i) {
            const RecOp* o = b.op_of(ctx.issues[i].op);
            if (!o) continue;
            if (o->op == "kv_resolve") {
                ++resolves;
                resolved_since = true;
                /* its copy destination: the group's KV operand (the last), ring view (cols -1) or the active view */
                for (const RadOperand& d : ctx.issues[i].opd)
                    if (d.kind == RAD_OPK_KV && (int)d.handle == attn_gi + 1) { if (d.cols == -1) ++res_ring; else ++res_stage; }
                continue;
            }
            if (o->op == "kv_store" || o->op == "kv_store_streamed" || o->op == "qk_norm_rope_gate_kv_store_streamed")
                continue;
            for (const RadOperand& d : ctx.issues[i].opd) {
                if (d.kind != RAD_OPK_KV || (int)d.handle != attn_gi + 1) continue;
                if (d.cols == -1) {
                    ++ring;
                    if (!resolved_since) ++unresolved_ring;
                    resolved_since = false;
                    max_ring_q = std::max(max_ring_q, ctx.issues[i].opd[0].offset);
                } else {
                    ++stage;
                    /* a prefill row's launch starts past every decode row */
                    if (ctx.issues[i].opd[0].offset <= max_ring_q) ++order_bad;
                }
                break;
            }
        }
        fprintf(stderr, "    stage answer %d%s: attention launches on the ring %d, on the stage %d, kv_resolve %d "
                        "(copies into the ring %d, into the stage %d)\n",
                ctx.stage_ret, arm == 4 ? " (stagedst 1)" : "", ring, stage, resolves, res_ring, res_stage);
        CHECK(stage > 0);
        if (arm == 2) {
            CHECK_EQ(ring, 0);                                       /* today: every row on the stage */
            CHECK_EQ(resolves, 0);
        } else {
            CHECK(ring > 0);
            CHECK_EQ(unresolved_ring, 0);                            /* each ring launch behind its rows' resolve */
            CHECK_EQ(resolves, ring);
            CHECK_EQ(order_bad, 0);
            if (arm == 3) {
                CHECK_EQ(res_ring, resolves);                        /* a missed block lands in the ring slot the maps name */
                CHECK_EQ(res_stage, 0);
            } else {
                CHECK_EQ(res_stage, resolves);                       /* the defect: the copy lands in the stage */
                CHECK_EQ(res_ring, 0);
            }
        }
    }
    abf.store(ab0);
    kbf.store(kb0);
    rsd.store(rs0);
}

/* qfn-on-ds round 63, lever DSP (att_bi 7; Qwen loop FINDINGS TEST note 13:27 / DEV answer 13:52): a decode sequence's attention
 * path is its rows' own, not its verify block's. Up to att_bi 6 a q-row block from ctx_len c takes the dense path while
 * bound(c) + q <= qsa_exact_to (2,051 here as in the model: a q = 5 block from c <= 1,024) and the sparse one from c = 1,025, so
 * position 1,025 is computed dense in a block from 1,023 and sparse in a block from 1,025 -- the KOW cell's A (blocks ... 1,020,
 * 1,023) vs R (... 1,024, 1,025), token 105 apart. The probe = one decode sequence (rows [0, q), sequence 0) at c in {40, 1,000,
 * 1,020, 1,023, 1,024, 1,025, 1,500, 3,000} with q in {5, 4, 3, 2}, alone, beside a 172,924-token decode sequence and beside a
 * 300-token one (both at the probe's q); the path read = the op over the probe's rows in the first full-attention layer. att_bi 7:
 * one op in every cell (the pinned sparse launch, = the 3,000-token alone cell's under 6 too); att_bi 6 = the negative control:
 * the blocks from 1,023 and 1,025 (q = 5) take different ops alone and beside the long sequence (the defect). A streamed group
 * (kvs_bi 3): a STAGED MIXED pass whose reach is dense (the probe at 1,000 + a 24-row prompt) reads the probe's rows on the
 * pinned op under 7 (= its ring-bound alone step's) and on the dense path under 6. */
TEST(dsp_a_decode_rows_attention_path_does_not_follow_its_verify_blocks_start) {
    auto& abf = rad::arch::fn4_attbi_flag();
    auto& kbf = rad::arch::fn4_kvsbi_flag();
    const int ab0 = abf.load(), kb0 = kbf.load();
    setenv("RADIANCE_FN4_BIDEC", "1", 1);   /* declares op_attn_bi / op_attn_gq_bi / op_attn_gq_pin, as the hero's X3DUAL */
    RadModelMeta meta = qwen4exp_meta();
    RadBuildCtx c = build_ctx(0, 1);
    c.max_tok = 64; c.max_seqs = 4; c.max_spec = 4; c.max_ctx = 200000;
    RadBuilder b;
    REQUIRE_EQ(qwen4exp_fp8::declare(&b, &meta, &c), RAD_OK);
    unsetenv("RADIANCE_FN4_BIDEC");
    int64_t blocks = 0, bbytes = 0, pitch = 0;
    resolve_geom(b, &blocks, &bbytes, &pitch);
    REQUIRE(blocks > 8);
    /* the core's batch: ctx_lens / positions / seqused as built, max_ctx_len = bound_bucket(the longest ctx_len, 1024) */
    auto set_ctx = [&](Kit& k, const std::vector<int32_t>& cx) {
        int64_t r = 0;
        int32_t mx = 0;
        for (size_t s = 0; s < cx.size(); ++s) {
            const int32_t q = k.qlen[s];
            k.ctxl[s] = cx[s];
            for (int i = 0; i < q; ++i) k.pos[(size_t)(r + i)] = cx[s] + i;
            k.used[s] = cx[s] + q;
            r += q;
            mx = std::max(mx, cx[s]);
        }
        k.b.max_ctx_len = (int32_t)rad::arch::fn4_alone_ctx_bound(mx, c.max_ctx);
        for (RadKVGroupBatch& g : k.kv) g.seqused_h = k.used.data();
        k.b.positions_h = k.pos.data();
    };
    /* the op over rows [0, ..) in the first full-attention layer: name, the block table or the selection, the op */
    auto path_of = [&](const RadCtx& ctx) -> std::string {
        int64_t best = INT64_MAX;
        std::string p;
        for (const RecIssue& is : ctx.issues) {
            const RecOp* o = b.op_of(is.op);
            if (!o || (o->op != "attn_paged" && o->op != "attn_paged_pin" && o->op != "attn_paged_gate_quant")) continue;
            if (is.opd.size() < 3 || is.opd[0].offset != 0 || is.opd[1].kind != RAD_OPK_KV) continue;
            const int64_t layer = is.opd[1].offset;
            if (layer >= best) continue;
            best = layer;
            p = o->op + (is.opd[2].kind == RAD_OPK_RAW ? "/table#" : "/sel#") + std::to_string((long long)is.op);
        }
        return p;
    };
    auto probe = [&](int ab, int32_t pc, int q, int32_t other) -> std::string {
        abf.store(ab);
        kbf.store(0);
        auto k = kit(b, other >= 0 ? std::vector<int>{ q, q } : std::vector<int>{ q }, {});
        set_ctx(*k, other >= 0 ? std::vector<int32_t>{ pc, other } : std::vector<int32_t>{ pc });
        RadCtx ctx;
        ctx.b = &b;
        ctx.batch = &k->b;
        qwen4exp_fp8::step(&ctx, &k->b);
        CHECK(ctx.step_fail.empty());
        return path_of(ctx);
    };
    const std::string pin = probe(6, 3000, 5, -1);   /* today's sparse alone step: the pinned launch (lone6) */
    CHECK(pin.find("attn_paged_gate_quant/sel#") == 0);
    int cells = 0, same = 0;
    for (int32_t pc : { 40, 1000, 1020, 1023, 1024, 1025, 1500, 3000 })
        for (int q : { 5, 4, 3, 2 })
            for (int32_t other : { -1, 172924, 300 }) {
                const std::string p7 = probe(7, pc, q, other);
                ++cells;
                if (p7 == pin) ++same;
                else fprintf(stderr, "    att_bi 7: probe at %d, %d rows, beside %d: %s (pinned %s)\n", pc, q, other, p7.c_str(),
                             pin.c_str());
            }
    fprintf(stderr, "    att_bi 7: %d / %d cells on the pinned sparse launch\n", same, cells);
    CHECK_EQ(same, cells);
    /* the negative control (att_bi 6 = the defect): position 1,025's path follows its block's start */
    const std::string a1023 = probe(6, 1023, 5, -1), a1025 = probe(6, 1025, 5, -1);
    const std::string l1023 = probe(6, 1023, 5, 172924), l1025 = probe(6, 1025, 5, 172924);
    fprintf(stderr, "    att_bi 6: alone 1,023 %s / 1,025 %s; beside 172,924: 1,023 %s / 1,025 %s\n", a1023.c_str(), a1025.c_str(),
            l1023.c_str(), l1025.c_str());
    CHECK(a1023 != a1025);
    CHECK(l1023 != l1025);
    CHECK(a1025 == pin);

    /* a streamed group (kvs_bi 3): the staged MIXED pass with a dense reach vs the probe's ring-bound alone step */
    auto streamed = [&](int ab, bool mixed) -> std::string {
        abf.store(ab);
        kbf.store(3);
        auto k = mixed ? kit(b, { 5 }, { 24 }, 0) : kit(b, { 5 }, {});
        set_ctx(*k, mixed ? std::vector<int32_t>{ 1000, 0 } : std::vector<int32_t>{ 1000 });
        StreamRig rig;
        attach_stream(b, *k, rig, blocks, bbytes);
        rig.st.slots = blocks / 4;                                   /* a ring smaller than the id space */
        RadCtx ctx;
        ctx.b = &b;
        ctx.batch = &k->b;
        ctx.stage_on = mixed;                                        /* the MIXED pass staged, the alone step ring-bound */
        ctx.stage_ret = 2;
        qwen4exp_fp8::step(&ctx, &k->b);
        CHECK(ctx.step_fail.empty());
        return path_of(ctx);
    };
    const std::string r6 = streamed(6, false), r7 = streamed(7, false), m6 = streamed(6, true), m7 = streamed(7, true);
    fprintf(stderr, "    kvs_bi 3: ring-bound alone %s (6) / %s (7); staged dense MIXED %s (6) / %s (7)\n", r6.c_str(),
            r7.c_str(), m6.c_str(), m7.c_str());
    CHECK(r6 == r7);
    CHECK(m7 == r7);                                                 /* 7: the staged pass reads the probe as alone */
    CHECK(m6 != r6);                                                 /* 6: the corner (dense on the stage) */
    CHECK(m6.find("/table#") != std::string::npos);
    abf.store(ab0);
    kbf.store(kb0);
}

TEST(qsa_below_the_exact_bound_takes_the_dense_path_without_a_resolve) {
    RadModelMeta meta = qwen4exp_meta();
    RadBuildCtx c = build_ctx(0, 1);
    c.max_tok = 64; c.max_seqs = 4; c.max_spec = 3; c.max_ctx = 200000;
    RadBuilder b;
    REQUIRE_EQ(qwen4exp_fp8::declare(&b, &meta, &c), RAD_OK);
    int64_t blocks = 0, bbytes = 0, pitch = 0;
    resolve_geom(b, &blocks, &bbytes, &pitch);
    REQUIRE(blocks > 0);
    REQUIRE(bbytes > 0);
    REQUIRE(pitch > 0);

    /* reach = max_ctx_len + max_q_len = (100 + 32) + 32: far below the 2051 bound, so dense. */
    auto k = kit(b, {}, { 32 }, 100);
    StreamRig rig;
    attach_stream(b, *k, rig, blocks, bbytes);

    RadCtx ctx;
    ctx.b = &b;
    ctx.batch = &k->b;
    qwen4exp_fp8::step(&ctx, &k->b);

    int selects = 0, resolves = 0, dense = 0;
    rad_buf sel = 0;
    for (const RecIssue& i : ctx.issues) {
        const RecOp* o = b.op_of(i.op);
        if (!o) continue;
        if (o->op == "qsa_select") { ++selects; sel = i.opd[5].handle; }
        else if (o->op == "kv_resolve") ++resolves;
        else if (o->op == "attn_paged" || o->op == "attn_paged_gate_quant") {
            if (i.opd[2].handle != sel) ++dense;   /* the block table, not the selection */
        }
    }
    CHECK(selects > 0);   /* the score/select half still runs */
    CHECK_EQ(resolves, 0);
    CHECK(dense > 0);     /* and the launch that ran is the dense one, not a sparse one */
}

/* Above `qsa_exact_to` the prefill is sparse: the attention takes the step in one launch, and the
 * resolve right before it rewrites exactly its rows, in the same `sel` buffer the selection
 * produced. */
TEST(qsa_above_the_exact_bound_resolves_once_per_sparse_launch) {
    RadModelMeta meta = qwen4exp_meta();
    RadBuildCtx c = build_ctx(0, 1);
    c.max_tok = 64; c.max_seqs = 4; c.max_spec = 3; c.max_ctx = 200000;
    RadBuilder b;
    REQUIRE_EQ(qwen4exp_fp8::declare(&b, &meta, &c), RAD_OK);
    int64_t blocks = 0, bbytes = 0, pitch = 0;
    resolve_geom(b, &blocks, &bbytes, &pitch);
    REQUIRE(blocks > 0);
    REQUIRE(bbytes > 0);
    REQUIRE(pitch > 0);

    /* reach = (3000 + 32) + 32: above the bound, so every layer's launch is sparse. */
    auto k = kit(b, {}, { 32 }, 3000);
    StreamRig rig;
    attach_stream(b, *k, rig, blocks, bbytes);

    RadCtx ctx;
    ctx.b = &b;
    ctx.batch = &k->b;
    qwen4exp_fp8::step(&ctx, &k->b);

    int selects = 0, resolves = 0, attn = 0;
    size_t last_select = 0;
    for (size_t i = 0; i < ctx.issues.size(); ++i) {
        const RecOp* o = b.op_of(ctx.issues[i].op);
        if (!o) continue;
        if (o->op == "qsa_select") { ++selects; last_select = i; }
        else if (o->op == "kv_resolve") {
            ++resolves;
            const RadOperand& rsel  = ctx.issues[i].opd[0];
            const RadOperand& rnsel = ctx.issues[i].opd[1];
            const RadOperand& ssel  = ctx.issues[last_select].opd[5];
            const RadOperand& snsel = ctx.issues[last_select].opd[6];
            CHECK(i > last_select);              /* after the selection it rewrites */
            CHECK_EQ(rsel.handle, ssel.handle);
            CHECK_EQ(rsel.offset, ssel.offset);
            CHECK_EQ(rsel.rows,   ssel.rows);    /* the launch's rows, not the step's */
            CHECK_EQ(rnsel.offset, snsel.offset);
            CHECK_EQ(rnsel.rows,   snsel.rows);
            CHECK_EQ(rsel.rows, (int64_t)32);    /* one select launch of the whole step */
        } else if (o->op == "attn_paged" || o->op == "attn_paged_gate_quant") {
            ++attn;
            CHECK_EQ(ctx.issues[i].opd[2].handle,
                     ctx.issues[last_select].opd[5].handle);
            CHECK_EQ(ctx.issues[i].opd[2].offset,
                     ctx.issues[last_select].opd[5].offset);
            CHECK_EQ(ctx.issues[i].opd[2].rows, ctx.issues[last_select].opd[5].rows);
        }
    }
    CHECK_EQ(selects, 2);      /* one indexer per full-attention layer of the eight */
    CHECK_EQ(resolves, selects);
    CHECK_EQ(attn, selects);
}

/* Qwen loop round 64 (lever SDF on the Qwen line, switch "moe_sdf"; rad_block_moe_fp8.h kMoeSdfBit + MoeFP8::sdf_rows): the
 * plugin wires every trunk layer with a shared arm to its SDF word with a 256-row band; word 4 moves each layer's shared down
 * issue in front of its routed down (and the protected experts behind it) and changes nothing else -- the same issues (op,
 * n, lane, every operand), one issue moved a layer -- at a 4 x 5-row verify pass (20 rows) and a 32 x 4 pass (128 rows: the
 * DS band's 64 would not take it); a 300-row prefill pass keeps today's list. Controls: word 0 = today's list; the decode
 * lists really differ (the moved issue). */
TEST(qwen4exp_sdf_moves_only_each_layers_shared_down_ahead_of_its_routed_down) {
    RadModelMeta meta = qwen4exp_meta();
    RadBuildCtx c = build_ctx(0, 1);
    c.max_tok = 512; c.max_seqs = 32; c.max_spec = 4; c.max_ctx = 65536;
    RadBuilder b;
    REQUIRE_EQ(qwen4exp_fp8::declare(&b, &meta, &c), RAD_OK);
    qwen4exp_fp8::Model& m = qwen4exp_fp8::g_model[0];
    std::set<rad_op> dn_ops, sd_ops;
    int wired = 0;
    for (auto& lay : m.layers) {
        if (!lay.mlp.sh_down.op) continue;
        CHECK(lay.mlp.shexp_lane == &qwen4exp_fp8::fn4_sdf_word());
        CHECK_EQ(lay.mlp.sdf_rows, (int64_t)256);
        CHECK(!lay.mlp.shexp_lane_ok);   /* no lane form without lever SXL's declare (RADIANCE_FN4_SXL=1, round 101) */
        CHECK_EQ(lay.mlp.shexp_lane_rows, (int64_t)256);
        if (lay.mlp.op_dn) dn_ops.insert(lay.mlp.op_dn);
        sd_ops.insert(lay.mlp.sh_down.op);
        ++wired;
    }
    REQUIRE(wired > 0);
    REQUIRE(!dn_ops.empty());
    auto same = [](const RecIssue& x, const RecIssue& y) {
        if (x.op != y.op || x.n != y.n || x.lane != y.lane || x.opd.size() != y.opd.size()) return false;
        for (size_t i = 0; i < x.opd.size(); ++i) {
            const RadOperand &p = x.opd[i], &q = y.opd[i];
            if (p.kind != q.kind || p.dtype != q.dtype || p.handle != q.handle || p.raw != q.raw || p.offset != q.offset ||
                p.rows != q.rows || p.cols != q.cols)
                return false;
        }
        return true;
    };
    auto same_list = [&](const std::vector<RecIssue>& x, const std::vector<RecIssue>& y) {
        if (x.size() != y.size()) return false;
        for (size_t i = 0; i < x.size(); ++i)
            if (!same(x[i], y[i])) return false;
        return true;
    };
    /* one kit a shape, reused by every run: a run's operands name its kit's arrays, so two kits never compare equal */
    std::unique_ptr<Kit> k20 = kit(b, std::vector<int>(4, 5), {}), k128 = kit(b, std::vector<int>(32, 4), {}),
                         k300 = kit(b, {}, { 300 });
    auto run = [&](int word, std::unique_ptr<Kit>& k) {
        qwen4exp_fp8::fn4_sdf_word().store(word);
        RadCtx ctx;
        ctx.b = &b;
        ctx.batch = &k->b;
        qwen4exp_fp8::step(&ctx, &k->b);
        return ctx.issues;
    };
    /* today's list with each routed down (+ whatever follows it up to the layer's shared down) held back behind that shared down */
    auto moved = [&](const std::vector<RecIssue>& a, int* n_moved) {
        std::vector<RecIssue> out, held;
        bool hold = false;
        *n_moved = 0;
        for (const RecIssue& x : a) {
            if (!hold && dn_ops.count(x.op)) { hold = true; held.push_back(x); continue; }
            if (hold && sd_ops.count(x.op)) {
                out.push_back(x);
                out.insert(out.end(), held.begin(), held.end());
                held.clear();
                hold = false;
                ++*n_moved;
                continue;
            }
            if (hold) held.push_back(x); else out.push_back(x);
        }
        out.insert(out.end(), held.begin(), held.end());
        return out;
    };
    for (std::unique_ptr<Kit>* kp : { &k20, &k128 }) {
        const std::vector<RecIssue> a = run(0, *kp), b4 = run(4, *kp), a0 = run(0, *kp);
        CHECK(!a.empty());
        CHECK(same_list(a0, a));
        int n_moved = 0;
        const std::vector<RecIssue> want = moved(a, &n_moved);
        CHECK_EQ(n_moved, wired);
        CHECK(same_list(b4, want));
        CHECK(!same_list(b4, a));   /* control: the word did move them */
    }
    {   /* above the band: a 300-row prefill pass keeps today's list */
        const std::vector<RecIssue> a = run(0, k300), b4 = run(4, k300);
        CHECK(!a.empty());
        CHECK(same_list(b4, a));
    }
    qwen4exp_fp8::fn4_sdf_word().store(0);
}


/* A step wider than the score plane selects in windows, and the gated sparse attention takes the
 * whole step in one launch. The resolve is the attention's, not the indexer's: exactly one per
 * launch, over exactly that launch's rows, after the layer's store. So a launch may span several
 * select windows, and the resolve that precedes it rewrites all of their rows. */
TEST(qsa_a_widened_step_resolves_the_launch_that_reads_each_window) {
    RadModelMeta meta = qwen4exp_meta();
    RadBuildCtx c = build_ctx(0, 1);
    c.max_tok = 4096; c.max_mixed_tok = 2048;
    c.max_seqs = 4; c.max_spec = 3; c.max_ctx = 200000;
    RadBuilder b;
    REQUIRE_EQ(qwen4exp_fp8::declare(&b, &meta, &c), RAD_OK);
    const qwen4exp_fp8::Model& m = qwen4exp_fp8::g_model[0];
    const int64_t PR = m.qsacfg.plane_rows;
    REQUIRE(PR > 0);
    int64_t blocks = 0, bbytes = 0, pitch = 0;
    resolve_geom(b, &blocks, &bbytes, &pitch);
    REQUIRE(blocks > 0);
    REQUIRE(bbytes > 0);
    REQUIRE(pitch > 0);

    auto k = kit(b, {}, { 4096 }, 4096);   /* T = 2 windows, one sequence: reach is above */
    StreamRig rig;
    attach_stream(b, *k, rig, blocks, bbytes);

    RadCtx ctx;
    ctx.b = &b;
    ctx.batch = &k->b;
    qwen4exp_fp8::step(&ctx, &k->b);

    struct Span { int64_t off, rows; };
    std::vector<Span> resolved;
    int selects = 0, stores = 0, resolves = 0, attn = 0;
    size_t last_select = 0, last_store = 0;
    for (size_t i = 0; i < ctx.issues.size(); ++i) {
        const RecOp* o = b.op_of(ctx.issues[i].op);
        if (!o) continue;
        if (o->op == "qsa_select") {
            ++selects;
            last_select = i;
        } else if (o->op == "kv_store_streamed" ||
                   o->op == "qk_norm_rope_gate_kv_store_streamed") {
            ++stores;
            last_store = i;
        } else if (o->op == "kv_resolve") {
            ++resolves;
            const RadOperand& rsel = ctx.issues[i].opd[0];
            CHECK(i > last_store);              /* the mirror write precedes the copy */
            CHECK(i > last_select);
            CHECK_EQ(rsel.handle, ctx.issues[last_select].opd[5].handle);
            /* `sel` offsets are element offsets into a `pitch`-wide row buffer. */
            CHECK_EQ(rsel.offset % pitch, 0);
            resolved.push_back({ rsel.offset / pitch, rsel.rows });
        } else if (o->op == "attn_paged" || o->op == "attn_paged_gate_quant") {
            ++attn;
            const RadOperand& asel = ctx.issues[i].opd[2];
            /* The resolve that reads this launch's rows is the issue right before it. */
            REQUIRE(i > 0);
            const RecOp* p = b.op_of(ctx.issues[i - 1].op);
            REQUIRE(p != nullptr);
            CHECK_EQ(std::string(p->op), std::string("kv_resolve"));
            CHECK_EQ(ctx.issues[i - 1].opd[0].handle, asel.handle);
            CHECK_EQ(ctx.issues[i - 1].opd[0].offset, asel.offset);
            CHECK_EQ(ctx.issues[i - 1].opd[0].rows,   asel.rows);
            CHECK_EQ(asel.offset % pitch, 0);
        }
    }
    CHECK_EQ(selects, 4);      /* two full layers, two windows each */
    CHECK_EQ(stores, 2);
    CHECK_EQ(resolves, attn);  /* one resolve per attention launch, never two */
    CHECK(attn > 0);
    /* Every row of the step is resolved once a layer, by the one launch that reads it. */
    int64_t covered_to = 0;
    for (const Span& s : resolved) {
        CHECK_EQ(s.off, covered_to % 4096);
        covered_to += s.rows;
    }
    CHECK_EQ(covered_to, (int64_t)4096 * stores);   /* one launch, the whole step, a layer */
}

/* With no stream on the attention group's batch there is nothing to resolve: the selection is a
 * block table the pool already addresses. Issuing the op anyway would make a non-streaming
 * configuration pay for it. */
TEST(qsa_without_a_stream_the_selection_is_never_resolved) {
    RadModelMeta meta = qwen4exp_meta();
    RadBuildCtx c = build_ctx(0, 1);
    c.max_tok = 64; c.max_seqs = 4; c.max_spec = 3; c.max_ctx = 200000;
    RadBuilder b;
    REQUIRE_EQ(qwen4exp_fp8::declare(&b, &meta, &c), RAD_OK);

    auto k = kit(b, {}, { 32 }, 3000);   /* the sparse path, but no stream to make resident */
    RadCtx ctx;
    ctx.b = &b;
    ctx.batch = &k->b;
    qwen4exp_fp8::step(&ctx, &k->b);

    int selects = 0, resolves = 0, attn = 0;
    rad_buf sel = 0;
    for (const RecIssue& i : ctx.issues) {
        const RecOp* o = b.op_of(i.op);
        if (!o) continue;
        if (o->op == "qsa_select") { ++selects; sel = i.opd[5].handle; }
        else if (o->op == "kv_resolve") ++resolves;
        else if (o->op == "attn_paged" || o->op == "attn_paged_gate_quant") {
            ++attn;
            CHECK_EQ(i.opd[2].handle, sel);   /* the sparse path still read the selection */
        }
    }
    CHECK_EQ(selects, 2);   /* the two full-attention layers of the eight */
    CHECK_EQ(resolves, 0);
    CHECK_EQ(attn, selects);
}

/* The plugin declares by each weight's stored encoding. Flash-Next's experts, gated-residual
 * mixing matrices, MTP fc and 2-bit draft head each have a recipe-chosen format the plugin reads
 * from rad_weight_encoding, at convert and at load alike. With int4-rotated, E4M3-row and u2
 * encodings it declares the rotated expert kernels, the E4M3 mix and the 2-bit head; with no model
 * behind it, the fp8 experts and the bf16 mix. */
TEST(the_encodings_the_model_holds_choose_the_flash_next_kernels) {
    RadModelMeta meta = qwen4exp_meta();
    RadEncoding w4 = rad_enc_affine(RAD_I4, RAD_BF16, 1, 128);
    rad_enc_copy_str(w4.transform, "fwht128");
    const RadEncoding row8 = rad_enc_affine(RAD_F8E4M3, RAD_F32, 1, 128);
    RadEncoding u2 = rad_enc_affine(RAD_U2, RAD_F16, 1, 128);
    rad_enc_add_plane(&u2, "zero", RAD_U8, 1, 128);
    REQUIRE(rad_enc_valid(&w4) && rad_enc_valid(&row8) && rad_enc_valid(&u2));

    RadBuildCtx c = build_ctx(0, 1);
    c.max_tok = 2048; c.max_seqs = 8; c.max_spec = 3; c.max_ctx = 200000;
    RadBuilder b;
    b.encs = { { "ffn_gate_up_exps", w4 }, { "ffn_down_exps", w4 },
               { "_hc_down.weight", row8 }, { "_hc_up.weight", row8 },
               { "fc_hidden", row8 }, { "fc_embedding", row8 }, { "draft_head", u2 } };
    REQUIRE_EQ(qwen4exp_fp8::declare(&b, &meta, &c), RAD_OK);
    const qwen4exp_fp8::Model& m = qwen4exp_fp8::g_model[0];
    CHECK_EQ(m.moecfg.expert_w4, 1);
    CHECK_EQ(m.moecfg.expert_rot, 1);
    CHECK(m.layers[0].hc_mix.mix_e4m3);
    int rotated = 0, fp8_experts = 0, head_views = 0, scale_views = 0;
    for (const RecOp& o : b.ops)
        if (o.op.rfind("moe_gemm", 0) == 0)
            for (const auto& p : o.p) {
                if (p.key == "dtype" && p.sval == "w4a8h") ++rotated;
                if (p.key == "dtype" && p.sval == "fp8a8") ++fp8_experts;
            }
    for (const RecWeight& w : b.weights) {
        if (w.d.planes && std::string(w.d.planes) == "scale,zero") ++head_views;
        /* every expert's scale is a view of its logical weight, not a separate weight */
        if (w.name.find("_exps.") != std::string::npos &&
            w.name.size() > 6 && w.name.compare(w.name.size() - 6, 6, ".scale") == 0) {
            ++scale_views;
            CHECK(w.d.source != nullptr && w.d.planes && std::string(w.d.planes) == "scale");
        }
    }
    CHECK(rotated > 0);
    CHECK_EQ(fp8_experts, 0);
    CHECK_EQ(head_views, 1);
    CHECK(scale_views > 0);

    RadBuilder plain;
    REQUIRE_EQ(qwen4exp_fp8::declare(&plain, &meta, &c), RAD_OK);
    const qwen4exp_fp8::Model& p = qwen4exp_fp8::g_model[0];
    CHECK_EQ(p.moecfg.expert_w4, 0);
    CHECK(!p.layers[0].hc_mix.mix_e4m3);
}

TEST(mxfp4_expert_declarations_preserve_tp4_and_tp8_scale_geometry_and_movement_groups) {
    using namespace rad::arch;
    const RadEncoding mx = rad_enc_affine(RAD_FP4E2M1, RAD_E8M0, 1, 32);
    REQUIRE(rad_enc_valid(&mx));
    CHECK_EQ(MoeFP8::format_of(mx), 8);
    for (int world : { 4, 8 })
        for (bool glm : { false, true })
            for (int rank = 0; rank < world; ++rank) {
                const int64_t F = 2048 / world;
                RadBuilder b;
                b.encs = { { "ffn_gate_up_exps", mx },
                           { "ffn_down_exps", mx },
                           { "ffn_gate_up_shexp", mx },
                           { "ffn_down_shexp", mx } };
                Names nm("");
                Geom g{};
                g.n_embd = 4096;
                g.max_tok = 32;
                g.world = world;
                g.rank = rank;
                MoeFP8::Src src{};
                src.router = "mlp.gate.weight";
                src.experts = "mlp.experts";
                src.cfg.n_expert = src.cfg.n_expert_all = 288;
                src.cfg.top_k = 8;
                src.cfg.n_ff_exp = F;
                src.cfg.rows = 32;
                if (glm) {
                    src.router_bias = "mlp.gate.e_score_correction_bias";
                    src.shared = "mlp.shared_experts";
                    src.cfg.sigmoid_router = 1;
                    src.cfg.route_scale = 2.5;
                    src.cfg.swiglu_limit = 10;
                    src.cfg.shared_ungated = 1;
                    src.cfg.n_ff_shared = F;
                }
                for (int q = 0; q < 2; ++q) {
                    src.cfg.ff_lo[q] = rank * F;
                    src.cfg.ff_hi[q] = (rank + 1) * F;
                }
                REQUIRE_EQ(MoeFP8::probe(&b, nm, 3, src, &src.cfg), RAD_OK);
                CHECK_EQ(src.cfg.expert_mx, 1);
                CHECK_EQ(src.cfg.expert_w4, 0);
                MoeFP8::Wire w{};
                auto buf = [&](const char* name, uint32_t dt, int64_t rows, int64_t cols) {
                    return decl_b(&b, name, dt, { rows, cols });
                };
                w.h.x = buf("h", RAD_BF16, 32, 4096);
                REQUIRE_EQ(w.h.declare_qs(&b, nm, g, "h", 4096), RAD_OK);
                w.logits = buf("logits", glm ? RAD_F32 : RAD_BF16, 32, 288);
                w.ids = buf("ids", RAD_I32, 32, 8);
                w.ew = buf("ew", glm ? RAD_F32 : RAD_BF16, 32, 8);
                w.eoff = decl_b(&b, "offset", RAD_I32, { 289 });
                w.ecnt = decl_b(&b, "count", RAD_I32, { 288 });
                w.sorted = decl_b(&b, "sorted", RAD_I32, { 256 });
                w.egu = buf("gate_up", RAD_BF16, 256, 2 * F);
                w.eff.x = buf("ff", RAD_BF16, 256, F);
                REQUIRE_EQ(w.eff.declare_qs(&b, nm, g, "ff", F, 256), RAD_OK);
                w.edn = buf("down", RAD_BF16, 256, 4096);
                if (glm) {
                    w.sgu = buf("shared_gu", RAD_BF16, 32, 2 * F);
                    w.sff.x = buf("shared_ff", RAD_BF16, 32, F);
                    REQUIRE_EQ(w.sff.declare_qs(&b, nm, g, "shared_ff", F), RAD_OK);
                    w.sout = buf("shared_out", RAD_BF16, 32, 4096);
                    w.sgate = buf("shared_one", RAD_BF16, 32, 1);
                }
                MoeFP8 moe;
                REQUIRE_EQ(moe.declare(&b, nm, g, 3, w, src, false, false), RAD_OK);
                CHECK_EQ(moe.ncls, 2);
                if (glm) {
                    CHECK_EQ(b.weights[moe.w_router - 1].d.dtype, RAD_F32);
                    CHECK_EQ(b.ops[moe.op_topk - 1].op, std::string("router_sigmoid_topk"));
                    CHECK_EQ(moe.op_topk_scatter, 0u);
                    CHECK_EQ(moe.op_router_fused, 0u);
                    CHECK_EQ(b.ops[moe.gq_exp.op - 1].op, std::string("swiglu_clamped"));
                    CHECK_EQ(b.ops[moe.gq_sh.op - 1].op, std::string("swiglu_clamped"));
                    CHECK_EQ(b.ops[moe.op_sgate - 1].op, std::string("fill"));
                    CHECK_EQ(moe.w_sgate, 0u);
                    bool plain_shared = false;
                    for (const auto& p : b.ops[moe.op_gather - 1].p)
                        if (p.key == "act") plain_shared = p.sval == "none";
                    CHECK(plain_shared);
                    RadCtx ctx;
                    ctx.b = &b;
                    ctx.rank = rank;
                    ctx.world = world;
                    moe.pass(&ctx, 8, 4, 4);
                    const auto ops = issued_ops(b, ctx);
                    CHECK(std::find(ops.begin(), ops.end(), "router_sigmoid_topk") != ops.end());
                    CHECK(std::find(ops.begin(), ops.end(), "router_topk") == ops.end());
                    CHECK_EQ(std::count(ops.begin(), ops.end(), "swiglu_clamped"), 2);
                    CHECK_EQ(std::count(ops.begin(), ops.end(), "fill"), 1);
                    for (const auto& issue : ctx.issues)
                        if (issue.op == moe.op_sgate) {
                            REQUIRE_EQ(issue.opd.size(), (size_t)1);
                            CHECK_EQ(issue.opd[0].handle, w.sgate);
                            CHECK_EQ(issue.opd[0].offset, 4);
                        }
                }
                for (int e = 0; e < 288; ++e) {
                    const auto& gu = b.weights[moe.w_gu[e] - 1];
                    const auto& gs = b.weights[moe.w_gus[e] - 1];
                    const auto& dn = b.weights[moe.w_dn[e] - 1];
                    const auto& ds = b.weights[moe.w_dns[e] - 1];
                    CHECK_EQ(gu.d.dtype, RAD_FP4E2M1);
                    CHECK_EQ(dn.d.dtype, RAD_FP4E2M1);
                    CHECK_EQ(gs.d.dtype, RAD_E8M0);
                    CHECK_EQ(ds.d.dtype, RAD_E8M0);
                    CHECK_EQ(gs.d.shape[0], 2 * F);
                    CHECK_EQ(gs.d.shape[1], 128);
                    CHECK_EQ(ds.d.shape[0], 4096);
                    CHECK_EQ(ds.d.shape[1], F / 32);
                    CHECK_EQ(gu.span_lo, rank * F);
                    CHECK_EQ(gs.span_lo, rank * F);
                    CHECK_EQ(dn.span_lo, rank * F);
                    CHECK_EQ(ds.span_lo, rank * (F / 32));
                    CHECK_EQ(gu.d.access, RAD_ACCESS_CONDITIONAL);
                    CHECK_EQ(dn.d.access, RAD_ACCESS_CONDITIONAL);
                }
                for (rad_op h : { moe.op_gu, moe.op_dn }) {
                    const RecOp* op = b.op_of(h);
                    REQUIRE(op != nullptr);
                    CHECK_EQ(op->op, std::string("moe_gemm_q"));
                    bool found = false;
                    for (const auto& p : op->p)
                        if (p.key == "dtype") {
                            CHECK_EQ(p.sval, std::string("mxfp4a8"));
                            found = true;
                        }
                    CHECK(found);
                }
            }
}

/* fn4 156 (10.11.2026): with the fused decode chain (exl3_gd = 1) at an in-band height the down issue fell through to
 * the fp8 two-class branch and issued the EXL3 down handle with 9 operands (schema 11) -- the server stopped at the first
 * step. Every EXL3 op a pass issues must carry its schema's operand count (exl3_abi.h, the extension's own table), and
 * the fused op must replace exactly the split pair, at both flag values and at heights in and out of its band. */
TEST(exl3_experts_issue_each_op_at_its_schema_count_split_and_fused) {
    using namespace rad::arch;
    RadEncoding gu{}, dn{};
    REQUIRE_EQ(exl3_encoding_make(4, EXL3_CB_MUL1, 1, &gu), RAD_OK);
    REQUIRE_EQ(exl3_encoding_make(4, EXL3_CB_MUL1, 0, &dn), RAD_OK);
    const int64_t D = 256, F = 128, NE = 8, TK = 2, ROWS = 32;
    RadBuilder b;
    b.encs = { { "ffn_gate_up_exps", gu }, { "ffn_down_exps", dn } };
    Names nm("");
    Geom g{};
    g.n_embd = D;
    g.max_tok = ROWS;
    g.world = 1;
    g.rank = 0;
    MoeFP8::Src src{};
    src.router = "mlp.gate.weight";
    src.experts = "mlp.experts";
    src.cfg.n_expert = src.cfg.n_expert_all = NE;
    src.cfg.top_k = TK;
    src.cfg.n_ff_exp = F;
    src.cfg.rows = ROWS;
    REQUIRE_EQ(MoeFP8::probe(&b, nm, 3, src, &src.cfg), RAD_OK);
    REQUIRE_EQ(src.cfg.expert_exl3, 1);
    src.cfg.exl3_v12 = 1;   /* qfn-on-ds: the Qwen line's EXL3 form (qwen4exp sets it after probe) */
    MoeFP8::Wire w{};
    auto buf = [&](const char* name, uint32_t dt, int64_t rows, int64_t cols) {
        return decl_b(&b, name, dt, { rows, cols });
    };
    w.h.x = buf("h", RAD_BF16, ROWS, D);
    REQUIRE_EQ(w.h.declare_qs(&b, nm, g, "h", D), RAD_OK);
    w.logits = buf("logits", RAD_BF16, ROWS, NE);
    w.ids = buf("ids", RAD_I32, ROWS, TK);
    w.ew = buf("ew", RAD_BF16, ROWS, TK);
    w.eoff = decl_b(&b, "offset", RAD_I32, { NE + 1 });
    w.ecnt = decl_b(&b, "count", RAD_I32, { NE });
    w.sorted = decl_b(&b, "sorted", RAD_I32, { ROWS * TK });
    w.egu = buf("gate_up", RAD_BF16, ROWS * TK, 2 * F);
    w.eff.x = buf("ff", RAD_BF16, ROWS * TK, F);
    REQUIRE_EQ(w.eff.declare_qs(&b, nm, g, "ff", F, ROWS * TK), RAD_OK);
    w.edn = buf("down", RAD_BF16, ROWS * TK, D);
    MoeFP8 moe;
    REQUIRE_EQ(moe.declare(&b, nm, g, 3, w, src, false, false), RAD_OK);
    REQUIRE(moe.op_x3gd != 0u);
    REQUIRE(moe.x3gd_hi >= EXL3_GD_MIN_ROWS);
    /* the extension's schema of an EXL3 op: {operands, required (up to the last non-optional one)}, or {-1, -1} */
    auto schema_of = [](const std::string& op) {
        for (int i = 0; i < exl3_schema_count(); ++i) {
            const RadOpSchema* s = exl3_schema_at(i);
            if (op != s->op) continue;
            int req = 0;
            for (int j = 0; j < s->n_operands; ++j)
                if (!s->operands[j].optional) req = j + 1;
            return std::make_pair(s->n_operands, req);
        }
        return std::make_pair(-1, -1);
    };
    const int saved = fn4_exl3_gd_flag().load();
    for (int gd = 0; gd <= 1; ++gd)
        for (int64_t rows : { (int64_t)1, (int64_t)EXL3_GD_MIN_ROWS, (int64_t)4, moe.x3gd_hi, moe.x3gd_hi + 1 }) {
            fn4_exl3_gd_flag().store(gd);
            RadCtx ctx;
            ctx.b = &b;
            ctx.rank = 0;
            ctx.world = 1;
            moe.pass(&ctx, rows, 0, rows);
            int n_gu = 0, n_dn = 0, n_gd = 0;
            for (const auto& issue : ctx.issues) {
                const std::string op = b.ops[issue.op - 1].op;
                if (op.rfind("moe_exl3_", 0) != 0) continue;
                const auto [n_schema, n_req] = schema_of(op);
                REQUIRE(n_schema > 0);
                const int n = (int)issue.opd.size();
                if (n < n_req || n > n_schema)
                    std::fprintf(stderr, "  %s at %lld rows (exl3_gd %d): %d operands, schema %d (%d required)\n",
                                 op.c_str(), (long long)rows, gd, n, n_schema, n_req);
                CHECK(n >= n_req && n <= n_schema);
                n_gu += op == EXL3_OP_GATE_UP;
                n_dn += op == EXL3_OP_DOWN;
                n_gd += op == EXL3_OP_GU_DN;
            }
            const bool fused = gd && rows >= EXL3_GD_MIN_ROWS && rows <= moe.x3gd_hi;
            CHECK_EQ(n_gd, fused ? 1 : 0);
            CHECK_EQ(n_gu, fused ? 0 : 1);
            CHECK_EQ(n_dn, fused ? 0 : 1);
            /* no other expert GEMM handle stands in for the EXL3 pair */
            for (const auto& issue : ctx.issues) CHECK(issue.op != moe.op_dn || !fused);
        }
    fn4_exl3_gd_flag().store(saved);
}

/* qfn-on-ds lever DRZ-K (Qwen loop round 18): RADIANCE_FN4_DRZ_KEEP names the layers whose EXL3 ops are declared with
 * drz_keep 1 (exl3r4d then keeps their dead-row stores under exl3_drz 1). A listed layer's gate_up, down and fused chain
 * carry it; an unlisted layer, the variable unset, and "prot" on a layer without a protected expert declare exactly
 * today's parameters (the negative controls). */
TEST(flashnext_drz_keep_declares_drz_keep_on_the_named_layers_only) {
    using namespace rad::arch;
    RadEncoding gu{}, dn{};
    REQUIRE_EQ(exl3_encoding_make(4, EXL3_CB_MUL1, 1, &gu), RAD_OK);
    REQUIRE_EQ(exl3_encoding_make(4, EXL3_CB_MUL1, 0, &dn), RAD_OK);
    const int64_t D = 256, F = 128, NE = 8, TK = 2, ROWS = 32;
    const char* saved_env = std::getenv("RADIANCE_FN4_DRZ_KEEP");
    const std::string saved = saved_env ? saved_env : "";
    /* the EXL3 ops' parameter lists of layer 3 declared under `env` (nullptr: unset): {op -> its drz_keep, -1 absent} */
    auto declare_with = [&](const char* env, std::vector<std::pair<std::string, long long>>* out, size_t* n_params) {
        if (env) setenv("RADIANCE_FN4_DRZ_KEEP", env, 1); else unsetenv("RADIANCE_FN4_DRZ_KEEP");
        RadBuilder b;
        b.encs = { { "ffn_gate_up_exps", gu }, { "ffn_down_exps", dn } };
        Names nm("");
        Geom g{};
        g.n_embd = D;
        g.max_tok = ROWS;
        g.world = 1;
        g.rank = 0;
        MoeFP8::Src src{};
        src.router = "mlp.gate.weight";
        src.experts = "mlp.experts";
        src.cfg.n_expert = src.cfg.n_expert_all = NE;
        src.cfg.top_k = TK;
        src.cfg.n_ff_exp = F;
        src.cfg.rows = ROWS;
        REQUIRE_EQ(MoeFP8::probe(&b, nm, 3, src, &src.cfg), RAD_OK);
        src.cfg.exl3_v12 = 1;
        MoeFP8::Wire w{};
        auto buf = [&](const char* name, uint32_t dt, int64_t rows, int64_t cols) {
            return decl_b(&b, name, dt, { rows, cols });
        };
        w.h.x = buf("h", RAD_BF16, ROWS, D);
        REQUIRE_EQ(w.h.declare_qs(&b, nm, g, "h", D), RAD_OK);
        w.logits = buf("logits", RAD_BF16, ROWS, NE);
        w.ids = buf("ids", RAD_I32, ROWS, TK);
        w.ew = buf("ew", RAD_BF16, ROWS, TK);
        w.eoff = decl_b(&b, "offset", RAD_I32, { NE + 1 });
        w.ecnt = decl_b(&b, "count", RAD_I32, { NE });
        w.sorted = decl_b(&b, "sorted", RAD_I32, { ROWS * TK });
        w.egu = buf("gate_up", RAD_BF16, ROWS * TK, 2 * F);
        w.eff.x = buf("ff", RAD_BF16, ROWS * TK, F);
        REQUIRE_EQ(w.eff.declare_qs(&b, nm, g, "ff", F, ROWS * TK), RAD_OK);
        w.edn = buf("down", RAD_BF16, ROWS * TK, D);
        MoeFP8 moe;
        REQUIRE_EQ(moe.declare(&b, nm, g, 3, w, src, false, false), RAD_OK);
        REQUIRE(moe.op_x3gd != 0u);
        out->clear();
        *n_params = 0;
        for (const RecOp& op : b.ops) {
            if (op.op.rfind("moe_exl3_", 0) != 0) continue;
            long long v = -1;
            for (const RecParam& q : op.p) if (q.key == "drz_keep") v = q.ival;
            out->push_back({ op.op, v });
            *n_params += op.p.size();
        }
    };
    std::vector<std::pair<std::string, long long>> unset_ops, keep_ops, other_ops, prot_ops;
    size_t n_unset = 0, n_keep = 0, n_other = 0, n_prot = 0;
    declare_with(nullptr, &unset_ops, &n_unset);
    declare_with("34,3,44", &keep_ops, &n_keep);
    declare_with("34,44,46,47", &other_ops, &n_other);
    declare_with("prot", &prot_ops, &n_prot);   /* the fake container keeps no bf16 expert */
    if (saved_env) setenv("RADIANCE_FN4_DRZ_KEEP", saved.c_str(), 1); else unsetenv("RADIANCE_FN4_DRZ_KEEP");
    REQUIRE_EQ(unset_ops.size(), (size_t)3);   /* gate_up, down, the fused chain */
    REQUIRE_EQ(keep_ops.size(), unset_ops.size());
    for (size_t i = 0; i < unset_ops.size(); ++i) {
        CHECK_EQ(unset_ops[i].second, -1LL);
        CHECK_EQ(other_ops[i].second, -1LL);
        CHECK_EQ(prot_ops[i].second, -1LL);
        CHECK(keep_ops[i].first == unset_ops[i].first);
        CHECK_EQ(keep_ops[i].second, 1LL);
    }
    /* the named layer adds exactly one parameter an op; every control declares today's lists */
    CHECK_EQ(n_keep, n_unset + unset_ops.size());
    CHECK_EQ(n_other, n_unset);
    CHECK_EQ(n_prot, n_unset);
}

/* F53 (Qwen loop round 18): a resolved geometry carries M LAST (the band sets it after the declared keys), so drz_keep
 * declared before it must not take one of exl3_gd_params' fixed nine / five places: both halves of the fused chain still
 * parse, with the same parameters as without it (the start refused 'shape this kernel does not serve' when it did). */
TEST(exl3_gd_params_leave_drz_keep_out_of_the_halves_shape_parameters) {
    auto I = [](const char* k, long long v) { RadParam q{}; q.key = k; q.kind = RAD_P_INT; q.ival = v; return q; };
    auto S = [](const char* k, const char* v) { RadParam q{}; q.key = k; q.kind = RAD_P_STR; q.sval = v; return q; };
    const RadParam all[10] = { I("N", 1280), I("K", 2560), I("n_expert", 128), I("top_k", 10), S("dtype", "exl3k4"),
                               S("codebook", "mul1"), I("N_odd", 1280), I("K_odd", 2560), I("drz_keep", 1), I("M", 16) };
    int ng0 = 0, nd0 = 0;
    for (int with = 0; with <= 1; ++with) {
        RadParam q[10];
        int n = 0;
        for (const RadParam& x : all) if (with || std::strcmp(x.key, "drz_keep") != 0) q[n++] = x;
        RadParam pg[15], pd[14];
        int ng = 0, nd = 0;
        exl3_gd_params(q, n, pg, &ng, pd, &nd);
        Exl3Geom gg{}, gd{};
        CHECK_EQ(exl3_geom_parse(pg, ng, EXL3_GATE_UP, exl3_geom_two_classes(pg, ng), &gg), RAD_OK);
        CHECK_EQ(exl3_geom_parse(pd, nd, EXL3_DOWN, exl3_geom_two_classes(pd, nd), &gd), RAD_OK);
        CHECK_EQ((long long)gg.M, 16LL);
        CHECK_EQ((long long)gd.M, 16LL);
        CHECK(rad_param_find(pg, ng, "drz_keep") == nullptr);
        CHECK(rad_param_find(pd, nd, "drz_keep") == nullptr);
        if (!with) { ng0 = ng; nd0 = nd; }
        else { CHECK_EQ(ng, ng0); CHECK_EQ(nd, nd0); }
    }
}

/* A quantised container may keep one linear as the checkpoint holds it. Flash-Next's recipe leaves
 * the QSA indexer's projection plain bf16 (its top-k is a hard choice between blocks), so in a
 * four-bit model with fp8 linears it is declared bf16 and read by `gemm_nt` over its input's bf16
 * plane, while the attention projections beside it stay block fp8. */
TEST(a_quantised_flash_next_reads_its_plain_indexer_as_bf16) {
    RadModelMeta meta = qwen4exp_meta();
    RadEncoding w4 = rad_enc_affine(RAD_I4, RAD_BF16, 1, 128);
    rad_enc_copy_str(w4.transform, "fwht128");
    const RadEncoding plain = rad_enc_plain(RAD_BF16);
    REQUIRE(rad_enc_valid(&w4) && rad_enc_valid(&plain));

    RadBuildCtx c = build_ctx(0, 1);
    c.max_tok = 2048; c.max_seqs = 8; c.max_spec = 3; c.max_ctx = 200000;
    RadBuilder b;
    b.encs = { { "ffn_gate_up_exps", w4 }, { "ffn_down_exps", w4 }, { "qsa_qk", plain } };
    REQUIRE_EQ(qwen4exp_fp8::declare(&b, &meta, &c), RAD_OK);
    int qk = 0, qk_bf16 = 0, attn_k_fp8 = 0;
    for (const RecWeight& w : b.weights) {
        if (w.name.find(".qsa_qk.weight") != std::string::npos) {
            ++qk;
            qk_bf16 += w.d.dtype == RAD_BF16 && !w.d.planes;
        }
        if (w.name.find(".attn_k.weight") != std::string::npos) attn_k_fp8 += w.d.dtype == RAD_F8E4M3;
    }
    CHECK(qk > 0);
    CHECK_EQ(qk_bf16, qk);
    CHECK(attn_k_fp8 > 0);
    /* every op that reads an indexer weight is the plain GEMM */
    int qk_ops = 0, qk_plain_ops = 0;
    for (const RecOp& o : b.ops)
        for (rad_weight wh : o.w)
            if (wh && b.weights[wh - 1].name.find(".qsa_qk.weight") != std::string::npos) {
                ++qk_ops;
                qk_plain_ops += o.op == "gemm_nt";
            }
    CHECK(qk_ops > 0);
    CHECK_EQ(qk_plain_ops, qk_ops);
}

/* A quantised layer may keep a few experts plain bf16. Layer 1 of a four-bit Flash-Next keeps
 * experts 3 and 10: that layer's sort places them last, its four-bit GEMMs serve the others in
 * slots 0..n-3 with no gap (a layer's experts are consecutive fixed-size units and routing counts
 * are in sort order), and the two are static bf16 weights behind a bf16 grouped GEMM pair, one of
 * which writes the same routed output as the four-bit down GEMM. Other layers are ordinary. */
TEST(a_four_bit_layer_serves_its_plain_experts_beside_the_rest) {
    RadModelMeta meta = qwen4exp_meta();
    RadEncoding w4 = rad_enc_affine(RAD_I4, RAD_BF16, 1, 128);
    rad_enc_copy_str(w4.transform, "fwht128");
    const RadEncoding plain = rad_enc_plain(RAD_BF16);
    REQUIRE(rad_enc_valid(&w4) && rad_enc_valid(&plain));

    RadBuildCtx c = build_ctx(0, 1);
    c.max_tok = 2048; c.max_seqs = 8; c.max_spec = 3; c.max_ctx = 200000;
    RadBuilder b;
    b.encs = { { "blk.1.ffn_gate_up_exps.3.weight", plain }, { "blk.1.ffn_down_exps.3.weight", plain },
               { "blk.1.ffn_gate_up_exps.10.weight", plain }, { "blk.1.ffn_down_exps.10.weight", plain },
               { "ffn_gate_up_exps", w4 }, { "ffn_down_exps", w4 } };
    REQUIRE_EQ(qwen4exp_fp8::declare(&b, &meta, &c), RAD_OK);
    const qwen4exp_fp8::Model& m = qwen4exp_fp8::g_model[0];
    CHECK_EQ(m.moecfg.expert_w4, 1);
    const int64_t ne = m.moecfg.n_expert;

    auto param = [](const RecOp& o, const char* k) -> const RecParam* {
        for (const RecParam& p : o.p) if (p.key == k) return &p;
        return nullptr;
    };
    auto layer_of = [&](const RecOp& o) -> int {
        for (rad_weight wh : o.w)
            if (wh) {
                const std::string& n = b.weights[wh - 1].name;
                if (n.rfind("blk.", 0) == 0) return std::atoi(n.c_str() + 4);
            }
        return -1;
    };
    /* the sorts: only layer 1's names the two experts */
    int prot_sorts = 0, plain_sorts = 0;
    for (const RecOp& o : b.ops)
        if (o.op == "moe_scatter" || o.op == "router_topk_scatter") {
            const RecParam* p = param(o, "protect");
            if (p) { ++prot_sorts; CHECK_EQ(p->sval, std::string("3,10")); }
            else ++plain_sorts;
        }
    CHECK(prot_sorts >= 1);
    CHECK(plain_sorts > 0);
    /* the grouped GEMMs of layer 1 */
    int q_ops = 0, bf_ops = 0;
    for (const RecOp& o : b.ops) {
        if (layer_of(o) != 1) continue;
        if (o.op == "moe_gemm_q") {
            ++q_ops;
            CHECK_EQ(param(o, "n_expert")->ival, ne - 2);
            for (rad_weight wh : o.w) {
                const std::string& n = b.weights[wh - 1].name;
                CHECK(n.find("exps.3.") == std::string::npos && n.find("exps.10.") == std::string::npos);
            }
        }
        if (o.op == "moe_gemm") {
            ++bf_ops;
            CHECK_EQ(param(o, "n_expert")->ival, 2);
            CHECK_EQ(param(o, "dtype")->sval, std::string("bf16"));
            REQUIRE_EQ(o.w.size(), (size_t)2);
            const std::string& n0 = b.weights[o.w[0] - 1].name;
            const std::string& n1 = b.weights[o.w[1] - 1].name;
            CHECK(n0.find("exps.3.weight") != std::string::npos);
            CHECK(n1.find("exps.10.weight") != std::string::npos);
        }
    }
    CHECK_EQ(q_ops, 2);
    CHECK_EQ(bf_ops, 2);
    /* layer 1's four-bit experts fill slots 0..ne-3 with none missing; the plain ones are static
     * bf16 weights */
    std::vector<int> slot_seen((size_t)ne, 0);
    int plain_w = 0;
    for (const RecWeight& w : b.weights) {
        if (w.name.rfind("blk.1.ffn_", 0) != 0 || w.name.find("_exps.") == std::string::npos) continue;
        const bool prot_name = w.name.find("exps.3.") != std::string::npos ||
                               w.name.find("exps.10.") != std::string::npos;
        if (prot_name) {
            ++plain_w;
            CHECK_EQ(w.d.dtype, (uint32_t)RAD_BF16);
            CHECK_EQ(w.d.group.expert, -1);
            CHECK_EQ(w.d.access, RAD_ACCESS_PER_TOKEN);
        } else if (w.d.group.expert >= 0 && w.d.group.expert < ne) {
            slot_seen[(size_t)w.d.group.expert] = 1;
        }
    }
    CHECK_EQ(plain_w, 4);
    int filled = 0;
    for (int64_t s = 0; s < ne; ++s) filled += slot_seen[(size_t)s];
    CHECK_EQ(filled, (int)(ne - 2));
    CHECK_EQ(slot_seen[(size_t)(ne - 1)] + slot_seen[(size_t)(ne - 2)], 0);

    /* An odd plain count leaves the rest unsplittable into two equal parity tables: refused. */
    RadBuilder odd;
    odd.encs = { { "blk.1.ffn_gate_up_exps.3.weight", plain }, { "blk.1.ffn_down_exps.3.weight", plain },
                 { "ffn_gate_up_exps", w4 }, { "ffn_down_exps", w4 } };
    CHECK(qwen4exp_fp8::declare(&odd, &meta, &c) != RAD_OK);

    /* With two ranks each holding a slice of every expert, a plain expert is sliced evenly too
     * (gate_up 2 x 320 rows, down 320 columns) and its GEMMs are that wide. */
    {
        RadBuildCtx c2 = build_ctx(0, 2);
        c2.max_tok = 2048; c2.max_seqs = 8; c2.max_spec = 3; c2.max_ctx = 200000;
        RadBuilder sb;
        sb.encs = b.encs;
        REQUIRE_EQ(qwen4exp_fp8::declare(&sb, &meta, &c2), RAD_OK);
        int sliced = 0;
        for (const RecWeight& w : sb.weights) {
            if (w.name != "blk.1.ffn_gate_up_exps.3.weight" && w.name != "blk.1.ffn_down_exps.3.weight")
                continue;
            ++sliced;
            if (w.name.find("gate_up") != std::string::npos) {
                CHECK_EQ(w.d.shape[0], 640);
                CHECK_EQ(w.d.shard, RAD_SHARD_ROW);
                CHECK_EQ(w.d.n_row_parts, 2);
            } else {
                CHECK_EQ(w.d.shape[1], 320);
                CHECK_EQ(w.d.shard, RAD_SHARD_COL);
            }
        }
        CHECK_EQ(sliced, 2);
        int widths_ok = 0;
        for (const RecOp& o : sb.ops)
            if (o.op == "moe_gemm" && param(o, "n_expert")->ival == 2)
                widths_ok += (param(o, "N")->ival == 640 && param(o, "K")->ival == 2560) ||
                             (param(o, "N")->ival == 2560 && param(o, "K")->ival == 320);
        CHECK_EQ(widths_ok, 2);
    }

    /* The expert the format is probed from may be a plain one; the probe reads on to the first
     * four-bit expert, so the model is four-bit, not bf16. */
    RadBuilder first;
    first.encs = { { "blk.0.ffn_gate_up_exps.0.weight", plain }, { "blk.0.ffn_down_exps.0.weight", plain },
                   { "blk.0.ffn_gate_up_exps.1.weight", plain }, { "blk.0.ffn_down_exps.1.weight", plain },
                   { "ffn_gate_up_exps", w4 }, { "ffn_down_exps", w4 } };
    REQUIRE_EQ(qwen4exp_fp8::declare(&first, &meta, &c), RAD_OK);
    CHECK_EQ(qwen4exp_fp8::g_model[0].moecfg.expert_w4, 1);
    CHECK_EQ(qwen4exp_fp8::g_model[0].moecfg.expert_bf16, 0);
}

TEST(a_sizing_declare_leaves_the_step_state_alone_and_shrinks_only_rows) {
    (void)&qwen4exp_fp8::step;     /* included for its declare */
    RadModelMeta meta = qwen4exp_meta();
    RadArchProbe pb{};
    CHECK_OK(qwen4exp_fp8::probe(&meta, &pb));
    CHECK(pb.shape_probe_ok);
    CHECK(pb.control_vector_ok);

    /* A 4096 budget under a span (RadBuildCtx::max_mixed_tok 2048: a step wider than 2048 is one
     * sequence) reads in pass-wide pieces and scores a pass-tall plane in windows, and at four
     * ranks pipelines its prefill (step_pipelined), declaring an all-reduce at `overlap` 1 a
     * block; the sizing declare, at a max_tok no wider than a pass, has to declare the same ones.
     * At two ranks the gated residual's fused write takes the all-reduce, so nothing pipelines.
     * Without the span a 4096 budget declares none of it. */
    struct Shape { int64_t tok, mixed; };
    for (const Shape sh : { Shape{ 2048, 0 }, Shape{ 4096, 0 }, Shape{ 4096, 2048 } })
    for (int world : { 1, 2, 4 }) {
        for (int rank = 0; rank < world; ++rank) {
            const int64_t real_tok = sh.tok;
            const bool mixed = sh.mixed > 0;
            RadBuildCtx c = build_ctx(rank, world);
            c.max_tok  = real_tok;
            c.max_mixed_tok = sh.mixed;
            c.max_seqs = 8;
            c.max_spec = 3;
            c.max_ctx  = 200000;
            RadBuilder full;
            REQUIRE_EQ(qwen4exp_fp8::declare(&full, &meta, &c), RAD_OK);
            const qwen4exp_fp8::Model& m = qwen4exp_fp8::g_model[rank];
            const int64_t max_tok = m.g.max_tok;
            const int64_t max_work = m.qsacfg.max_work;
            /* The score plane: a pass tall where a wider step is one sequence, max_tok rows
             * otherwise. */
            if (const RecBuf* sc = find_b(full, "qsa_score")) {
                const int64_t want = mixed ? 2048 : c.max_tok;
                CHECK_EQ(sc->d.shape[0], want);
                CHECK_EQ(m.qsacfg.plane_rows, want < c.max_tok ? want : 0);
            }
            /* And under a span every connection read is declared no wider than a pass: a wider
             * step reads in pieces, and the read's scratch follows its band. */
            {
                const int64_t want = (mixed && c.max_tok > 2048) ? 2048 : c.max_tok;
                int reads = 0, wide = 0;
                for (const auto& o : full.ops) {
                    if (o.op != "hc_read") continue;
                    ++reads;
                    const RecParam* pm = param(&o, "M");
                    if (!pm || pm->ihi != want) ++wide;
                }
                CHECK(reads > 0);
                CHECK_EQ(wide, 0);
            }
            /* The pipelined step's all-reduces at `overlap` 1, a block each, only where it runs,
             * with the buffer its second lane touches named concurrent. */
            {
                int lane = 0;
                for (const auto& o : full.ops)
                    if (o.op == "all_reduce" && pint(&o, "overlap") == 1) ++lane;
                const bool pipe = mixed && world > 2;
                CHECK_EQ(lane > 0, pipe);
                const RecBuf* x = find_b(full, "x");
                REQUIRE(x != nullptr);
                const rad_buf xh = (rad_buf)(x - full.bufs.data()) + 1;
                CHECK_EQ(std::count(full.concurrent.begin(), full.concurrent.end(), xh) > 0, pipe);
                CHECK_EQ(find_b(full, "pipe_cu") != nullptr, mixed);
            }
            const rad_op last_op = (rad_op)full.ops.size();
            CHECK_EQ(max_tok, real_tok);

            RadBuildCtx p = c;
            p.max_tok = 256;
            p.shape_probe = 1;
            RadBuilder small;
            REQUIRE_EQ(qwen4exp_fp8::declare(&small, &meta, &p), RAD_OK);

            /* The step's state is still the real declare's. */
            CHECK_EQ(m.g.max_tok, max_tok);
            CHECK_EQ(m.qsacfg.max_work, max_work);
            CHECK_EQ((rad_op)full.ops.size(), last_op);

            /* The same graph, and the same buffers with only their rows smaller. */
            REQUIRE_EQ(small.ops.size(), full.ops.size());
            int fixed_differ = 0;
            for (size_t i = 0; i < full.ops.size(); ++i) {
                CHECK_EQ(small.ops[i].op, full.ops[i].op);
                /* Only the ranged parameter may differ; a fixed one following max_tok would run
                 * the kernel at the real size against a level's buffers. */
                REQUIRE_EQ(small.ops[i].p.size(), full.ops[i].p.size());
                for (size_t k = 0; k < full.ops[i].p.size(); ++k) {
                    const RecParam& a = full.ops[i].p[k];
                    const RecParam& q = small.ops[i].p[k];
                    if (a.kind == RAD_P_RANGE) continue;
                    /* Capacities in libr4d's schema (RAD_PROLE_CAPACITY) may shrink: qsa_work
                     * launches as wide as its `page` operand regardless of `work`, and
                     * attn_paged_gate_quant by its block table's rows regardless of `max_seqs`. */
                    const bool cap = (full.ops[i].op == "qsa_work" && a.key == "work") ||
                                     (full.ops[i].op == "attn_paged_gate_quant" &&
                                      a.key == "max_seqs");
                    if (cap && q.ival <= a.ival) continue;
                    if (a.ival != q.ival || a.sval != q.sval || a.dval != q.dval) {
                        fprintf(stderr, "    op %zu '%s' param '%s': %lld at 2048, %lld at 256\n",
                                i, full.ops[i].op.c_str(), a.key.c_str(), a.ival, q.ival);
                        ++fixed_differ;
                    }
                }
            }
            CHECK_EQ(fixed_differ, 0);
            REQUIRE_EQ(small.bufs.size(), full.bufs.size());
            int shrank = 0;
            for (size_t i = 0; i < full.bufs.size(); ++i) {
                const RadBufDecl& f = full.bufs[i].d;
                const RadBufDecl& q = small.bufs[i].d;
                CHECK_EQ(small.bufs[i].name, full.bufs[i].name);
                CHECK_EQ(q.rank, f.rank);
                CHECK_EQ(q.kind, f.kind);
                for (uint32_t d = 1; d < f.rank; ++d) {
                    if (q.shape[d] != f.shape[d])
                        fprintf(stderr, "    '%s' extent %u: %lld at 2048, %lld at 256\n",
                                full.bufs[i].name.c_str(), d, (long long)f.shape[d],
                                (long long)q.shape[d]);
                    CHECK_EQ(q.shape[d], f.shape[d]);
                }
                CHECK(q.shape[0] <= f.shape[0]);
                shrank += q.shape[0] < f.shape[0];
            }
            CHECK(shrank > 10);
        }
    }
}

/* Four ranks on Flash-Next: KV heads replicate, expert widths split, most fused collectives drop.
 *
 *   - KV heads cannot be cut four ways, so they are replicated in pairs: one KV head per rank,
 *     ranks {0,1} reading rows [0,256) of the checkpoint's k/v projection and {2,3} [256,512).
 *     This is a span, not a shard index, and the only place a rank names the container rows it
 *     wants, so it is asserted as agreeing spans whose union is the whole projection.
 *   - An expert is 640 columns, five 128-column scale blocks, which four ranks cannot cut evenly.
 *     So the width divides, unevenly by class, not the expert set: every rank routes all 512
 *     experts and computes [lo, hi) of each, the odd block rotating with expert number mod 4, five
 *     blocks per four experts on every rank. Sharding the experts would not work: protection is
 *     per-rank, so a rank could own one plain bf16 expert and an odd count of quantised ones, while
 *     the grouped GEMM takes two equal parity tables (the recipe protects experts in pairs).
 *   - Fused all-reduces are world-2 kernels (`ar_wire_is_exact` and `ar_fused_ok` return false
 *     otherwise), except the gated residual's write: `ar_hc_write` and `ar_gather_hc_write` also
 *     exist at four, on the exact wire only (`wire` 0) and over a decode or verify step's rows,
 *     max_seqs * (1 + max_spec). Every block still declares its standalone `all_reduce`, and every
 *     MoE block its `moe_gather`, for the steps the fused write declines. The world-2 contrast
 *     below catches a fused declare gated on the wrong condition.
 *
 * Expected numbers derive from this file's meta (n_head 24, n_head_kv 2, head_dim 256,
 * num_experts 512); the production container's unsharded k_proj height (512 rows) is asserted as a
 * relation, not a literal. */
TEST(flashnext_tp4_replicates_kv_heads_and_splits_expert_widths) {
    RadModelMeta meta = qwen4exp_meta();
    const int      world    = 4;
    const int64_t  n_head   = meta.n_head;        /* 24 query heads */
    const int64_t  n_head_kv = meta.n_head_kv;    /* 2 KV heads, fewer than the ranks */
    const int64_t  head_dim = meta.head_dim;      /* 256 */
    const int64_t  ne_all   = atoll(rad_meta_gets(&meta, "num_experts", "0"));
    REQUIRE(n_head % world == 0);
    REQUIRE_EQ(world % n_head_kv, (int64_t)0);   /* replication needs the multiple */
    REQUIRE(ne_all % world == 0);

    /* Full-attention layers of the eight-layer fixture: 3 and 7 (interval 4). */
    const int lfull = 3;
    const std::string kq = "blk." + std::to_string(lfull) + ".attn_k.weight";
    const std::string kv = "blk." + std::to_string(lfull) + ".attn_v.weight";

    RadBuilder b[world];
    RadBuildCtx  c[world];
    for (int r = 0; r < world; ++r) {
        c[r] = build_ctx(r, world);
        c[r].max_tok  = 2048;
        c[r].max_seqs = 8;
        c[r].max_spec = 3;
        c[r].max_ctx  = 200000;
        /* geom_from must accept a world larger than the KV head count. */
        REQUIRE_EQ(qwen4exp_fp8::declare(&b[r], &meta, &c[r]), RAD_OK);
    }

    for (int r = 0; r < world; ++r) {
        /* (1) A quarter of the query heads and one KV head, so gqa is 6, and the page is the QSA
         * compress block of 4 (qwen4exp_fp8.cpp's lay.attn.kv_block must agree with the row's
         * C_EQ("block_size", 4) or nothing resolves). */
        const RecOp* at = find_op(b[r], "attn_paged");
        REQUIRE(at != nullptr);
        CHECK_EQ(pint(at, "n_head"), n_head / world);
        CHECK_EQ(pint(at, "gqa"), n_head / world);   /* one KV head, so gqa == the rank's heads */
        CHECK_EQ(pint(at, "block_size"), 4);
        /* The full-attention KV group (group 0, kv_attn, declared first) holds this rank's one
         * head. */
        REQUIRE(b[r].kv_groups.size() > 0);
        CHECK_EQ(b[r].kv_groups[0].name, std::string("kv_attn"));
        CHECK_EQ(b[r].kv_groups[0].d.n_head_kv, 1);
        CHECK_EQ(b[r].kv_groups[0].d.head_dim, head_dim);

        /* (2) One KV head's rows (256 per rank) and the span locating them in the entry. Each pair
         * of ranks declares the same span, and the two spans cover the checkpoint's whole k_proj
         * (asserted as a relation below). */
        for (const std::string& wn : {kq, kv}) {
            const RecWeight* w = find_w(b[r], wn);
            REQUIRE(w != nullptr);
            CHECK_EQ(w->d.shape[0], head_dim);          /* one head */
            CHECK_EQ(w->d.shape[1], meta.n_embd);       /* K is not sharded */
            CHECK_EQ(w->d.shard, RAD_SHARD_ROW);
            CHECK(w->span_set);
            CHECK_EQ(w->span_hi - w->span_lo, w->d.shape[0]);
            CHECK_EQ(w->span_lo, (int64_t)(r / (world / n_head_kv)) * head_dim);
            CHECK_EQ(w->span_hi, w->span_lo + head_dim);
        }
        /* (3) Every rank routes every expert and computes a slice of each. The router and expert
         * set are replicated (n_expert 512, base 0); ranks divide each expert's width in whole
         * 128-column scale blocks. */
        const RecOp* sc = find_op(b[r], "moe_scatter");
        REQUIRE(sc != nullptr);
        CHECK_EQ(pint(sc, "n_expert"), ne_all);
        CHECK_EQ(pint(sc, "expert_base"), (int64_t)0);
        const RecOp* tk = find_op(b[r], "router_topk");
        REQUIRE(tk != nullptr);
        CHECK_EQ(pint(tk, "n_expert"), ne_all);         /* replicated routing */
        if (const RecOp* ts = find_op(b[r], "router_topk_scatter")) {
            CHECK_EQ(pint(ts, "n_expert"), ne_all);
            CHECK_EQ(pint(ts, "expert_base"), (int64_t)0);
        }
        /* Each rank's width per class, as a span on every expert's down projection (no expert is
         * protected here, so class = expert number mod 4). These literals are the TP4 MoE contract:
         * five 128-blocks over four ranks, the odd block rotating with the class. They are written
         * out rather than recomputed from the plugin's formula on purpose. */
        const int64_t blk = 128;                    /* RAD_FP8_BLOCK, the scale block width */
        const int64_t nblk = meta.n_ff / blk;        /* five at the fixture's 640 */
        const int64_t cls_lo[4][4] = { { 0, 512, 384, 256 }, { 256, 0, 512, 384 },
                                       { 384, 256, 0, 512 }, { 512, 384, 256, 0 } };
        const int64_t cls_hi[4][4] = { { 256, 640, 512, 384 }, { 384, 256, 640, 512 },
                                       { 512, 384, 256, 640 }, { 640, 512, 384, 256 } };
        REQUIRE_EQ(nblk, (int64_t)5);
        int spanned[4] = { 0, 0, 0, 0 };
        for (const RecWeight& w : b[r].weights) {
            if (w.name.rfind("blk.0.ffn_down_exps.", 0) != 0) continue;
            if (w.name.compare(w.name.size() - 7, 7, ".weight") != 0) continue;
            const int q = atoi(w.name.c_str() + 20) % 4;      /* the expert's class */
            CHECK(w.span_set);
            CHECK_EQ(w.span_lo, cls_lo[r][q]);
            CHECK_EQ(w.span_hi, cls_hi[r][q]);
            ++spanned[q];
        }
        for (int q = 0; q < 4; ++q)
            CHECK_EQ(spanned[q], ne_all / 4);            /* every expert of each class declared */
        /* The four ranks' slices of one class tile its width exactly: no block unserved and none
         * claimed twice (the all-reduce would double it). */
        for (int q = 0; q < 4; ++q) {
            int64_t covered = 0;
            for (int r2 = 0; r2 < world; ++r2)
                for (int64_t i = 0; i < nblk; ++i) {
                    const int64_t lo = cls_lo[r2][q], hi = cls_hi[r2][q];
                    if (lo <= i * blk && i * blk < hi) ++covered;
                }
            CHECK_EQ(covered, nblk);   /* per class, exactly once each */
        }
        /* Every rank takes the same width, five blocks per four experts; that is why there are
         * four classes rather than two. */
        {
            int64_t sum = 0;
            for (int q = 0; q < 4; ++q) sum += cls_hi[r][q] - cls_lo[r][q];
            CHECK_EQ(sum, nblk * blk);
        }
        /* The gate/up GEMM's four classes follow the same split, doubled since the operand stacks
         * gate and up; buffers take the widest class. No parity op remains. */
        const RecOp* gu = find_op(b[r], "moe_gemm_q_mod4");
        REQUIRE(gu != nullptr);
        CHECK_EQ(pint(gu, "N"), 2 * (cls_hi[r][0] - cls_lo[r][0]));
        CHECK_EQ(pint(gu, "N_1"), 2 * (cls_hi[r][1] - cls_lo[r][1]));
        CHECK_EQ(pint(gu, "N_2"), 2 * (cls_hi[r][2] - cls_lo[r][2]));
        CHECK_EQ(pint(gu, "N_3"), 2 * (cls_hi[r][3] - cls_lo[r][3]));
        CHECK_EQ(pint(gu, "n_expert"), ne_all);
        CHECK_EQ(gu->w.size(), (size_t)(2 * ne_all));   /* codes and scales, each expert once */
        CHECK_EQ(count_op(b[r], "moe_gemm_q"), 0);

        /* (4) A standalone collective per reduction, plus the exact four-rank ar_hc_write and
         * ar_gather_hc_write (the gather form on each MoE connection), but no fused norm. Both
         * fused forms state the exact wire and range over a decode or verify step's rows,
         * 8 * (1 + 3), the architecture's own bound. */
        CHECK(count_op(b[r], "all_reduce") > 0);
        CHECK_EQ(pint(find_op(b[r], "all_reduce"), "world_size"), world);
        CHECK(count_op(b[r], "ar_hc_write") > 0);
        CHECK(count_op(b[r], "moe_gather") > 0);
        CHECK(count_op(b[r], "ar_gather_hc_write") > 0);
        CHECK(count_op(b[r], "ar_gather_hc_write") <= count_op(b[r], "moe_gather"));
        for (const RecOp& o : b[r].ops) {
            if (o.op != "ar_hc_write" && o.op != "ar_gather_hc_write") continue;
            CHECK_EQ(pint(&o, "world_size"), world);
            CHECK_EQ(pint(&o, "wire"), 0);                 /* exact only, stated */
            const RecParam* m = param(&o, "M");
            REQUIRE(m != nullptr);
            CHECK_EQ(m->kind, (int)RAD_P_RANGE);
            CHECK_EQ(m->ihi, c[r].max_seqs * (1 + c[r].max_spec));
        }
        CHECK_EQ(count_op(b[r], "ar_rmsnorm_quant_fp8"), 0);
    }

    /* The pairs agree and their union is the whole projection, n_head_kv * head_dim rows (a
     * container fact, so asserted as a relation). */
    for (const std::string& wn : {kq, kv}) {
        CHECK_EQ(find_w(b[0], wn)->span_hi, find_w(b[1], wn)->span_hi);
        CHECK_EQ(find_w(b[2], wn)->span_lo, find_w(b[3], wn)->span_lo);
        CHECK_EQ(find_w(b[0], wn)->span_lo, find_w(b[2], wn)->span_hi - n_head_kv * head_dim);
        const int64_t lo = find_w(b[0], wn)->span_lo;
        const int64_t hi = find_w(b[2], wn)->span_hi;
        CHECK_EQ(hi - lo, n_head_kv * head_dim);
        CHECK_EQ(hi - lo, world * find_w(b[0], wn)->d.shape[0] / (world / n_head_kv));
    }

    /* (5) All four ranks declare the same ops; shards differ only in parameters and spans, since
     * the plan must not vary by rank. */
    for (int r = 1; r < world; ++r) {
        if (op_names(b[r]) != op_names(b[0])) {
            fprintf(stderr, "    rank %d differs from rank 0 in its op list (%zu vs %zu)\n", r,
                    b[r].ops.size(), b[0].ops.size());
            for (size_t i = 0; i < b[0].ops.size() && i < b[r].ops.size(); ++i)
                if (b[0].ops[i].op != b[r].ops[i].op) {
                    fprintf(stderr, "    first at %zu: '%s' vs '%s'\n", i,
                            b[0].ops[i].op.c_str(), b[r].ops[i].op.c_str());
                    break;
                }
        }
        CHECK_EQ(join(op_names(b[r])), join(op_names(b[0])));
    }

    /* The shared expert is split by whole blocks, unevenly at four: 640 is five 128-blocks, and
     * rank 2 takes the extra one, after the plain experts' extra tiles on ranks 0 and 1
     * (qwen4exp_fp8.cpp's shared_place). Ranks 2, 3, 0, 1 cut [0,256) [256,384) [384,512)
     * [512,640). At two ranks, rank 0 takes three of five. */
    const int64_t sh_lo[] = { 384, 512, 0,   256 };
    const int64_t sh_hi[] = { 512, 640, 256, 384 };
    for (int r = 0; r < world; ++r) {
        const RecWeight* sg = find_w(b[r], "blk.0.ffn_gate_up_shexp.weight");
        REQUIRE(sg != nullptr);
        CHECK(sg->span_set);
        CHECK_EQ(sg->span_lo, sh_lo[r]);
        CHECK_EQ(sg->span_hi, sh_hi[r]);
        CHECK_EQ(sg->d.shape[0], 2 * (sh_hi[r] - sh_lo[r]));   /* gate's and up's rows */
    }
    /* Every block of the shared expert has exactly one owner. */
    for (int64_t i = 0; i < 640; i += 128) {
        int owners = 0;
        for (int r = 0; r < world; ++r) {
            const RecWeight* sg = find_w(b[r], "blk.0.ffn_gate_up_shexp.weight");
            owners += sg->span_lo <= i && i < sg->span_hi;
        }
        CHECK_EQ(owners, 1);
    }

    /* At two ranks the KV heads split evenly, so the even shard selects the rows and no span is
     * declared. The fused forms resolve at world 2 over every step. */
    {
        RadBuilder h[2];
        for (int r = 0; r < 2; ++r) {
            RadBuildCtx c2 = build_ctx(r, 2);
            c2.max_tok  = 2048;
            c2.max_seqs = 8;
            c2.max_spec = 3;
            c2.max_ctx  = 200000;
            REQUIRE_EQ(qwen4exp_fp8::declare(&h[r], &meta, &c2), RAD_OK);
            const RecWeight* w = find_w(h[r], kq);
            REQUIRE(w != nullptr);
            CHECK_EQ(w->d.shape[0], n_head_kv / 2 * head_dim);   /* one of two heads */
            CHECK(!w->span_set);
            CHECK_EQ(h[r].kv_groups[0].d.n_head_kv, n_head_kv / 2);
            CHECK_EQ(pint(find_op(h[r], "attn_paged"), "gqa"), (n_head / 2) / (n_head_kv / 2));
            CHECK_EQ(pint(find_op(h[r], "moe_scatter"), "n_expert"), ne_all);
            CHECK_EQ(pint(find_op(h[r], "moe_scatter"), "expert_base"), 0);
            CHECK(count_op(h[r], "ar_hc_write") > 0);
            CHECK(count_op(h[r], "ar_gather_hc_write") > 0);
            /* Two ranks keep the exact write over every step, prefill chunks included. */
            for (const RecOp& o : h[r].ops) {
                if (o.op != "ar_hc_write") continue;
                CHECK_EQ(pint(&o, "wire"), 0);
                const RecParam* m = param(&o, "M");
                REQUIRE(m != nullptr);
                CHECK_EQ(m->ihi, c2.max_tok);
            }
            /* No ar_rmsnorm_quant_fp8 at either world: qwen4exp hands every block's norm
             * `kArNone`, since the reduction rides in the gated residual's write instead
             * (qwen4exp_fp8.cpp's block declares). */
            CHECK_EQ(count_op(h[r], "ar_rmsnorm_quant_fp8"), 0);
        }
    }

    /* Which steps the four-rank fused write takes: decode and verify steps, up to
     * max_seqs * (1 + max_spec) rows and never more than max_tok, whose message goes out exact (on
     * the lossy wire: under its floor or off its 128-element tile). The bound is the architecture's,
     * not a message size: 64 sequences at depth 3 are 256 rows (1.25 MiB) and still take it, while
     * a prefill chunk never does. The preceding block asks the same predicate. At two ranks it
     * equals ar_wire_is_exact, which itself stays false at four. */
    {
        rad::arch::Geom g4{};
        g4.world = 4; g4.n_embd = 2560; g4.wire_exact = 1; g4.wire_min_bytes = 128 * 1024;
        g4.max_tok = 2048; g4.max_seqs = 8; g4.max_spec = 3;
        CHECK_EQ(rad::arch::ar_wide_write_rows(g4), (int64_t)32);
        CHECK_EQ(rad::arch::ar_exact_write_rows(g4), (int64_t)32);
        CHECK(!rad::arch::ar_exact_write_takes(g4, 0));
        CHECK(rad::arch::ar_exact_write_takes(g4, 1));
        CHECK(rad::arch::ar_exact_write_takes(g4, 8));      /* a decode step */
        CHECK(rad::arch::ar_exact_write_takes(g4, 32));     /* every sequence verifying 1 + 3 */
        CHECK(!rad::arch::ar_exact_write_takes(g4, 33));    /* more: a prefill chunk */
        CHECK(!rad::arch::ar_exact_write_takes(g4, 2048));
        CHECK(!rad::arch::ar_wire_is_exact(g4, 8));
        g4.wire_exact = 0;
        CHECK(rad::arch::ar_exact_write_takes(g4, 25));     /* 125 KiB, under the floor */
        CHECK(!rad::arch::ar_exact_write_takes(g4, 26));    /* 130 KiB, goes on the ti8 wire */
        CHECK(!rad::arch::ar_exact_write_takes(g4, 32));
        g4.wire_exact = 1;
        g4.max_spec = 0;                                    /* one row per sequence */
        CHECK_EQ(rad::arch::ar_wide_write_rows(g4), (int64_t)8);
        CHECK(rad::arch::ar_exact_write_takes(g4, 8));
        CHECK(!rad::arch::ar_exact_write_takes(g4, 9));
        g4.max_seqs = 64; g4.max_spec = 3;
        CHECK(rad::arch::ar_exact_write_takes(g4, 256));    /* 1.25 MiB */
        CHECK(!rad::arch::ar_exact_write_takes(g4, 257));
        g4.max_tok = 128;                                   /* caps a step's rows */
        CHECK_EQ(rad::arch::ar_wide_write_rows(g4), (int64_t)128);
        CHECK(rad::arch::ar_exact_write_takes(g4, 128));
        CHECK(!rad::arch::ar_exact_write_takes(g4, 129));
        rad::arch::Geom g8 = g4;
        g8.world = 8;
        CHECK_EQ(rad::arch::ar_exact_write_rows(g8), (int64_t)0);
        CHECK(!rad::arch::ar_exact_write_takes(g8, 8));
        rad::arch::Geom g2 = g4;
        g2.world = 2; g2.max_tok = 4096; g2.max_seqs = 8;
        CHECK_EQ(rad::arch::ar_exact_write_rows(g2), g2.max_tok);
        for (int exact : { 0, 1 }) {
            g2.wire_exact = exact;
            for (int64_t T : { 1, 8, 25, 26, 33, 205, 4096 })
                CHECK(rad::arch::ar_exact_write_takes(g2, T) == rad::arch::ar_wire_is_exact(g2, T));
        }
    }
    /* The four-rank fused gather takes the fused write's steps, within one MoE pass. Only the
     * exact bound exists at four (the rotated form is never declared, so `rows6` is 0), and a step
     * the write declines keeps its plain gather. At two ranks ar_wire_is_exact picks the bound. */
    {
        rad::arch::Geom g4{};
        g4.world = 4; g4.n_embd = 2560; g4.wire_exact = 1; g4.wire_min_bytes = 128 * 1024;
        g4.max_tok = 2048; g4.max_seqs = 8; g4.max_spec = 3;
        CHECK(rad::arch::gather_taken(g4, 8, 32, 0));        /* a decode step */
        CHECK(rad::arch::gather_taken(g4, 32, 32, 0));       /* a verify step, one pass */
        CHECK(!rad::arch::gather_taken(g4, 33, 2048, 0));    /* the write declines it */
        CHECK(!rad::arch::gather_taken(g4, 8, 0, 0));        /* not declared */
        CHECK(!rad::arch::gather_taken(g4, 20, 16, 0));      /* two passes */
        g4.wire_exact = 0;
        CHECK(rad::arch::gather_taken(g4, 25, 32, 0));       /* under the floor */
        CHECK(!rad::arch::gather_taken(g4, 26, 32, 0));      /* goes on the ti8 wire */
        rad::arch::Geom g2 = g4;
        g2.world = 2;
        for (int64_t T : { 1, 8, 25, 26, 205, 4096 })
            for (int64_t r6 : { 0, 2048 }) {
                const int64_t r = rad::arch::ar_wire_is_exact(g2, T) ? 2048 : r6;
                CHECK(rad::arch::gather_taken(g2, T, 2048, r6) == (r > 0 && T <= r));
            }
    }
    /* At four, the lossy wire declares no rotated write or gather: only the exact forms, stating
     * `wire` 0, for decode and verify steps under the floor. */
    {
        RadBuilder b4;
        RadBuildCtx c4 = build_ctx(0, world);
        c4.max_tok = 2048; c4.max_seqs = 8; c4.max_spec = 3; c4.max_ctx = 200000;
        c4.tp_wire_lossy = 1;
        c4.tp_wire_min_bytes = 128 * 1024;
        REQUIRE_EQ(qwen4exp_fp8::declare(&b4, &meta, &c4), RAD_OK);
        CHECK(count_op(b4, "ar_hc_write") > 0);
        CHECK(count_op(b4, "ar_gather_hc_write") > 0);
        for (const RecOp& o : b4.ops) {
            if (o.op != "ar_hc_write" && o.op != "ar_gather_hc_write") continue;
            CHECK_EQ(pint(&o, "wire"), 0);
            const RecParam* m = param(&o, "M");
            REQUIRE(m != nullptr);
            CHECK_EQ(m->ihi, c4.max_seqs * (1 + c4.max_spec));
        }
    }

    /* A world that is not a multiple of the KV head count still declares: qwen4exp opts in via
     * geom_from's `attn_world_ok`, so attention runs on the largest multiple below the world and the
     * remaining ranks compute none (see the tp3 test). Nothing is rounded into a half head. A
     * plugin that does not opt in is refused at this world by geom_from. */
    {
        RadBuilder b3;
        RadBuildCtx c3 = build_ctx(0, 3);
        c3.max_tok = 2048; c3.max_seqs = 8; c3.max_spec = 3; c3.max_ctx = 200000;
        CHECK_EQ(qwen4exp_fp8::declare(&b3, &meta, &c3), RAD_OK);
    }
    {
        rad::arch::Geom g3{};
        RadBuildCtx c3 = build_ctx(0, 3);
        c3.max_tok = 2048; c3.max_seqs = 8; c3.max_spec = 3; c3.max_ctx = 200000;
        CHECK_EQ(rad::arch::geom_from(g3, &meta, &c3, "bf16", RAD_BF16, /*arch_splits_ff=*/true), RAD_E_INVAL);
        CHECK_EQ(rad::arch::geom_from(g3, &meta, &c3, "bf16", RAD_BF16, /*arch_splits_ff=*/true,
                           /*attn_world_ok=*/true), RAD_OK);
        CHECK(g3.attn_zero == false);
        CHECK_EQ(g3.attn_world, 2);
    }

    /* ---- A layer that keeps experts plain stays at four classes. Two plain experts leave 510
     * quantised ones, four leave 508; either way `moe_gemm_q_mod4` serves the layer, the class being
     * the expert's place in the sort mod 4 (plain ones sorted last). At 510, classes 0 and 1 hold
     * 128 experts and 2 and 3 hold 127 (the first tables take the remainder). The plain experts'
     * extra tiles go to ranks 0 and 1, so every rank holds the same routed width; the shared
     * expert's extra block is rank 2's. */
    {
        const RadEncoding w4p = [] { RadEncoding e = rad_enc_affine(RAD_I4, RAD_BF16, 1, 128);
                                     rad_enc_copy_str(e.transform, "fwht128"); return e; }();
        const RadEncoding plain = rad_enc_plain(RAD_BF16);
        /* The four-class slices, [lo, hi) by rank and place mod 4. */
        const int64_t c4_lo[4][4] = { { 0, 512, 384, 256 }, { 256, 0, 512, 384 },
                                      { 384, 256, 0, 512 }, { 512, 384, 256, 0 } };
        const int64_t c4_hi[4][4] = { { 256, 640, 512, 384 }, { 384, 256, 640, 512 },
                                      { 512, 384, 256, 640 }, { 640, 512, 384, 256 } };
        for (int nprot : { 2, 4 }) {
            const std::vector<int> pe = nprot == 2 ? std::vector<int>{ 3, 10 }
                                                   : std::vector<int>{ 3, 10, 21, 40 };
            for (int r = 0; r < world; ++r) {
                RadBuilder bp;
                for (int e : pe) {
                    bp.encs.push_back({ "blk.1.ffn_gate_up_exps." + std::to_string(e) + ".weight",
                                        plain });
                    bp.encs.push_back({ "blk.1.ffn_down_exps." + std::to_string(e) + ".weight",
                                        plain });
                }
                bp.encs.push_back({ "ffn_gate_up_exps", w4p });
                bp.encs.push_back({ "ffn_down_exps", w4p });
                RadBuildCtx cp = build_ctx(r, world);
                cp.max_tok = 2048; cp.max_seqs = 8; cp.max_spec = 3; cp.max_ctx = 200000;
                REQUIRE_EQ(qwen4exp_fp8::declare(&bp, &meta, &cp), RAD_OK);
                const int64_t n_reg = ne_all - nprot;
                /* layer 1's quantised GEMMs */
                int l1_ops = 0, other_ops = 0;
                for (const RecOp& o : bp.ops) {
                    if (o.op != "moe_gemm_q" && o.op != "moe_gemm_q_mod4") continue;
                    bool l1 = false;
                    for (rad_weight wh : o.w)
                        l1 = l1 || bp.weights[wh - 1].name.rfind("blk.1.", 0) == 0;
                    if (!l1) { CHECK_EQ(o.op, std::string("moe_gemm_q_mod4")); ++other_ops; continue; }
                    ++l1_ops;
                    CHECK_EQ(o.op, std::string("moe_gemm_q_mod4"));
                    CHECK_EQ(pint(&o, "n_expert"), n_reg);
                    CHECK_EQ(o.w.size(), (size_t)(2 * n_reg));
                    /* four runs, codes then scales, class by class; class q holds places q,
                     * q + 4, ... (128, 128, 127, 127 at 510) */
                    size_t at = 0;
                    for (int q = 0; q < 4; ++q) {
                        const int64_t nq = (n_reg + 3 - q) / 4;
                        for (int half = 0; half < 2; ++half)
                            for (int64_t j = 0; j < nq && at < o.w.size(); ++j, ++at) {
                                const std::string& wn = bp.weights[o.w[at] - 1].name;
                                const int e = atoi(wn.c_str() + wn.find("_exps.") + 6);
                                int place = e;
                                for (int x : pe) place -= x < e ? 1 : 0;
                                CHECK_EQ(place, (int)(q + 4 * j));
                                CHECK((wn.find(".scale") != std::string::npos) == (half == 1));
                            }
                    }
                    CHECK_EQ(at, o.w.size());
                }
                CHECK_EQ(l1_ops, 2);
                CHECK(other_ops > 0);
                /* each quantised expert of layer 1 gets its class's slice */
                int seen = 0;
                for (const RecWeight& w : bp.weights) {
                    if (w.name.rfind("blk.1.ffn_down_exps.", 0) != 0) continue;
                    if (w.name.compare(w.name.size() - 7, 7, ".weight") != 0) continue;
                    if (w.d.dtype == RAD_BF16) continue;          /* plain ones checked below */
                    const int e = atoi(w.name.c_str() + 20);
                    int place = e;
                    for (int x : pe) place -= x < e ? 1 : 0;
                    CHECK(w.span_set);
                    CHECK_EQ(w.span_lo, c4_lo[r][place % 4]);
                    CHECK_EQ(w.span_hi, c4_hi[r][place % 4]);
                    ++seen;
                }
                CHECK_EQ(seen, (int)n_reg);
                /* the plain experts' tiles by rank: 3, 3, 2, 2 */
                const int64_t p4_lo[4] = { 0, 192, 384, 512 },   p4_hi[4] = { 192, 384, 512, 640 };
                int pseen = 0;
                for (const RecWeight& w : bp.weights) {
                    if (w.name.rfind("blk.1.ffn_", 0) != 0 || w.d.dtype != RAD_BF16) continue;
                    if (w.name.find("_exps.") == std::string::npos) continue;
                    if (w.name.compare(w.name.size() - 7, 7, ".weight") != 0) continue;
                    CHECK(w.span_set);
                    CHECK_EQ(w.span_lo, p4_lo[r]);
                    CHECK_EQ(w.span_hi, p4_hi[r]);
                    ++pseen;
                }
                CHECK_EQ(pseen, 2 * nprot);
            }
        }
    }

    /* ---- The plain bf16 experts at four ranks.
     *
     * A second grouped GEMM serves them over their own slice of the same width: whole 64-wide
     * output tiles, one range per rank, uniform across a layer's protected experts (their GEMM
     * takes one table, so every entry has one geometry; they do not alternate by parity). The
     * width must be the expert's own, not derived from this rank's parity slices, which only match
     * at two ranks.
     *
     * Ten tiles over four ranks is 3, 3, 2, 2: uneven, whole tiles, each owned once. Ranks 0 and 1
     * compute 192 columns of every protected expert, ranks 2 and 3 compute 128; every rank holds
     * the same routed width, and rank 2 the shared expert's extra block (shared_place). Two
     * protected experts, as the production recipe pairs them. */
    {
        const RadEncoding w4p = [] { RadEncoding e = rad_enc_affine(RAD_I4, RAD_BF16, 1, 128);
                                     rad_enc_copy_str(e.transform, "fwht128"); return e; }();
        const RadEncoding plain = rad_enc_plain(RAD_BF16);
        /* [lo, hi) of the plain experts' columns per rank, written out: 3, 3, 2, 2 tiles. */
        const int64_t p_lo[4] = { 0,   192, 384, 512 };
        const int64_t p_hi[4] = { 192, 384, 512, 640 };
        for (int r = 0; r < world; ++r) {
            RadBuilder bp;
            bp.encs = { { "blk.1.ffn_gate_up_exps.3.weight", plain },
                        { "blk.1.ffn_down_exps.3.weight", plain },
                        { "blk.1.ffn_gate_up_exps.10.weight", plain },
                        { "blk.1.ffn_down_exps.10.weight", plain },
                        { "ffn_gate_up_exps", w4p }, { "ffn_down_exps", w4p } };
            RadBuildCtx cp = build_ctx(r, world);
            cp.max_tok = 2048; cp.max_seqs = 8; cp.max_spec = 3; cp.max_ctx = 200000;
            REQUIRE_EQ(qwen4exp_fp8::declare(&bp, &meta, &cp), RAD_OK);
            const int64_t wp = p_hi[r] - p_lo[r];
            int seen = 0;
            for (const RecWeight& w : bp.weights) {
                if (w.name.rfind("blk.1.ffn_gate_up_exps.", 0) != 0 &&
                    w.name.rfind("blk.1.ffn_down_exps.", 0) != 0) continue;
                if (w.d.dtype != RAD_BF16) continue;      /* plain ones only */
                if (w.name.compare(w.name.size() - 7, 7, ".weight") != 0) continue;
                CHECK(w.span_set);
                CHECK_EQ(w.span_lo, p_lo[r]);
                CHECK_EQ(w.span_hi, p_hi[r]);
                ++seen;
            }
            /* Both projections of both protected experts. */
            CHECK_EQ(seen, 4);
            /* The gate/up GEMM's N is twice this rank's share (stacked pair) and the down GEMM's
             * K is the share. */
            int gu_ok = 0, dn_ok = 0;
            for (const RecOp& o : bp.ops) {
                if (o.op != "moe_gemm") continue;
                if (pint(&o, "N") == 2 * wp && pint(&o, "n_expert") == 2) ++gu_ok;
                if (pint(&o, "K") == wp && pint(&o, "n_expert") == 2) ++dn_ok;
            }
            CHECK_EQ(gu_ok, 1);
            CHECK_EQ(dn_ok, 1);
        }
    }
}

/* ==================================================================== media */
namespace {

/* The fixture above plus what a Qwen3.8 container adds for pictures: the text config's
 * interleaved M-RoPE and a vision tower cut to two blocks at the real widths, enough to see a
 * block repeat. */
const char* k_vl_keys[] = {
    "qwen35.full_attention_interval",
    "qwen35.rope.dimension_count",
    "qwen35.ssm.state_size",
    "qwen35.ssm.group_count",
    "qwen35.ssm.time_step_rank",
    "qwen35.ssm.inner_size",
    "qwen35.ssm.conv_kernel",
    "rope_parameters.mrope_section",
    "rope_parameters.mrope_interleaved",
    "vision_config.depth",
    "vision_config.hidden_size",
    "vision_config.num_heads",
    "vision_config.intermediate_size",
    "vision_config.patch_size",
    "vision_config.temporal_patch_size",
    "vision_config.in_channels",
    "vision_config.spatial_merge_size",
    "vision_config.out_hidden_size",
    "vision_config.num_position_embeddings",
    "vision_config.deepstack_visual_indexes",
    "vision_config.hidden_act",
};
const char* k_vl_vals[] = { "4", "64", "128", "16", "48", "6144", "4",
                            "11 11 10", "1",
                            "2", "1152", "16", "4304", "16", "2", "3", "2", "5120", "2304", "",
                            "gelu_pytorch_tanh" };

RadModelMeta qwen35_vl_meta() {
    RadModelMeta m = qwen35_meta();
    m.n_kv   = (int)(sizeof(k_vl_keys) / sizeof(k_vl_keys[0]));
    m.kv_key = k_vl_keys;
    m.kv_val = k_vl_vals;
    return m;
}

RadBuildCtx vl_ctx(int64_t patches) {
    RadBuildCtx c = build_ctx();
    c.max_enc_patches = patches;
    return c;
}

const RecOp* issued_op(const RadBuilder& b, const RadCtx& c, const std::string& name, int nth = 0) {
    for (const auto& i : c.issues) {
        const RecOp* o = b.op_of(i.op);
        if (o && o->op == name && nth-- == 0) return o;
    }
    return nullptr;
}

}  /* namespace */

/* Three ranks over two KV heads: the attention world is 2 (rad_arch.h), so rank 2 computes no
 * attention (a `fill` of its output wire and a zero KV group). The delta net's 16 K heads go 5, 5,
 * 6 with the V heads at the same multiple, the extra head on the rank without attention, declared
 * as container spans with no padding. */
TEST(flashnext_tp3_zeroes_the_third_ranks_attention_and_splits_gdn_heads_unevenly) {
    RadModelMeta meta = qwen4exp_meta();
    const int      world     = 3;
    const int64_t  n_head    = meta.n_head;       /* 24 */
    const int64_t  n_head_kv = meta.n_head_kv;    /* 2: does not divide 3 */
    const int64_t  head_dim  = meta.head_dim;     /* 256 */
    const int64_t  nk = atoll(rad_meta_gets(&meta, "linear_num_key_heads", "0"));     /* 16 */
    const int64_t  nv = atoll(rad_meta_gets(&meta, "linear_num_value_heads", "0"));   /* 48 */
    const int64_t  hk = atoll(rad_meta_gets(&meta, "linear_key_head_dim", "0"));      /* 128 */
    const int64_t  hv = atoll(rad_meta_gets(&meta, "linear_value_head_dim", "0"));    /* 128 */
    REQUIRE(n_head_kv < world && world % n_head_kv != 0);
    REQUIRE(nk % world != 0);
    const int attn_world = (int)(n_head_kv * (world / n_head_kv));   /* 2 */

    const int lfull = 3;
    const std::string kq = "blk." + std::to_string(lfull) + ".attn_k.weight";
    const std::string kv = "blk." + std::to_string(lfull) + ".attn_v.weight";
    const std::string qg = "blk." + std::to_string(lfull) + ".attn_qg.weight";
    const std::string oo = "blk." + std::to_string(lfull) + ".attn_output.weight";

    RadBuilder b[world];
    RadBuildCtx  c[world];
    for (int r = 0; r < world; ++r) {
        c[r] = build_ctx(r, world);
        c[r].max_tok  = 2048;
        c[r].max_seqs = 8;
        c[r].max_spec = 3;
        c[r].max_ctx  = 200000;
        REQUIRE_EQ(qwen4exp_fp8::declare(&b[r], &meta, &c[r]), RAD_OK);
    }

    /* Every rank declares the same KV groups in the same order, since the scheduler indexes groups
     * by position and one block table serves all ranks. Ops may differ per rank (issue walks each
     * rank's own program), but the attention ranks declare the same ops. */
    for (int r = 1; r < world; ++r) {
        REQUIRE_EQ(b[r].kv_groups.size(), b[0].kv_groups.size());
        for (size_t g = 0; g < b[0].kv_groups.size(); ++g) {
            CHECK_EQ(b[r].kv_groups[g].name, b[0].kv_groups[g].name);
            CHECK_EQ(b[r].kv_groups[g].d.kind, b[0].kv_groups[g].d.kind);
        }
        if (r < attn_world) {
            REQUIRE_EQ(b[r].ops.size(), b[0].ops.size());
            for (size_t i = 0; i < b[0].ops.size(); ++i) CHECK_EQ(b[r].ops[i].op, b[0].ops[i].op);
        }
    }

    std::vector<std::pair<int64_t, int64_t>> k_span((size_t)world);   /* each rank's K heads [lo, hi) */
    for (int r = 0; r < world; ++r) {
        const bool zero = r >= attn_world;
        CHECK_EQ(b[r].kv_groups[0].d.n_head_kv, 1);
        /* The attention-zero rank has no attention op or projection weight, fills its output
         * wire, and carves no cache for the attention group. */
        if (zero) {
            CHECK(find_op(b[r], "attn_paged") == nullptr);
            CHECK(find_op(b[r], "kv_store") == nullptr);
            CHECK(find_op(b[r], "fill") != nullptr);
            CHECK(find_w(b[r], kq) == nullptr);
            CHECK(find_w(b[r], qg) == nullptr);
            CHECK(find_w(b[r], oo) == nullptr);
            CHECK(b[r].kv_groups[0].zero);
            /* It still joins the all-reduce and runs the indexer. */
            CHECK(find_op(b[r], "qsa_select") != nullptr);
        } else {
            CHECK(!b[r].kv_groups[0].zero);
            CHECK(find_op(b[r], "fill") == nullptr);
        }
        /* (1) Each attention rank has the two-rank geometry: 12 heads, one KV head, gqa 12. */
        const RecOp* at = find_op(b[r], "attn_paged");
        if (!zero) {
            REQUIRE(at != nullptr);
            CHECK_EQ(pint(at, "n_head"), n_head / attn_world);
            CHECK_EQ(pint(at, "gqa"), n_head / attn_world);
        }
        /* (2) The projections: the span of this rank's heads in the container. */
        for (const std::string& wn : {kq, kv}) {
            if (zero) break;
            const RecWeight* w = find_w(b[r], wn);
            REQUIRE(w != nullptr);
            CHECK_EQ(w->d.shape[0], head_dim);
            CHECK(w->span_set);
            const int ar = zero ? attn_world - 1 : r;
            CHECK_EQ(w->span_lo, (int64_t)ar * head_dim);
            CHECK_EQ(w->span_hi, w->span_lo + head_dim);
        }
        if (!zero) {
            const RecWeight* w = find_w(b[r], qg);
            REQUIRE(w != nullptr);
            const int ar = zero ? attn_world - 1 : r;
            const int64_t qg_rows = 2 * (n_head / attn_world) * head_dim;
            CHECK_EQ(w->d.shape[0], qg_rows);
            CHECK(w->span_set);
            CHECK_EQ(w->span_lo, (int64_t)ar * qg_rows);
            const RecWeight* o = find_w(b[r], oo);
            REQUIRE(o != nullptr);
            CHECK_EQ(o->d.shard, RAD_SHARD_COL);
            CHECK(o->span_set);
            CHECK_EQ(o->span_lo, (int64_t)ar * (n_head / attn_world) * head_dim);
        }
        /* (3) The delta net: 5, 5, 6 K heads and 15, 15, 18 V heads on every rank, as per-part
         * spans of [q|k|v|z] and of the conv channels, and a single span of A_log. */
        const int64_t base = nk / world, rem = nk % world;
        /* The extra head goes to the rank without attention first (rad_arch.h remainder_place):
         * rank 2 takes 6, ranks 0 and 1 take 5. */
        const int64_t pl   = r >= attn_world ? r - attn_world : (world - attn_world) + r % attn_world;
        const int64_t my_k = base + (pl < rem ? 1 : 0);
        const int64_t k0   = pl * base + (pl < rem ? pl : rem);
        const int64_t my_v = (nv / nk) * my_k, v0 = (nv / nk) * k0;
        const RecWeight* in = find_w(b[r], "blk.0.ssm_inz.weight");
        REQUIRE(in != nullptr);
        REQUIRE_EQ(in->d.n_row_parts, 4);
        CHECK_EQ(in->d.row_parts[0], my_k * hk);
        CHECK_EQ(in->d.row_parts[2], my_v * hv);
        REQUIRE_EQ(in->n_part_spans, 4);
        CHECK_EQ(in->part_lo[0], k0 * hk);
        CHECK_EQ(in->part_lo[1], k0 * hk);
        CHECK_EQ(in->part_lo[2], v0 * hv);
        CHECK_EQ(in->part_lo[3], v0 * hv);
        CHECK_EQ(in->part_total[0], nk * hk);
        CHECK_EQ(in->part_total[2], nv * hv);
        k_span[(size_t)r] = { in->part_lo[0] / hk, in->part_hi[0] / hk };
        const RecWeight* cv = find_w(b[r], "blk.0.ssm_conv1d.weight");
        REQUIRE(cv != nullptr);
        REQUIRE_EQ(cv->n_part_spans, 3);
        CHECK_EQ(cv->part_lo[2], v0 * hv);
        CHECK_EQ(cv->part_hi[2], (v0 + my_v) * hv);
        const RecWeight* al = find_w(b[r], "blk.0.ssm_a_log");
        REQUIRE(al != nullptr);
        CHECK_EQ(al->d.shape[0], my_v);
        CHECK(al->span_set);
        CHECK_EQ(al->span_lo, v0);
        CHECK_EQ(al->span_hi, v0 + my_v);
        const RecWeight* ow = find_w(b[r], "blk.0.ssm_out.weight");
        REQUIRE(ow != nullptr);
        CHECK_EQ(ow->d.shard, RAD_SHARD_COL);
        CHECK(ow->span_set);
        CHECK_EQ(ow->span_lo, v0 * hv);
        CHECK_EQ(ow->span_hi, (v0 + my_v) * hv);
        /* The GDN state group holds this rank's V heads. */
        bool seen = false;
        for (const auto& g : b[r].kv_groups)
            if (g.name == "kv_gdn_state") { seen = true; CHECK_EQ(g.d.n_head_kv, (int)my_v); }
        CHECK(seen);
    }
    /* The three ranks' K head spans cover the container's 16 heads exactly once. */
    {
        std::vector<int> owner((size_t)nk, -1);
        for (int r = 0; r < world; ++r)
            for (int64_t h = k_span[(size_t)r].first; h < k_span[(size_t)r].second; ++h) {
                REQUIRE(h >= 0 && h < nk);
                CHECK_EQ(owner[(size_t)h], -1);
                owner[(size_t)h] = r;
            }
        for (int64_t h = 0; h < nk; ++h) CHECK(owner[(size_t)h] >= 0);
    }
}

TEST(a_vision_container_declares_the_tower_when_the_engine_asks_for_it) {
    /* With no encoder budget the tower is not declared, whatever the container carries. */
    {
        RadBuilder b;
        RadModelMeta meta = qwen35_vl_meta();
        RadBuildCtx  ctx  = vl_ctx(0);
        CHECK_OK(qwen35_bf16::declare(&b, &meta, &ctx));
        CHECK(b.encoder_name.empty());
        CHECK(find_w(b, "v.patch.weight") == nullptr);
        CHECK_EQ(count_op(b, "scatter_rows"), 0);
    }
    RadBuilder b;
    RadModelMeta meta = qwen35_vl_meta();
    RadBuildCtx  ctx  = vl_ctx(1024);
    CHECK_OK(qwen35_bf16::declare(&b, &meta, &ctx));

    CHECK_EQ(b.encoder_name, std::string("vision"));
    CHECK_EQ(b.encoder.modalities, (uint32_t)(RAD_MM_IMAGE | RAD_MM_VIDEO));
    CHECK_EQ(b.encoder.patch_dim, 3 * 2 * 16 * 16);
    CHECK_EQ(b.encoder.merge, 4);
    CHECK_EQ(b.encoder.max_patches, 1024);
    CHECK_EQ(b.encoder.n_embd, 5120);
    const RecBuf* out = find_b(b, "v.out");
    REQUIRE(out != nullptr);
    CHECK_EQ(out->d.shape[0], 256);
    CHECK_EQ(out->d.shape[1], 5120);

    /* 3 stem + 12 per block + 6 merger, each mapped from the checkpoint's model.visual.*. */
    int nv = 0;
    for (const auto& w : b.weights)
        if (w.name.rfind("v.", 0) == 0) {
            ++nv;
            CHECK(find_map(b, w.name) != nullptr);
            CHECK_EQ(w.d.shard, (int)RAD_SHARD_NONE);
        }
    CHECK_EQ(nv, 3 + 12 * 2 + 6);
    const RecMap* qkv = find_map(b, "v.blk.1.qkv.weight");
    REQUIRE(qkv != nullptr);
    REQUIRE_EQ(qkv->src.size(), (size_t)1);
    CHECK_EQ(qkv->src[0], std::string("model.visual.blocks.1.attn.qkv.weight"));

    /* The tower's rotary is 2-D, half of the 72-wide head per axis. */
    int axial = 0;
    for (const auto& o : b.ops)
        if (o.op == "rope" && pstr(&o, "mode") == "axial") {
            ++axial;
            CHECK_EQ(pstr(&o, "sections"), std::string("18 18"));
            CHECK_EQ(pint(&o, "head_dim"), 72);
        }
    CHECK_EQ(axial, 2);
    /* The language model's is the interleaved M-RoPE with the checkpoint's sections. */
    int im = 0;
    for (const auto& o : b.ops)
        if (o.op == "rope" && pstr(&o, "mode") == "imrope") {
            ++im;
            CHECK_EQ(pstr(&o, "sections"), std::string("11 11 10"));
            CHECK_EQ(pint(&o, "rotary_dim"), 64);
        }
    CHECK_EQ(im, 4);
    CHECK_EQ(count_op(b, "scatter_rows"), 1);

    /* A sizing declare sizes the tower without declaring it to the core. */
    RadBuilder bp;
    RadBuildCtx cp = ctx;
    cp.shape_probe = 1;
    CHECK_OK(qwen35_bf16::declare(&bp, &meta, &cp));
    CHECK(bp.encoder_name.empty());
    CHECK(find_w(bp, "v.patch.weight") != nullptr);
}

TEST(an_encoder_pass_issues_the_tower_and_nothing_else) {
    RadBuilder b;
    RadModelMeta meta = qwen35_vl_meta();
    RadBuildCtx  ctx  = vl_ctx(1024);
    CHECK_OK(qwen35_bf16::declare(&b, &meta, &ctx));

    /* Two segments of 8 x 8 patches: two pictures or two temporal groups of one video. */
    static uint16_t pix[128 * 1536];
    static int32_t  coord[4 * 128];
    static const int32_t cu[] = { 0, 64, 128 };
    RadBatch batch{};
    batch.enc         = 1;
    batch.enc_n_patch = 128;
    batch.enc_pixels  = pix;
    batch.enc_coord   = coord;
    batch.enc_n_seg   = 2;
    batch.enc_cu      = cu;
    batch.enc_max_seg = 64;
    RadCtx c{ .b = &b, .batch = &batch };
    qwen35_bf16::step(&c, &batch);
    CHECK_LINT(b, &c);
    CHECK(c.step_fail.empty());

    std::vector<std::string> want = { "gemm_nt_bias", "grid_embed" };
    for (int l = 0; l < 2; ++l)
        for (const char* s : { "layernorm", "gemm_nt_bias", "rope", "attn_dense", "gemm_nt_bias",
                               "layernorm", "gemm_nt_bias", "gemm_nt_bias" })
            want.push_back(s);
    for (const char* s : { "layernorm", "gemm_nt_bias", "gemm_nt_bias" }) want.push_back(s);
    CHECK_EQ(join(issued_ops(b, c)), join(want));

    /* The merger runs over merged rows, a quarter of the patches. */
    const RecIssue* last = &c.issues.back();
    CHECK_EQ(last->n, 32);
    /* The attention reads the segment boundaries, and q, k, v as column slices. */
    const RecIssue* at = issue_of(b, c, "attn_dense");
    REQUIRE(at != nullptr);
    REQUIRE_EQ(at->opd.size(), (size_t)5);
    CHECK_EQ(at->opd[0].cols, 1152);
    CHECK_EQ(at->opd[1].offset, 1152);
    CHECK_EQ(at->opd[2].offset, 2304);
    CHECK(at->opd[3].raw == cu);
    CHECK_EQ(at->opd[3].rows, 3);
    /* The rotary reads the row and column planes; the grid embedding all four. */
    const RecIssue* ro = issue_of(b, c, "rope");
    REQUIRE(ro != nullptr);
    CHECK(ro->opd[1].raw == coord);
    CHECK_EQ(ro->opd[1].rows, 2);
    CHECK_EQ(ro->opd[1].cols, 128);
    const RecIssue* ge = issue_of(b, c, "grid_embed");
    REQUIRE(ge != nullptr);
    CHECK_EQ(ge->opd[2].rows, 4);

    /* A pass larger than the declared tower fails the step rather than overrunning. */
    RadBatch big = batch;
    big.enc_n_patch = 2048;
    RadCtx c2{ .b = &b, .batch = &big };
    qwen35_bf16::step(&c2, &big);
    CHECK(!c2.step_fail.empty());
    CHECK(c2.issues.empty());
}

TEST(a_step_with_pictures_scatters_their_rows_and_rotates_by_three_components) {
    RadBuilder b;
    RadModelMeta meta = qwen35_vl_meta();
    RadBuildCtx  ctx  = vl_ctx(1024);
    CHECK_OK(qwen35_bf16::declare(&b, &meta, &ctx));

    /* A prefill chunk whose tokens 4..11 are one picture's rows. */
    static int32_t rope[3 * 64];
    static const int32_t rows[] = { 4, 5, 6, 7, 8, 9, 10, 11 };
    static uint16_t embd[8 * 5120];
    RadBatch batch = prefill_batch();
    batch.rope_pos   = rope;
    batch.rope_mixed = 1;
    batch.n_mm_rows  = 8;
    batch.mm_rows    = rows;
    batch.mm_embd    = embd;
    RadCtx c{ .b = &b, .batch = &batch };
    qwen35_bf16::step(&c, &batch);
    CHECK_LINT(b, &c);
    CHECK(c.step_fail.empty());

    const std::vector<std::string> ops = issued_ops(b, c);
    REQUIRE(ops.size() > 2);
    CHECK_EQ(ops[0], std::string("embed_lookup"));
    CHECK_EQ(ops[1], std::string("scatter_rows"));
    const RecIssue* sc = issue_of(b, c, "scatter_rows");
    REQUIRE(sc != nullptr);
    CHECK_EQ(sc->n, 8);
    CHECK(sc->opd[0].raw == embd);
    CHECK_EQ(sc->opd[0].rows, 8);
    CHECK_EQ(sc->opd[0].cols, 5120);
    CHECK(sc->opd[1].raw == rows);
    CHECK_EQ(sc->opd[2].rows, 64);

    /* Every language-model rotary takes the [3, T] planes. */
    int n = 0;
    for (const auto& i : c.issues) {
        const RecOp* o = b.op_of(i.op);
        if (!o || o->op != "rope" || pstr(o, "mode") != "imrope") continue;
        ++n;
        CHECK(i.opd[1].raw == rope);
        CHECK_EQ(i.opd[1].rows, 3);
        CHECK_EQ(i.opd[1].cols, 64);
    }
    CHECK_EQ(n, 4);

    /* A text-only step on the same program: no scatter, one position per token. */
    static const int32_t pos[] = { 90, 91, 92, 93 };
    RadBatch text = decode_batch();
    text.positions = pos;
    RadCtx ct{ .b = &b, .batch = &text };
    qwen35_bf16::step(&ct, &text);
    CHECK_LINT(b, &ct);
    CHECK(ct.step_fail.empty());
    CHECK(issued_op(b, ct, "scatter_rows") == nullptr);
    for (const auto& i : ct.issues) {
        const RecOp* o = b.op_of(i.op);
        if (!o || o->op != "rope") continue;
        CHECK(i.opd[1].raw == pos);
        CHECK_EQ(i.opd[1].cols, 0);
    }
}

namespace {
/* The Flash-Next fixture with its vision tower and its interleaved M-RoPE. */
std::vector<const char*> q4vl_keys, q4vl_vals;
RadModelMeta qwen4exp_vl_meta() {
    RadModelMeta m = qwen4exp_meta();
    if (q4vl_keys.empty()) {
        q4vl_keys.assign(m.kv_key, m.kv_key + m.n_kv);
        q4vl_vals.assign(m.kv_val, m.kv_val + m.n_kv);
        for (int i = 7; i < (int)(sizeof(k_vl_keys) / sizeof(k_vl_keys[0])); ++i) {
            q4vl_keys.push_back(k_vl_keys[i]);
            /* Flash-Next's tower emits rows at its width 2560, not the 27B's 5120. */
            q4vl_vals.push_back(std::strcmp(k_vl_keys[i], "vision_config.out_hidden_size") ? k_vl_vals[i]
                                                                                           : "2560");
        }
    }
    m.n_kv   = (int)q4vl_keys.size();
    m.kv_key = q4vl_keys.data();
    m.kv_val = q4vl_vals.data();
    return m;
}
}  /* namespace */

TEST(a_sizing_declare_with_a_vision_tower_is_the_same_graph) {
    RadModelMeta meta = qwen4exp_vl_meta();
    /* A serving configuration (fp8 cache, lossy wire, three MTP rounds) at levels below a
     * 2048-token chunk. */
    for (int world : { 1, 2 }) for (int lossy : { 0, 1 }) for (int64_t R : { 256, 1024 }) {
        for (int rank = 0; rank < world; ++rank) {
            RadBuildCtx c = build_ctx(rank, world);
            c.max_tok  = 2048;
            c.max_seqs = 8;
            c.max_spec = 3;
            c.max_ctx  = 200000;
            c.max_enc_patches = 16384;
            c.kv_dtype = RAD_F8E4M3;
            c.tp_wire_lossy = lossy;
            c.tp_wire_min_bytes = 64 * 1024;
            RadBuilder full;
            REQUIRE_EQ(qwen4exp_fp8::declare(&full, &meta, &c), RAD_OK);
            CHECK_EQ(full.encoder_name, std::string("vision"));
            RadBuildCtx p = c;
            p.max_tok = R;
            p.shape_probe = 1;
            RadBuilder small;
            REQUIRE_EQ(qwen4exp_fp8::declare(&small, &meta, &p), RAD_OK);
            CHECK(small.encoder_name.empty());
            size_t first = 0;
            while (first < full.ops.size() && first < small.ops.size() &&
                   full.ops[first].op == small.ops[first].op)
                ++first;
            if (first < full.ops.size() || first < small.ops.size())
                fprintf(stderr, "    world %d rank %d lossy %d R %lld: %zu ops vs %zu, first "
                                "difference at %zu ('%s' vs '%s')\n", world, rank, lossy,
                        (long long)R, full.ops.size(), small.ops.size(),
                        first, first < full.ops.size() ? full.ops[first].op.c_str() : "-",
                        first < small.ops.size() ? small.ops[first].op.c_str() : "-");
            REQUIRE_EQ(small.ops.size(), full.ops.size());
            CHECK_EQ(first, full.ops.size());
            /* Every fixed parameter matches the real declare's, the tower's included: a level runs
             * the real declare's kernels, so only ranged row counts may differ. */
            int fixed_differ = 0;
            for (size_t i = 0; i < full.ops.size(); ++i) {
                REQUIRE_EQ(small.ops[i].p.size(), full.ops[i].p.size());
                for (size_t k = 0; k < full.ops[i].p.size(); ++k) {
                    const RecParam& a = full.ops[i].p[k];
                    const RecParam& q = small.ops[i].p[k];
                    if (a.kind == RAD_P_RANGE) continue;
                    const bool cap = (full.ops[i].op == "qsa_work" && a.key == "work") ||
                                     (full.ops[i].op == "attn_paged_gate_quant" &&
                                      a.key == "max_seqs");
                    if (cap && q.ival <= a.ival) continue;
                    if (a.ival != q.ival || a.sval != q.sval || a.dval != q.dval) {
                        fprintf(stderr, "    op %zu '%s' param '%s': %lld real, %lld at %lld\n", i,
                                full.ops[i].op.c_str(), a.key.c_str(), a.ival, q.ival,
                                (long long)R);
                        ++fixed_differ;
                    }
                }
            }
            CHECK_EQ(fixed_differ, 0);
            /* A level shrinks only a buffer's rows; other extents stay the real declare's. */
            REQUIRE_EQ(small.bufs.size(), full.bufs.size());
            for (size_t i = 0; i < full.bufs.size(); ++i) {
                const RadBufDecl& f = full.bufs[i].d;
                const RadBufDecl& q = small.bufs[i].d;
                CHECK_EQ(q.rank, f.rank);
                for (uint32_t d = 1; d < f.rank && d < q.rank; ++d) {
                    if (q.shape[d] != f.shape[d])
                        fprintf(stderr, "    '%s' extent %u: %lld real, %lld at %lld\n",
                                full.bufs[i].name.c_str(), d, (long long)f.shape[d],
                                (long long)q.shape[d], (long long)R);
                    CHECK_EQ(q.shape[d], f.shape[d]);
                }
                CHECK(q.shape[0] <= f.shape[0]);
            }
        }
    }
}

/* CalibExperts stores each expert's Gram as a packed upper triangle; a packing slip could move
 * entries between experts or transpose them while every result stays k x k and symmetric. Two
 * passes of distinct symmetric Grams go in, and each expert must come back as the sum of its own
 * two, entry for entry, at an awkward width. */
TEST(the_per_expert_tap_keeps_each_experts_gram_whole) {
    const int64_t ne = 5, k = 7;
    rad::arch::CalibExperts ce;
    ce.init(ne, k);
    std::vector<float> want((size_t)(ne * k * k), 0.0f);
    for (int pass = 0; pass < 2; ++pass) {
        std::vector<float> full((size_t)(ne * k * k));
        for (int64_t e = 0; e < ne; ++e)
            for (int64_t i = 0; i < k; ++i)
                for (int64_t j = 0; j < k; ++j) {
                    const int64_t lo = std::min(i, j), hi = std::max(i, j);
                    const float v = (float)(1000 * e + 31 * lo + hi + 7 * pass);
                    full[(size_t)((e * k + i) * k + j)] = v;
                    want[(size_t)((e * k + i) * k + j)] += v;
                }
        ce.add(full.data());
    }
    std::vector<float> got((size_t)(k * k));
    int bad = 0;
    for (int64_t e = 0; e < ne; ++e) {
        ce.unpack(e, got.data());
        for (int64_t x = 0; x < k * k; ++x) bad += got[(size_t)x] != want[(size_t)(e * k * k + x)];
    }
    CHECK_EQ(bad, 0);
}

/* ==================================================================== LFM2 */
namespace {

/* d1-3B's graph cut to four layers: conv, conv, attention, conv, an irregular schedule the plugin
 * must read, not derive. A VL checkpoint (it has a text_config) with a tied head. */
const char* k_lfm2_keys[] = { "text_config.num_hidden_layers", "layer_types", "conv_L_cache",
                              "tie_word_embeddings" };
const char* k_lfm2_vals[] = { "4", "conv conv full_attention conv", "3", "true" };

RadModelMeta lfm2_meta(int n_kv = 4) {
    RadModelMeta m{};
    m.arch_id = "lfm2"; m.name = "test-lfm2"; m.quant = "";
    m.n_layers = 4; m.n_embd = 64; m.n_head = 4; m.n_head_kv = 1; m.head_dim = 16;
    m.n_ff = 128; m.n_vocab = 512; m.n_ctx_train = 32768;
    m.rms_eps = 1e-5f; m.rope_theta = 1e6f; m.rope_scale = 1.0f;
    m.n_kv = n_kv; m.kv_key = k_lfm2_keys; m.kv_val = k_lfm2_vals;
    return m;
}

std::vector<std::string> lfm2_layer_ops(bool attention) {
    std::vector<std::string> v = { "rmsnorm" };
    if (attention) {
        for (const char* s : { "gemm_nt", "gemm_nt", "gemm_nt", "rmsnorm_rows", "rmsnorm_rows",
                               "rope_row", "rope_row", "attn_paged", "kv_store", "gemm_nt" })
            v.push_back(s);
    } else {
        for (const char* s : { "gemm_nt", "mul", "causal_conv1d", "mul", "gemm_nt" })
            v.push_back(s);
    }
    v.push_back("add");
    append(v, mlp_ops(false));
    return v;
}

}  /* namespace */

TEST(lfm2_declares_the_checkpoints_own_schedule) {
    RadBuilder b;
    RadModelMeta meta = lfm2_meta();
    RadBuildCtx ctx = build_ctx();
    CHECK_OK(lfm2_bf16::declare(&b, &meta, &ctx));

    std::vector<std::string> want = { "embed_lookup" };
    for (bool att : { false, false, true, false }) append(want, lfm2_layer_ops(att));
    for (const char* s : { "gather_rows", "rmsnorm", "logits_gemm" }) want.push_back(s);
    CHECK_EQ(join(op_names(b)), join(want));

    /* Two state groups: paged KV bound to the attention layer, and a conv window (n_embd channels,
     * the checkpoint's width) bound to the other three. */
    REQUIRE(b.kv_groups.size() == 2);
    CHECK_EQ(b.kv_groups[0].d.kind, (int)RAD_KV_FULL);
    CHECK_EQ(b.kv_groups[1].d.kind, (int)RAD_KV_CONV);
    CHECK_EQ(b.kv_groups[1].d.conv_width, (int64_t)3);
    CHECK_EQ(b.kv_groups[1].d.n_head_kv * b.kv_groups[1].d.head_dim, (int64_t)64);
    REQUIRE(b.binds.size() == 4);
    for (const auto& bd : b.binds)
        CHECK_EQ(bd.second, bd.first == 2 ? (rad_kvgroup)1 : (rad_kvgroup)2);

    /* A plain RMSNorm at the checkpoint's epsilon, NeoX over the whole head; the head norms and
     * rope ask for the rows forms (their prefill row counts are what those forms are for). */
    const RecOp* norm = find_op(b, "rmsnorm");
    CHECK_NEAR(pflt(norm, "eps"), 1e-5, 1e-9);
    CHECK_EQ(param(norm, "wadd") ? pflt(norm, "wadd") : 0.0, 0.0);
    REQUIRE(find_op(b, "rmsnorm_rows") != nullptr);
    CHECK_EQ(pstr(find_op(b, "rope_row"), "mode"), "neox");
    CHECK_EQ(pint(find_op(b, "rope_row"), "rotary_dim"), 16);
    CHECK_EQ(pint(find_op(b, "attn_paged"), "gqa"), 4);
    CHECK_EQ(pint(find_op(b, "causal_conv1d"), "width"), 3);

    /* The VL checkpoint's names, and a tied head read from the embedding when no lm_head
     * exists. */
    const RecMap* in = find_map(b, "blk.0.conv_in.weight");
    REQUIRE(in != nullptr);
    CHECK_EQ(in->src[0], "model.language_model.layers.0.conv.in_proj.weight");
    const RecMap* head = find_map(b, "output.weight");
    REQUIRE(head != nullptr && head->src.size() == 2);
    CHECK_EQ(head->src[0], "lm_head.weight");
    CHECK_EQ(head->src[1], "model.language_model.embed_tokens.weight");
}

TEST(lfm2_text_checkpoint_keeps_its_names_under_model) {
    /* No text_config: a text-only LFM2, with layers under `model.` */
    static const char* keys[] = { "layer_types", "conv_L_cache" };
    static const char* vals[] = { "conv conv full_attention conv", "3" };
    RadBuilder b;
    RadModelMeta meta = lfm2_meta();
    meta.n_kv = 2; meta.kv_key = keys; meta.kv_val = vals;
    RadBuildCtx ctx = build_ctx();
    CHECK_OK(lfm2_bf16::declare(&b, &meta, &ctx));
    const RecMap* q = find_map(b, "blk.2.attn_q.weight");
    REQUIRE(q != nullptr);
    CHECK_EQ(q->src[0], "model.layers.2.self_attn.q_proj.weight");
}

TEST(lfm2_refuses_what_it_does_not_serve) {
    {
        RadBuilder b;
        RadModelMeta meta = lfm2_meta(1);   /* no layer_types */
        RadBuildCtx ctx = build_ctx();
        CHECK(lfm2_bf16::declare(&b, &meta, &ctx) < 0);
    }
    {
        RadBuilder b;
        RadModelMeta meta = lfm2_meta();
        RadBuildCtx ctx = build_ctx(0, 2);
        CHECK_EQ(lfm2_bf16::declare(&b, &meta, &ctx), RAD_E_UNSUPPORTED);
    }
    {
        static const char* keys[] = { "layer_types", "conv_L_cache" };
        static const char* vals[] = { "conv sliding_attention conv conv", "3" };
        RadBuilder b;
        RadModelMeta meta = lfm2_meta();
        meta.n_kv = 2; meta.kv_key = keys; meta.kv_val = vals;
        RadBuildCtx ctx = build_ctx();
        CHECK_EQ(lfm2_bf16::declare(&b, &meta, &ctx), RAD_E_UNSUPPORTED);
    }
}

TEST(lfm2_issues_the_convolution_once_per_half_of_a_mixed_step) {
    RadBuilder b;
    RadModelMeta meta = lfm2_meta();
    RadBuildCtx ctx = build_ctx();
    CHECK_OK(lfm2_bf16::declare(&b, &meta, &ctx));

    /* Two decode rows (a verify of 3 and a plain decode) and one prefill chunk of 5. */
    static const int32_t tok[9]  = { 1, 2, 3, 4, 5, 6, 7, 8, 9 };
    static const int32_t pos[9]  = { 40, 41, 42, 30, 0, 1, 2, 3, 4 };
    static const int32_t cu[4]   = { 0, 3, 4, 9 };
    static const int32_t ctxl[3] = { 40, 30, 0 };
    static const int32_t nacc[3] = { 2, 1, 1 };
    static const int32_t out[3]  = { 2, 3, 8 };
    static int32_t cv_idx[3] = { 4, 5, 6 };
    RadKVGroupBatch kv[2]{};
    kv[0].group = lfm2_bf16::g_model[0].kv_attn;
    kv[1].group = lfm2_bf16::g_model[0].kv_conv; kv[1].state_index = cv_idx;
    RadBatch mixed{};
    mixed.phase = RAD_PHASE_MIXED;
    mixed.n_tok = 9; mixed.n_seq = 3; mixed.max_q_len = 5;
    mixed.n_seq_decode = 2; mixed.n_tok_decode = 4;
    mixed.token_ids = tok; mixed.positions = pos; mixed.cu_seqlens = cu; mixed.ctx_lens = ctxl;
    mixed.num_accepted = nacc; mixed.n_out = 3; mixed.out_ids = out;
    mixed.n_kv_groups = 2; mixed.kv = kv;

    RadCtx c{ .b = &b, .batch = &mixed };
    lfm2_bf16::step(&c, &mixed);
    CHECK_LINT(b, &c);
    CHECK(c.step_fail.empty());

    int convs = 0;
    for (const auto& i : c.issues) {
        const RecOp* o = b.op_of(i.op);
        if (!o) continue;
        if (o->op == "mul" && i.opd.size() == 3 && i.opd[0].cols > 0) {
            /* conv(B * x): the B and x thirds of the [B | C | x] row as column slices. */
            if (i.opd[1].cols > 0) {
                CHECK_EQ(i.opd[0].offset, (int64_t)0);
                CHECK_EQ(i.opd[1].offset, (int64_t)128);
            } else {
                CHECK_EQ(i.opd[0].offset, (int64_t)64);    /* C * conv(...) */
            }
            CHECK_EQ(i.opd[0].cols, (int64_t)64);
        }
        if (o->op != "causal_conv1d") continue;
        REQUIRE(i.opd.size() == 8);
        if (convs++ % 2 == 0) {      /* the decode half */
            CHECK_EQ(i.n, (int64_t)4);
            CHECK_EQ(i.opd[0].rows, (int64_t)4);
            CHECK(i.opd[3].raw == (void*)cu);         CHECK_EQ(i.opd[3].rows, (int64_t)3);
            CHECK(i.opd[4].raw == (void*)cv_idx);
            CHECK(i.opd[6].raw == (void*)nacc);
        } else {                     /* prefill half: per-seq arrays past the decode seqs */
            CHECK_EQ(i.n, (int64_t)9);
            CHECK_EQ(i.opd[0].rows, (int64_t)9);
            CHECK(i.opd[3].raw == (void*)(cu + 2));   CHECK_EQ(i.opd[3].rows, (int64_t)2);
            CHECK(i.opd[4].raw == (void*)(cv_idx + 2));
            CHECK(i.opd[5].raw == (void*)(ctxl + 2));
            CHECK_EQ(i.opd[6].kind, (uint8_t)RAD_OPK_NONE);
        }
    }
    CHECK_EQ(convs, 6);   /* three conv layers, two halves each */
}

TEST(lfm2_fp8_fuses_the_conv_gate_into_the_quantiser) {
    /* A block-fp8 LFM2 whose linears are all whole 128-blocks: 128 hidden, 128 query/key/value,
     * 256 ffn. The convolution gate's multiply and the quantiser the out projection reads become
     * one op where gate_quant_fp8 is served; without it, the pair is unchanged. */
    RadModelMeta meta = lfm2_meta();
    meta.n_embd = 128; meta.n_head = 4; meta.n_head_kv = 4; meta.head_dim = 32;
    meta.n_ff = 256;
    const RadEncoding fp8 = rad_enc_affine(RAD_F8E4M3, RAD_BF16, 128, 128);
    auto encs = [&](RadBuilder& b) {
        for (const char* s : { "conv_in.", "conv_out.", "attn_q.", "attn_k.", "attn_v.",
                               "attn_output.", "ffn_gate_up.", "ffn_down." })
            b.encs.push_back({ s, fp8 });
    };

    /* A bf16 model keeps the plain mul: the candidate is a block-fp8 producer only. */
    {
        RadBuilder b;
        RadBuildCtx ctx = build_ctx();
        CHECK_OK(lfm2_bf16::declare(&b, &meta, &ctx));
        CHECK_EQ(count_op(b, "gate_quant_fp8"), 0);
    }

    for (int how = 0; how < 2; ++how) {
        RadBuilder b;
        encs(b);
        if (how == 0) b.undeclared.insert("gate_quant_fp8");
        else          b.refuse.insert("gate_quant_fp8");
        RadBuildCtx ctx = build_ctx();
        REQUIRE_EQ(lfm2_bf16::declare(&b, &meta, &ctx), RAD_OK);
        int resolved = 0;
        for (const auto& o : b.ops)
            if (o.op == "gate_quant_fp8" && o.resolved) ++resolved;
        CHECK_EQ(resolved, 0);
        CHECK_EQ(count_op(b, "quant_act_fp8"), 4);   /* three conv mixers + the attention output */
        CHECK_EQ(count_op(b, "mul"), 6);             /* gate_in and gate_out per conv layer */
    }

    RadBuilder b;
    encs(b);
    RadBuildCtx ctx = build_ctx();
    REQUIRE_EQ(lfm2_bf16::declare(&b, &meta, &ctx), RAD_OK);
    CHECK_EQ(count_op(b, "gate_quant_fp8"), 3);       /* the three convolution layers */
    CHECK_EQ(count_op(b, "quant_act_fp8"), 1);        /* only the attention output remains */
    CHECK_EQ(count_op(b, "mul"), 3);                  /* gate_in alone */
    const RecOp* gq = find_op(b, "gate_quant_fp8");
    REQUIRE(gq != nullptr);
    CHECK_EQ(pstr(gq, "act"), std::string("none"));
    CHECK_EQ(pint(gq, "n"), 128);
    CHECK_EQ((int)gq->reads.size(), 2);
    CHECK_EQ((int)gq->writes.size(), 2);               /* codes and scales; no bf16 product */

    /* Decode (one row) and a 32-row chunk: the fused op carries both, and its gate is the C
     * third of the [B|C|x] row while the value it scales is the convolution output. */
    auto buf_id = [&](const char* name) -> rad_buf {
        for (size_t j = 0; j < b.bufs.size(); ++j)
            if (b.bufs[j].name == name) return (rad_buf)(j + 1);
        return 0;
    };
    for (const auto& k : { kit(b, { 1 }, {}), kit(b, {}, { 32 }) }) {
        const auto v = run_passes(b, lfm2_bf16::step, { k.get() });
        CHECK_PASSES(b, v);
        const std::vector<std::string> ops = issued_ops(b, *v[0]);
        CHECK_EQ(count_issued(ops, "gate_quant_fp8"), 3);
        CHECK_EQ(count_issued(ops, "quant_act_fp8"), 1);
        int seen = 0;
        for (const RecIssue& i : v[0]->issues) {
            const RecOp* o = b.op_of(i.op);
            if (!o || o->op != "gate_quant_fp8" || seen++) continue;
            REQUIRE(i.opd.size() == 5);  /* Optional BF16 output still occupies its schema slot. */
            CHECK_EQ(i.opd[0].offset, (int64_t)128);   /* C in [B|C|x] */
            CHECK_EQ(i.opd[0].cols, (int64_t)128);
            CHECK_EQ(i.opd[1].handle, buf_id("conv_out"));
            CHECK_EQ(i.opd[2].handle, buf_id("conv_out.q"));
            CHECK_EQ(i.opd[3].handle, buf_id("conv_out.s"));
        }
        CHECK_EQ(seen, 3);
    }
}

/* ==================================================================== LFM2-VL's tower */
namespace {

/* lfm2_meta's text model with a SigLIP2 tower cut to two layers of 64 (four heads of 16), d1's
 * patch, position table and unshuffle, and a 96-wide projector. */
const char* k_lfm2vl_keys[] = { "text_config.num_hidden_layers", "layer_types", "conv_L_cache",
                                "tie_word_embeddings", "vision_config.model_type",
                                "vision_config.num_hidden_layers", "vision_config.hidden_size",
                                "vision_config.num_attention_heads", "vision_config.intermediate_size",
                                "vision_config.patch_size", "vision_config.num_patches",
                                "vision_config.hidden_act", "vision_config.vision_use_head",
                                "downsample_factor", "projector_hidden_size",
                                "projector_hidden_act", "projector_bias",
                                "projector_use_layernorm", "max_num_patches" };
const char* k_lfm2vl_vals[] = { "4", "conv conv full_attention conv", "3", "true",
                                "siglip2_vision_model", "2", "64", "4", "128", "16", "256",
                                "gelu_pytorch_tanh", "false", "2", "96", "gelu", "true", "false",
                                "1024" };
const char* k_lfm2vl_norm_vals[] = { "4", "conv conv full_attention conv", "3", "true",
                                     "siglip2_vision_model", "2", "64", "4", "128", "16", "256",
                                     "gelu_pytorch_tanh", "false", "2", "96", "gelu", "true", "true",
                                     "1024" };

RadModelMeta lfm2vl_meta(bool proj_norm = false) {
    RadModelMeta m = lfm2_meta();
    m.n_kv = (int)(sizeof(k_lfm2vl_keys) / sizeof(k_lfm2vl_keys[0]));
    m.kv_key = k_lfm2vl_keys;
    m.kv_val = proj_norm ? k_lfm2vl_norm_vals : k_lfm2vl_vals;
    return m;
}

}  /* namespace */

TEST(lfm2_vl_declares_the_siglip2_tower_and_its_projector) {
    {   /* No encoder budget: text only, whatever the container carries. */
        RadBuilder b;
        RadModelMeta meta = lfm2vl_meta();
        RadBuildCtx ctx = vl_ctx(0);
        CHECK_OK(lfm2_bf16::declare(&b, &meta, &ctx));
        CHECK(b.encoder_name.empty());
        CHECK_EQ(count_op(b, "scatter_rows"), 0);
    }
    RadBuilder b;
    RadModelMeta meta = lfm2vl_meta();
    RadBuildCtx ctx = vl_ctx(1024);
    CHECK_OK(lfm2_bf16::declare(&b, &meta, &ctx));
    CHECK_EQ(b.encoder_name, std::string("vision"));
    CHECK_EQ(b.encoder.modalities, (uint32_t)RAD_MM_IMAGE);
    CHECK_EQ(b.encoder.patch_dim, 3 * 16 * 16);
    CHECK_EQ(b.encoder.merge, 4);
    CHECK_EQ(b.encoder.max_patches, 1024);
    CHECK_EQ(b.encoder.n_embd, 64);
    CHECK_EQ(count_op(b, "scatter_rows"), 1);

    /* 3 stem + 12 per layer + 2 post-norm + 4 projector, each mapped from the checkpoint. */
    int nv = 0;
    for (const auto& w : b.weights)
        if (w.name.rfind("v.", 0) == 0) {
            ++nv;
            CHECK(find_map(b, w.name) != nullptr);
        }
    CHECK_EQ(nv, 3 + 2 * 12 + 2 + 4);
    /* q, k and v are concatenated at convert into one QKV weight and bias. */
    const RecMap* qkv = find_map(b, "v.blk.1.qkv.weight");
    REQUIRE(qkv != nullptr);
    REQUIRE_EQ(qkv->src.size(), (size_t)3);
    CHECK_EQ(qkv->src[0],
             std::string("model.vision_tower.vision_model.encoder.layers.1.self_attn.q_proj.weight"));
    CHECK_EQ(qkv->src[2],
             std::string("model.vision_tower.vision_model.encoder.layers.1.self_attn.v_proj.weight"));
    const RecMap* l1 = find_map(b, "v.proj.fc1.weight");
    REQUIRE(l1 != nullptr);
    CHECK_EQ(l1->src[0], std::string("model.multi_modal_projector.linear_1.weight"));
    /* The projector reads four patches as one row; it uses erf GELU, the tower tanh GELU. */
    const RecWeight* w1 = find_w(b, "v.proj.fc1.weight");
    REQUIRE(w1 != nullptr);
    CHECK_EQ(w1->d.shape[0], 96);
    CHECK_EQ(w1->d.shape[1], 4 * 64);
    int tanh = 0, erf = 0;
    for (const auto& o : b.ops)
        if (o.op == "gemm_nt_bias") {
            tanh += pstr(&o, "act") == "gelu_tanh";
            erf += pstr(&o, "act") == "gelu";
        }
    CHECK_EQ(tanh, 2);
    CHECK_EQ(erf, 1);
    /* No rotary in the tower; the position table is resampled as torch's antialiased bilinear,
     * and attention's block height is bounded by the longest segment the processor makes. */
    CHECK_EQ(count_op(b, "grid_embed_aa"), 1);
    CHECK_EQ(count_op(b, "grid_embed"), 0);
    CHECK_EQ(pint(find_op(b, "attn_dense"), "max_seqlen"), 1024);
    CHECK_EQ(pint(find_op(b, "attn_dense"), "head_dim"), 16);

    /* A projector with a layer norm declares it over the merged rows. */
    RadBuilder bn;
    RadModelMeta mn = lfm2vl_meta(true);
    CHECK_OK(lfm2_bf16::declare(&bn, &mn, &ctx));
    CHECK(find_w(bn, "v.proj.norm.weight") != nullptr);
    CHECK_EQ(count_op(bn, "layernorm"), count_op(b, "layernorm") + 1);
}

TEST(lfm2_vl_encoder_pass_and_the_rows_it_scatters) {
    RadBuilder b;
    RadModelMeta meta = lfm2vl_meta();
    RadBuildCtx ctx = vl_ctx(1024);
    CHECK_OK(lfm2_bf16::declare(&b, &meta, &ctx));

    /* A tile of 8 x 8 patches and a thumbnail of 4 x 8. */
    static uint16_t pix[96 * 768];
    static int32_t  coord[4 * 96];
    static const int32_t cu[] = { 0, 64, 96 };
    RadBatch batch{};
    batch.enc         = RAD_MM_IMAGE;
    batch.enc_n_patch = 96;
    batch.enc_pixels  = pix;
    batch.enc_coord   = coord;
    batch.enc_n_seg   = 2;
    batch.enc_cu      = cu;
    batch.enc_max_seg = 64;
    RadCtx c{ .b = &b, .batch = &batch };
    lfm2_bf16::step(&c, &batch);
    CHECK_LINT(b, &c);
    CHECK(c.step_fail.empty());
    std::vector<std::string> want = { "gemm_nt_bias", "grid_embed_aa" };
    for (int l = 0; l < 2; ++l)
        for (const char* s : { "layernorm", "gemm_nt_bias", "attn_dense", "gemm_nt_bias",
                               "layernorm", "gemm_nt_bias", "gemm_nt_bias" })
            want.push_back(s);
    for (const char* s : { "layernorm", "gemm_nt_bias", "gemm_nt_bias" }) want.push_back(s);
    CHECK_EQ(join(issued_ops(b, c)), join(want));
    /* The position resample reads all four coordinate planes; the projector runs on merged rows. */
    const RecIssue* ge = issue_of(b, c, "grid_embed_aa");
    REQUIRE(ge != nullptr);
    CHECK(ge->opd[2].raw == coord);
    CHECK_EQ(ge->opd[2].rows, 4);
    CHECK_EQ(c.issues.back().n, 24);
    const RecIssue* at = issue_of(b, c, "attn_dense");
    REQUIRE(at != nullptr);
    CHECK_EQ(at->opd[1].offset, 64);
    CHECK_EQ(at->opd[2].offset, 128);
    CHECK(at->opd[3].raw == cu);

    /* A text step with media rows scatters them over the lookup before the first layer. */
    static const int32_t tok[4] = { 1, 2, 3, 4 }, pos[4] = { 0, 1, 2, 3 }, cus[2] = { 0, 4 };
    static const int32_t ctxl[1] = { 0 }, out[1] = { 3 }, rows[2] = { 1, 2 };
    static uint16_t embd[2 * 64];
    static int32_t cv_idx[1] = { 0 };
    RadKVGroupBatch kv[2]{};
    kv[0].group = lfm2_bf16::g_model[0].kv_attn;
    kv[1].group = lfm2_bf16::g_model[0].kv_conv; kv[1].state_index = cv_idx;
    RadBatch tb{};
    tb.phase = RAD_PHASE_PREFILL;
    tb.n_tok = 4; tb.n_seq = 1; tb.max_q_len = 4;
    tb.token_ids = tok; tb.positions = pos; tb.cu_seqlens = cus; tb.ctx_lens = ctxl;
    tb.n_out = 1; tb.out_ids = out; tb.n_kv_groups = 2; tb.kv = kv;
    tb.n_mm_rows = 2; tb.mm_rows = rows; tb.mm_embd = embd;
    RadCtx ct{ .b = &b, .batch = &tb };
    lfm2_bf16::step(&ct, &tb);
    CHECK_LINT(b, &ct);
    CHECK(ct.step_fail.empty());
    const std::vector<std::string> ops = issued_ops(b, ct);
    REQUIRE(ops.size() > 2);
    CHECK_EQ(ops[0], std::string("embed_lookup"));
    CHECK_EQ(ops[1], std::string("scatter_rows"));
}

/* =============================== gemma4 dense: two attention classes =========================== */

TEST(declare_is_a_gemma4_trunk) {
    RadBuilder b;
    RadModelMeta meta = gemma4_meta();
    RadBuildCtx  ctx  = build_ctx();
    CHECK_OK(gemma4_bf16::declare(&b, &meta, &ctx));

    /* 12 layers: 10 sliding + 2 global (layers 5 and 11). */
    CHECK_EQ(count_op(b, "attn_paged"),  12);
    /* the cache store rides the fused prologue where it resolves (qkv_norm_rope_kv_store) */
    CHECK_EQ(count_op(b, "qkv_norm_rope_kv_store"), 12);
    CHECK_EQ(count_op(b, "kv_store"),     0);
    CHECK_EQ(count_op(b, "rmsnorm_p"),   12);   /* weightless value norm, one per layer */
    CHECK_EQ(count_op(b, "rope"),        24);   /* q + k */
    CHECK_EQ(count_op(b, "gelu_mul"),    12);   /* Gemma's FFN activation, not SwiGLU */
    CHECK_EQ(count_op(b, "silu_mul"),     0);
    CHECK_EQ(count_op(b, "gemm_nt"),     70);   /* 10x6 sliding (q,k,v,o,gu,down) + 2x5 global (no v) */
    CHECK_EQ(count_op(b, "rmsnorm"),     73);   /* 4 attn + 2 ffn per layer, plus the final norm */
    CHECK_EQ(count_op(b, "add"),         24);   /* the two GemmaRMSNorm residuals per layer */
    CHECK_EQ(count_op(b, "embed_lookup"),  1);
    CHECK_EQ(count_op(b, "gather_rows"),   1);
    CHECK_EQ(count_op(b, "logits_gemm"),   1);
    CHECK_EQ(count_op(b, "logit_softcap"), 1);
    CHECK_EQ(count_op(b, "all_reduce"),    0);  /* world 1 */
}

/* The plugin states the reply format, since template analysis cannot read Gemma 4's template.
 * Calls are the object family (a name and one object in Gemma's dialect) and the thought channel
 * may reopen after the answer. chatparse_gemma4_test covers parsing; this checks the export. */
TEST(gemma4_declares_its_reply_format) {
    RadModelMeta meta = gemma4_meta();
    const RadChatFormat* f = gemma4_bf16::chat_format(&meta);
    REQUIRE(f != nullptr);
    CHECK_EQ(f->struct_size, (uint32_t)sizeof(RadChatFormat));
    CHECK_EQ(f->args_form, (uint32_t)RAD_CHAT_ARGS_OBJECT);
    CHECK_EQ(std::string(f->call_open), std::string("<|tool_call>"));
    CHECK_EQ(std::string(f->call_close), std::string("<tool_call|>"));
    CHECK_EQ(std::string(f->name_prefix), std::string("call:"));
    CHECK_EQ(std::string(f->name_suffix), std::string(""));
    CHECK_EQ(std::string(f->object_string_open), std::string("<|\"|>"));
    CHECK_EQ(std::string(f->object_string_close), std::string("<|\"|>"));
    CHECK(f->object_bare_keys != 0);
    CHECK_EQ(std::string(f->reasoning_open), std::string("<|channel>thought\n"));
    CHECK_EQ(std::string(f->reasoning_close), std::string("<channel|>"));
    CHECK(f->reasoning_anywhere != 0);
    REQUIRE(f->n_triggers == 1);
    CHECK_EQ(std::string(f->triggers[0]), std::string("<|tool_call>"));
    CHECK(f->arg_prefix == nullptr && f->arg_value_suffix == nullptr);
}

TEST(gemma4_declares_two_kv_groups_and_binds_the_schedule) {
    RadBuilder b;
    RadModelMeta meta = gemma4_meta();
    RadBuildCtx  ctx  = build_ctx();
    CHECK_OK(gemma4_bf16::declare(&b, &meta, &ctx));

    CHECK_EQ((int)b.kv_groups.size(), 2);
    CHECK_EQ((int)b.kv_groups[0].d.kind, RAD_KV_WINDOW);   /* sliding, declared first */
    CHECK_EQ(b.kv_groups[0].d.window,    1024);
    CHECK_EQ(b.kv_groups[0].d.n_head_kv, 16);
    CHECK_EQ(b.kv_groups[0].d.head_dim,  256);
    CHECK_EQ((int)b.kv_groups[1].d.kind, RAD_KV_FULL);     /* global */
    CHECK_EQ(b.kv_groups[1].d.window,    0);
    CHECK_EQ(b.kv_groups[1].d.n_head_kv, 4);
    CHECK_EQ(b.kv_groups[1].d.head_dim,  512);

    /* (l + 1) % 6 == 0 gives global layers 5 and 11; group 1 is sliding (declared first), 2
     * global. */
    CHECK_EQ((int)b.binds.size(), 12);
    for (int l = 0; l < 12; ++l) {
        const bool want_global = ((l + 1) % 6 == 0);
        CHECK_EQ((int)b.binds[(size_t)l].first, l);
        CHECK_EQ((int)b.binds[(size_t)l].second, want_global ? 2 : 1);
    }
}

/* A step with an image: the rows go into the token lookup before its all-reduce, since
 * RadBatch::mm_embd holds them at rank 0 and zeros at every other rank. */
TEST(gemma4_scatters_image_rows_into_the_lookup_before_its_all_reduce) {
    std::vector<const char*> keys(std::begin(k_gem4_keys), std::end(k_gem4_keys));
    std::vector<const char*> vals(std::begin(k_gem4_vals), std::end(k_gem4_vals));
    const char* vk[] = { "vision_config.model_type", "vision_config.hidden_size",
                         "vision_config.num_attention_heads", "vision_config.head_dim",
                         "vision_config.intermediate_size", "vision_config.pooling_kernel_size",
                         "vision_config.position_embedding_size", "vision_config.num_hidden_layers",
                         "vision_config.patch_size", "vision_config.rope_parameters.rope_theta",
                         "vision_config.rope_parameters.rope_type", "vision_config.hidden_activation" };
    const char* vv[] = { "gemma4_vision", "768", "12", "64", "3072", "3", "10240", "2", "16", "100",
                         "default", "gelu_pytorch_tanh" };
    keys.insert(keys.end(), std::begin(vk), std::end(vk));
    vals.insert(vals.end(), std::begin(vv), std::end(vv));
    static const int32_t rows[] = { 4, 5, 6, 7, 8, 9, 10, 11 };
    static uint16_t embd[8 * 5376];
    for (int world : { 1, 2 }) {
        for (int rank = 0; rank < world; ++rank) {
            RadBuilder b;
            RadModelMeta meta = gemma4_meta();
            meta.n_kv = (int)keys.size(); meta.kv_key = keys.data(); meta.kv_val = vals.data();
            RadBuildCtx ctx = build_ctx(rank, world);
            ctx.max_enc_patches = 9 * 64;
            CHECK_OK(gemma4_bf16::declare(&b, &meta, &ctx));
            RadBatch batch = prefill_batch();
            batch.n_mm_rows = 8; batch.mm_rows = rows; batch.mm_embd = embd;
            RadCtx c; c.b = &b; c.rank = rank; c.world = world; c.batch = &batch;
            gemma4_bf16::step(&c, &batch);
            CHECK_LINT(b, &c);
            CHECK(c.step_fail.empty());
            const std::vector<std::string> ops = issued_ops(b, c);
            REQUIRE(ops.size() > 3);
            CHECK_EQ(ops[0], std::string("embed_lookup"));
            CHECK_EQ(ops[1], std::string("scatter_rows"));
            CHECK(c.issues[1].opd[0].raw == embd);
            if (world == 2) CHECK_EQ(ops[2], std::string("all_reduce"));
        }
    }
}

/* The E2B/E4B form on the same twelve layers: the last four share KV (no cache of their own),
 * per-layer embeddings 64 wide, a global class with its own v (attention_k_eq_v 0) and no
 * num_global_key_value_heads, so the global layers take num_key_value_heads. */
const char* k_gem4e_keys[] = {
    "sliding_window", "global_head_dim", "num_key_value_heads",
    "rope_parameters.sliding_attention.rope_theta", "rope_parameters.full_attention.rope_theta",
    "rope_parameters.full_attention.partial_rotary_factor", "num_kv_shared_layers",
    "final_logit_softcapping", "full_attention_interval", "attention_k_eq_v",
    "hidden_size_per_layer_input",
};
const char* k_gem4e_vals[] = { "1024", "512", "16", "10000", "1000000", "0.25", "4", "30", "6", "0",
                               "64" };

RadModelMeta gemma4_e4b_meta() {
    RadModelMeta m = gemma4_meta();
    m.name   = "test-gemma4-e4b-form";
    m.n_kv   = (int)(sizeof(k_gem4e_keys) / sizeof(k_gem4e_keys[0]));
    m.kv_key = k_gem4e_keys;
    m.kv_val = k_gem4e_vals;
    return m;
}

/* E2B: the same twelve layers with `use_double_wide_mlp`, so the four KV-shared layers (8..11)
 * declare 2 * intermediate_size (transformers' Gemma4TextMLP). */
RadModelMeta gemma4_e2b_meta() {
    static const std::vector<const char*> keys = [] {
        std::vector<const char*> v(std::begin(k_gem4e_keys), std::end(k_gem4e_keys));
        v.push_back("use_double_wide_mlp");
        return v;
    }();
    static const std::vector<const char*> vals = [] {
        std::vector<const char*> v(std::begin(k_gem4e_vals), std::end(k_gem4e_vals));
        v.push_back("true");
        return v;
    }();
    RadModelMeta m = gemma4_e4b_meta();
    m.name   = "test-gemma4-e2b-form";
    m.n_kv   = (int)keys.size();
    m.kv_key = keys.data();
    m.kv_val = vals.data();
    return m;
}

/* Layers 8..11 keep no cache: only 0..7 are bound, and each shared layer's attention reads the last
 * earlier layer of its class that keeps one (sliding 8..10 -> 7, global 11 -> 5). Every layer runs
 * the per-layer branch (gate, gelu times its slice, projection, norm, add), and the step lints
 * clean in bf16 and in w4a8, where the junction closes the branch instead of the feed-forward. */
TEST(a_gemma4_e4b_form_shares_kv_and_runs_the_per_layer_branch) {
    for (bool w4 : { false, true }) {
        RadBuilder b;
        if (w4) {
            const RadEncoding e = rad_enc_affine(RAD_I4, RAD_F16, 1, 128);
            b.encs = { { "attn_q.", e }, { "attn_k.", e }, { "attn_v.", e }, { "attn_o.", e },
                       { "ffn_gate_up.", e }, { "ffn_down.", e } };
        }
        RadModelMeta meta = gemma4_e4b_meta();
        RadBuildCtx  ctx  = build_ctx();
        CHECK_OK(gemma4_bf16::declare(&b, &meta, &ctx));

        CHECK_EQ((int)b.binds.size(), 8);
        for (const auto& bd : b.binds) CHECK((int)bd.first < 8);
        CHECK_EQ(b.kv_groups[1].d.n_head_kv, 16);   /* num_key_value_heads, the global key absent */
        CHECK_EQ(count_op(b, "attn_paged"), 12);
        CHECK_EQ(count_op(b, "act_mul"), 12);
        CHECK_EQ(count_op(b, "embed_lookup"), 2);   /* the token table and the per-layer table */

        RadBatch batch = decode_batch();
        RadCtx c{ .b = &b, .batch = &batch, .world = 1 };
        gemma4_bf16::step(&c, &batch);
        CHECK_LINT(b, &c);
        std::vector<int64_t> src;
        for (const auto& i : c.issues) {
            const RecOp* o = b.op_of(i.op);
            if (o && o->op == "attn_paged") {
                CHECK_EQ(i.opd[1].kind, (uint8_t)RAD_OPK_KV);
                src.push_back(i.opd[1].offset);
            }
        }
        const std::vector<int64_t> want = { 0, 1, 2, 3, 4, 5, 6, 7, 7, 7, 7, 5 };
        CHECK(src == want);
    }
}

/* At two ranks the per-layer table is vocab-sharded like the token table and its lookup is reduced
 * like the token lookup, before anything reads it; the rest of the branch is replicated. A step
 * reduces the two lookups and, a layer, attention's and the feed-forward's partial sums -- folded
 * into the attention junction where it resolves -- and never the branch's output, which every rank
 * holds whole. The prefill overlap, whose slices skip the branch, stays off. */
TEST(the_gemma4_e4b_form_runs_at_two_ranks) {
    const int64_t L = 12, P = 12 * 64;
    for (bool w4 : { false, true }) {
        for (int rank : { 0, 1 }) {
            RadBuilder b;
            if (w4) {
                const RadEncoding e = rad_enc_affine(RAD_I4, RAD_F16, 1, 128);
                b.encs = { { "attn_q.", e }, { "attn_k.", e }, { "attn_v.", e }, { "attn_o.", e },
                           { "ffn_gate_up.", e }, { "ffn_down.", e } };
            }
            RadModelMeta meta = gemma4_e4b_meta();
            RadBuildCtx  ctx  = build_ctx(rank, 2);
            ctx.max_tok = 4096;   /* past two slices of the overlap */
            CHECK_OK(gemma4_bf16::declare(&b, &meta, &ctx));
            CHECK(!gemma4_bf16::g_model[rank].overlap);
            CHECK_EQ(gemma4_bf16::g_model[rank].fuse, w4);

            /* the per-layer table takes the token table's slice of the vocabulary */
            const RecOp* tok = find_op(b, "embed_lookup", 0);
            const RecOp* ple = find_op(b, "embed_lookup", 1);
            REQUIRE(tok != nullptr && ple != nullptr);
            CHECK_EQ(pint(ple, "n_embd"), P);
            CHECK_EQ(pint(ple, "n_vocab"), pint(tok, "n_vocab"));
            CHECK_EQ(pint(ple, "vocab_offset"), pint(tok, "vocab_offset"));

            RadBatch batch = decode_batch();
            RadCtx c; c.b = &b; c.rank = rank; c.world = 2; c.batch = &batch;
            gemma4_bf16::step(&c, &batch);
            CHECK_LINT(b, &c);
            CHECK(c.step_fail.empty());
            const std::vector<std::string> ops = issued_ops(b, c);
            REQUIRE(ops.size() > 4);
            CHECK_EQ(ops[0], std::string("embed_lookup"));
            CHECK_EQ(ops[1], std::string("all_reduce"));
            CHECK_EQ(ops[2], std::string("embed_lookup"));
            CHECK_EQ(ops[3], std::string("all_reduce"));
            CHECK_EQ(c.issues[3].n, batch.n_tok * P);
            const int folded = count_issued(ops, "ar_rmsnorm_quant_i8");
            CHECK_EQ(count_issued(ops, "all_reduce") + folded, (int)(2 + 2 * L));
            CHECK_EQ(folded, w4 ? (int)L : 0);
        }
    }
}

/* With an image at two ranks, the pad rows of the image positions go into the per-layer inputs
 * after their lookup's all-reduce: every rank writes them whole, so before it they would count
 * twice. */
TEST(the_gemma4_e4b_form_writes_image_pad_rows_after_the_per_layer_all_reduce) {
    std::vector<const char*> keys(std::begin(k_gem4e_keys), std::end(k_gem4e_keys));
    std::vector<const char*> vals(std::begin(k_gem4e_vals), std::end(k_gem4e_vals));
    const char* vk[] = { "vision_config.model_type", "vision_config.hidden_size",
                         "vision_config.num_attention_heads", "vision_config.head_dim",
                         "vision_config.intermediate_size", "vision_config.pooling_kernel_size",
                         "vision_config.position_embedding_size", "vision_config.num_hidden_layers",
                         "vision_config.patch_size", "vision_config.rope_parameters.rope_theta",
                         "vision_config.rope_parameters.rope_type", "vision_config.hidden_activation" };
    const char* vv[] = { "gemma4_vision", "768", "12", "64", "3072", "3", "10240", "2", "16", "100",
                         "default", "gelu_pytorch_tanh" };
    keys.insert(keys.end(), std::begin(vk), std::end(vk));
    vals.insert(vals.end(), std::begin(vv), std::end(vv));
    static const int32_t rows[] = { 4, 5, 6, 7, 8, 9, 10, 11 };
    static uint16_t embd[8 * 5376];
    for (int rank : { 0, 1 }) {
        RadBuilder b;
        RadModelMeta meta = gemma4_e4b_meta();
        meta.n_kv = (int)keys.size(); meta.kv_key = keys.data(); meta.kv_val = vals.data();
        RadBuildCtx ctx = build_ctx(rank, 2);
        ctx.max_enc_patches = 9 * 64;
        CHECK_OK(gemma4_bf16::declare(&b, &meta, &ctx));
        RadBatch batch = prefill_batch();
        batch.n_mm_rows = 8; batch.mm_rows = rows; batch.mm_embd = embd;
        RadCtx c; c.b = &b; c.rank = rank; c.world = 2; c.batch = &batch;
        gemma4_bf16::step(&c, &batch);
        CHECK_LINT(b, &c);
        CHECK(c.step_fail.empty());
        const std::vector<std::string> ops = issued_ops(b, c);
        size_t i = 0;   /* the per-layer lookup: the second embed_lookup */
        for (int seen = 0; i < ops.size(); ++i)
            if (ops[i] == "embed_lookup" && ++seen == 2) break;
        REQUIRE(i + 4 < ops.size());
        const std::vector<std::string> want = { "all_reduce", "fill", "mul_weight", "scatter_rows" };
        CHECK(std::vector<std::string>(ops.begin() + (long)i + 1, ops.begin() + (long)i + 5) == want);
    }
}

/* E4B's attention width: 8 q heads over 2 KV heads in both classes, so four ranks replicate each
 * KV head over two. Each rank's k and v rows are its head's (rows (rank / 2) * head_dim on), as one
 * span or as the k and v parts of a fused q|k|v with the scale plane alongside; q stays an even
 * share. Every attention junction that runs keeps every row, since the per-layer branch follows
 * the feed-forward, and a step still reduces the two lookups and two a layer. */
TEST(the_gemma4_e4b_form_replicates_kv_heads_at_four_ranks) {
    std::vector<const char*> vals(std::begin(k_gem4e_vals), std::end(k_gem4e_vals));
    vals[2] = "2";   /* num_key_value_heads */
    const int64_t L = 12, hs = 256, hg = 512;
    for (bool fused : { false, true }) {
        for (int rank = 0; rank < 4; ++rank) {
            RadBuilder b;
            if (fused) {
                const RadEncoding e = rad_enc_affine(RAD_I4, RAD_F16, 1, 128);
                /* attn_q for the KV-shared layers, which have no q|k|v row */
                b.encs = { { "attn_qkv.", e }, { "attn_q.", e }, { "attn_o.", e },
                           { "ffn_gate_up.", e }, { "ffn_down.", e } };
            }
            RadModelMeta meta = gemma4_e4b_meta();
            meta.n_head = 8; meta.n_head_kv = 2; meta.kv_val = vals.data();
            RadBuildCtx ctx = build_ctx(rank, 4);
            CHECK_OK(gemma4_bf16::declare(&b, &meta, &ctx));
            CHECK_EQ(b.kv_groups[0].d.n_head_kv, 1);
            CHECK_EQ(b.kv_groups[1].d.n_head_kv, 1);
            const RecOp* at = find_op(b, "attn_paged", 0);
            REQUIRE(at != nullptr);
            CHECK_EQ(pint(at, "n_head"), 2);
            CHECK_EQ(pint(at, "gqa"), 2);
            /* layer 0 sliding, layer 5 full; both keep a cache of their own */
            const std::initializer_list<std::pair<int, int64_t>> own = { { 0, hs }, { 5, hg } };
            for (const auto& [l, hd] : own) {
                const int64_t kv0 = (rank / 2) * hd;
                if (fused) {
                    for (const char* v : { "weight", "scale" }) {
                        const RecWeight* w =
                            find_w(b, "blk." + std::to_string(l) + ".attn_qkv." + v);
                        REQUIRE(w != nullptr);
                        REQUIRE_EQ(w->n_part_spans, 3);
                        CHECK_EQ(w->part_lo[0], rank * 2 * hd);
                        CHECK_EQ(w->part_total[0], 8 * hd);
                        for (int p : { 1, 2 }) {
                            CHECK_EQ(w->part_lo[p], kv0);
                            CHECK_EQ(w->part_hi[p], kv0 + hd);
                            CHECK_EQ(w->part_total[p], 2 * hd);
                        }
                    }
                } else {
                    for (const char* kv : { "attn_k", "attn_v" }) {
                        const RecWeight* w =
                            find_w(b, "blk." + std::to_string(l) + "." + kv + ".weight");
                        REQUIRE(w != nullptr);
                        CHECK(w->span_set);
                        CHECK_EQ(w->span_lo, kv0);
                        CHECK_EQ(w->span_hi, kv0 + hd);
                    }
                }
            }
            CHECK_EQ(gemma4_bf16::g_model[rank].fuse, fused);

            RadBatch batch = decode_batch();
            RadCtx c; c.b = &b; c.rank = rank; c.world = 4; c.batch = &batch;
            gemma4_bf16::step(&c, &batch);
            CHECK_LINT(b, &c);
            CHECK(c.step_fail.empty());
            /* a 4-row step takes the split form: every one keeps all rows */
            int split = 0;
            for (const auto& i : c.issues) {
                const RecOp* o = b.op_of(i.op);
                if (o && o->op == "ar_rmsnorm_quant_i8" && param(o, "sp")) {
                    CHECK_EQ(pint(o, "sp"), 2);
                    ++split;
                }
            }
            CHECK_EQ(split, fused ? (int)L : 0);
            const std::vector<std::string> ops = issued_ops(b, c);
            CHECK_EQ(count_issued(ops, "all_reduce") + count_issued(ops, "ar_rmsnorm_quant_i8"),
                     (int)(2 + 2 * L));
        }
    }
}

/* A double-wide MLP is per layer: layers 0..7 declare gate_up [2F, E] and down [E, F] with F =
 * intermediate_size, layers 8..11 [4F, E] and [E, 2F], and every activation op carries its layer's
 * width. The narrow layers use the `gate_up` and `ffn` buffers and the wide ones `gate_up_wide`
 * and `ffn_wide`, each at its own row width. */
TEST(a_gemma4_e2b_form_declares_the_double_wide_layers) {
    RadBuilder b;
    RadModelMeta meta = gemma4_e2b_meta();
    RadBuildCtx  ctx  = build_ctx();
    CHECK_OK(gemma4_bf16::declare(&b, &meta, &ctx));

    const int64_t E = meta.n_embd, F = meta.n_ff;
    for (int l : { 0, 7, 8, 11 }) {
        const int64_t w = l >= 8 ? 2 * F : F;
        const RecWeight* gu = find_w(b, "blk." + std::to_string(l) + ".ffn_gate_up.weight");
        const RecWeight* dn = find_w(b, "blk." + std::to_string(l) + ".ffn_down.weight");
        REQUIRE(gu != nullptr && dn != nullptr);
        CHECK_EQ(gu->d.shape[0], 2 * w);
        CHECK_EQ(gu->d.shape[1], E);
        CHECK_EQ(gu->d.n_row_parts, 2);
        CHECK_EQ(gu->d.row_parts[0], w);
        CHECK_EQ(gu->d.row_parts[1], w);
        CHECK_EQ(dn->d.shape[0], E);
        CHECK_EQ(dn->d.shape[1], w);
    }
    for (int l = 0; l < 12; ++l) {
        const RecOp* act = find_op(b, "gelu_mul", l);
        REQUIRE(act != nullptr);
        CHECK_EQ(pint(act, "n"), l >= 8 ? 2 * F : F);
    }
    /* The narrow and the wide layers keep their own pair, since a GEMM reads its activation packed. */
    const RecBuf* gu = find_b(b, "gate_up");
    const RecBuf* ff = find_b(b, "ffn");
    const RecBuf* guw = find_b(b, "gate_up_wide");
    const RecBuf* ffw = find_b(b, "ffn_wide");
    REQUIRE(gu != nullptr && ff != nullptr && guw != nullptr && ffw != nullptr);
    CHECK_EQ(gu->d.shape[0], ctx.max_tok);
    CHECK_EQ(gu->d.shape[1], 2 * F);
    CHECK_EQ(ff->d.shape[1], F);
    CHECK_EQ(guw->d.shape[1], 4 * F);
    CHECK_EQ(ffw->d.shape[1], 2 * F);

    RadBatch batch = decode_batch();
    RadCtx c{ .b = &b, .batch = &batch, .world = 1 };
    gemma4_bf16::step(&c, &batch);
    CHECK_LINT(b, &c);
    CHECK(c.step_fail.empty());
}

/* A world the heads do not divide over, and a model whose every layer shares KV, are refused. */
TEST(the_gemma4_e4b_form_is_refused_where_it_cannot_run) {
    {
        RadBuilder b;
        RadModelMeta meta = gemma4_e4b_meta();
        RadBuildCtx  ctx  = build_ctx(0, 3);
        CHECK(stderr_of_rc([&] { return gemma4_bf16::declare(&b, &meta, &ctx); }) != RAD_OK);
    }
    {
        const char* vals[] = { "1024", "512", "16", "10000", "1000000", "0.25", "12", "30", "6", "0",
                               "64" };
        RadBuilder b;
        RadModelMeta meta = gemma4_e4b_meta();
        meta.kv_val = vals;
        RadBuildCtx ctx = build_ctx();
        CHECK_EQ(gemma4_bf16::declare(&b, &meta, &ctx), RAD_E_INVAL);
    }
}

/* The 31B's linears on the asymmetric grids, u4 (a4) or u5 codes with a u8 zero point and an f16
 * scale per [1 x 128], at one and two ranks: each is two GEMMs over the codes and the joined
 * (scale, zero) view, up to 64 rows the input cast to f16 for w4a16_asym / w5a16, above that
 * quant_act_i8g's int8 codes for w4a8i8_asym / w5a8i8. q|k|v stay one GEMM; o_proj and down_proj
 * are cut along K, in whole scale groups. A decode step issues only the f16 band, a step of 200
 * rows only the int8 one. The residual junctions are fused (the next case covers them). */
TEST(the_gemma4_31b_form_reads_asymmetric_int4_and_int5_linears) {
    static const int32_t tall_out[] = { 99, 199 };
    for (const uint32_t cdt : { (uint32_t)RAD_U4, (uint32_t)RAD_U5 }) {
        const bool five = cdt == RAD_U5;
        const std::string dec = five ? "w5a16" : "w4a16_asym", pre = five ? "w5a8i8" : "w4a8i8_asym";
        RadEncoding e = rad_enc_affine(cdt, RAD_F16, 1, 128);
        rad_enc_add_plane(&e, "zero", RAD_U8, 1, 128);
        for (int world : { 1, 2 }) {
            for (int rank = 0; rank < world; ++rank) {
                RadBuilder b;
                b.encs = { { "attn_qkv.", e }, { "attn_o.", e }, { "ffn_gate_up.", e },
                           { "ffn_down.", e } };
                RadModelMeta meta = gemma4_meta();
                RadBuildCtx  ctx  = build_ctx(rank, world);
                CHECK_OK(gemma4_bf16::declare(&b, &meta, &ctx));
                CHECK(gemma4_bf16::g_model[rank].fuse);
                int n_dec = 0, n_pre = 0, other = 0;
                for (const RecOp& o : b.ops) {
                    if (o.op != "gemm_nt_q") continue;
                    const std::string dt = pstr(&o, "dtype");
                    const RecParam* m = param(&o, "M");
                    REQUIRE(m != nullptr);
                    if (dt == dec) {
                        ++n_dec;
                        CHECK_EQ(m->ihi, 64LL);
                    } else if (dt == pre) {
                        ++n_pre;
                        CHECK_EQ(m->ihi, (long long)ctx.max_tok);
                    } else {
                        ++other;
                    }
                    CHECK_EQ(pint(&o, "group"), 128);
                    CHECK(param(&o, "pb1") == nullptr);
                }
                /* twelve layers of q|k|v, o, gate_up and down */
                CHECK_EQ(n_dec, 48);
                CHECK_EQ(n_pre, 48);
                CHECK_EQ(other, 0);
                CHECK_EQ(count_op(b, "quant_act_i8g"), 48);
                int codes = 0, joined = 0;
                for (const RecWeight& w : b.weights) {
                    if (!w.d.planes) continue;
                    if (std::string(w.d.planes) == "codes") {
                        ++codes;
                        CHECK_EQ(w.d.dtype, cdt);
                    } else if (std::string(w.d.planes) == "scale,zero") {
                        ++joined;
                        CHECK_EQ(w.d.dtype, (uint32_t)RAD_F16);
                    }
                }
                CHECK_EQ(codes, 48);
                CHECK_EQ(joined, 48);
                /* o_proj of a sliding (0) and a global (5) layer, and down_proj: this rank's K */
                const std::initializer_list<std::pair<std::string, int64_t>> cut = {
                    { "blk.0.attn_o", 32 * 256 }, { "blk.5.attn_o", 32 * 512 },
                    { "blk.0.ffn_down", 21504 } };
                for (const auto& [base, k] : cut)
                    for (const char* v : { ".weight", ".scale" }) {
                        const RecWeight* w = find_w(b, base + v);
                        REQUIRE(w != nullptr);
                        CHECK_EQ(w->d.shard, (int)RAD_SHARD_COL);
                        CHECK_EQ(w->d.shape[0], (int64_t)5376);
                        CHECK_EQ(w->d.shape[1], k / world);
                        CHECK_EQ(w->d.shape[1] % 128, (int64_t)0);
                    }

                RadBatch tall = prefill_batch();
                tall.n_tok = 200; tall.max_q_len = 100; tall.max_ctx_len = 100;
                tall.out_ids = tall_out;
                for (const RadBatch& batch : { decode_batch(), tall }) {
                    RadCtx c; c.b = &b; c.rank = rank; c.world = world; c.batch = &batch;
                    gemma4_bf16::step(&c, &batch);
                    CHECK_LINT(b, &c);
                    CHECK(c.step_fail.empty());
                    const std::string want = batch.n_tok <= 64 ? dec : pre;
                    int gemms = 0, casts = 0;
                    for (const auto& i : c.issues) {
                        const RecOp* o = b.op_of(i.op);
                        if (!o) continue;
                        if (o->op == "gemm_nt_q") {
                            ++gemms;
                            CHECK_EQ(pstr(o, "dtype"), want);
                        }
                        if (o->op == "cast" && pstr(o, "to") == "f16") ++casts;
                    }
                    CHECK_EQ(gemms, 48);
                    CHECK_EQ(casts, batch.n_tok <= 64 ? 48 : 0);
                }
            }
        }
    }
}

/* Gemma 4 12B (`gemma4_unified`, served here through the arch id's alias) on the same twelve
 * layers: width 3840, 16 query heads over 8 sliding KV heads and ONE global KV head, its layer
 * schedule from layer_types. */
const char* k_gem12_keys[] = {
    "model_type", "sliding_window", "global_head_dim", "num_global_key_value_heads",
    "rope_parameters.sliding_attention.rope_theta", "rope_parameters.full_attention.rope_theta",
    "rope_parameters.full_attention.partial_rotary_factor", "num_kv_shared_layers",
    "final_logit_softcapping", "attention_k_eq_v", "hidden_size_per_layer_input", "layer_types",
};
const char* k_gem12_vals[] = {
    "gemma4_unified", "1024", "512", "1", "10000", "1000000", "0.25", "0", "30", "1", "0",
    "sliding_attention sliding_attention sliding_attention sliding_attention sliding_attention "
    "full_attention sliding_attention sliding_attention sliding_attention sliding_attention "
    "sliding_attention full_attention",
};

RadModelMeta gemma4_12b_meta() {
    RadModelMeta m = gemma4_meta();
    m.name      = "test-gemma4-12b-form";
    m.n_embd    = 3840;
    m.n_head    = 16;
    m.n_head_kv = 8;
    m.n_ff      = 15360;
    m.n_kv      = (int)(sizeof(k_gem12_keys) / sizeof(k_gem12_keys[0]));
    m.kv_key    = k_gem12_keys;
    m.kv_val    = k_gem12_vals;
    return m;
}

/* At one rank the global class is 16 q heads over one KV head (gqa 16). At two and four the
 * sliding heads split (4 and 2 a rank, gqa 2) and the global head is replicated: each rank keeps
 * a share of the q heads (gqa 8 and 4) and the whole k row (rows 0..511), as one span or as the k
 * part of a fused q|k. Each layer's attention reads its own cache in its class's group, and a
 * step reduces the lookup and two a layer. */
TEST(the_gemma4_12b_form_declares_and_steps_at_one_two_and_four_ranks) {
    const int64_t L = 12, hs = 256, hg = 512;
    for (bool fused : { false, true }) {
        for (int world : { 1, 2, 4 }) {
            for (int rank = 0; rank < world; ++rank) {
                RadBuilder b;
                if (fused) {
                    const RadEncoding e = rad_enc_affine(RAD_I4, RAD_F16, 1, 128);
                    b.encs = { { "attn_qkv.", e }, { "attn_o.", e }, { "ffn_gate_up.", e },
                               { "ffn_down.", e } };
                }
                RadModelMeta meta = gemma4_12b_meta();
                RadBuildCtx  ctx  = build_ctx(rank, world);
                CHECK_OK(gemma4_bf16::declare(&b, &meta, &ctx));
                CHECK_EQ(gemma4_bf16::g_model[rank].fuse, fused);
                REQUIRE_EQ((int)b.kv_groups.size(), 2);
                CHECK_EQ(b.kv_groups[0].d.n_head_kv, 8 / world);
                CHECK_EQ(b.kv_groups[0].d.head_dim, hs);
                CHECK_EQ(b.kv_groups[1].d.n_head_kv, 1);
                CHECK_EQ(b.kv_groups[1].d.head_dim, hg);
                const int64_t nq = 16 / world;
                if (!fused) {
                    const RecOp* as = find_op(b, "attn_paged", 0);
                    const RecOp* ag = find_op(b, "attn_paged", 5);
                    REQUIRE(as != nullptr && ag != nullptr);
                    CHECK_EQ(pint(as, "head_dim"), hs);
                    CHECK_EQ(pint(as, "n_head"), nq);
                    CHECK_EQ(pint(as, "gqa"), 2);
                    CHECK_EQ(pint(as, "window"), 1024);
                    CHECK_EQ(pint(ag, "head_dim"), hg);
                    CHECK_EQ(pint(ag, "n_head"), nq);
                    CHECK_EQ(pint(ag, "gqa"), 16 / world);
                    CHECK_EQ(pint(ag, "window"), 0);
                    const RecWeight* q0 = find_w(b, "blk.0.attn_q.weight");
                    const RecWeight* k0 = find_w(b, "blk.0.attn_k.weight");
                    const RecWeight* q5 = find_w(b, "blk.5.attn_q.weight");
                    const RecWeight* k5 = find_w(b, "blk.5.attn_k.weight");
                    REQUIRE(q0 && k0 && q5 && k5);
                    CHECK_EQ(q0->d.shape[0], nq * hs); CHECK_EQ(q0->d.shape[1], 3840);
                    CHECK_EQ(k0->d.shape[0], (8 / world) * hs);
                    CHECK_EQ(q5->d.shape[0], nq * hg);
                    CHECK_EQ(k5->d.shape[0], hg);
                    CHECK(find_w(b, "blk.5.attn_v.weight") == nullptr);   /* k == v */
                    CHECK(!k0->span_set);                                 /* an even share */
                    CHECK_EQ(k5->span_set, world > 1);
                    if (world > 1) { CHECK_EQ(k5->span_lo, 0); CHECK_EQ(k5->span_hi, hg); }
                } else {
                    const RecWeight* s0 = find_w(b, "blk.0.attn_qkv.weight");
                    REQUIRE(s0 != nullptr);
                    CHECK_EQ(s0->n_part_spans, 0);                        /* even shares */
                    for (const char* v : { "weight", "scale" }) {
                        const RecWeight* w = find_w(b, std::string("blk.5.attn_qkv.") + v);
                        REQUIRE(w != nullptr);
                        if (world == 1) { CHECK_EQ(w->n_part_spans, 0); continue; }
                        REQUIRE_EQ(w->n_part_spans, 2);                   /* q and k, no v */
                        CHECK_EQ(w->part_lo[0], rank * nq * hg);
                        CHECK_EQ(w->part_hi[0], (rank + 1) * nq * hg);
                        CHECK_EQ(w->part_total[0], 16 * hg);
                        CHECK_EQ(w->part_lo[1], 0);
                        CHECK_EQ(w->part_hi[1], hg);
                        CHECK_EQ(w->part_total[1], hg);
                    }
                }

                RadBatch batch = decode_batch();
                RadCtx c; c.b = &b; c.rank = rank; c.world = world; c.batch = &batch;
                gemma4_bf16::step(&c, &batch);
                CHECK_LINT(b, &c);
                CHECK(c.step_fail.empty());
                std::vector<std::pair<int, int64_t>> kv;
                for (const auto& i : c.issues) {
                    const RecOp* o = b.op_of(i.op);
                    if (!o || (o->op != "attn_paged" && o->op != "attn_paged_qrow")) continue;
                    REQUIRE(i.opd.size() > 1);
                    CHECK_EQ((int)i.opd[1].kind, (int)RAD_OPK_KV);
                    kv.push_back({ (int)i.opd[1].handle, (int64_t)i.opd[1].offset });
                }
                REQUIRE_EQ((int)kv.size(), (int)L);
                for (int l = 0; l < (int)L; ++l) {
                    CHECK_EQ(kv[(size_t)l].first, (l % 6 == 5) ? 2 : 1);
                    CHECK_EQ(kv[(size_t)l].second, (int64_t)l);
                }
                const std::vector<std::string> ops = issued_ops(b, c);
                CHECK_EQ(count_issued(ops, "all_reduce") + count_issued(ops, "ar_rmsnorm_quant_i8"),
                         world > 1 ? (int)(1 + 2 * L) : 0);
            }
        }
    }
}

TEST(gemma4_attention_shapes_for_both_classes) {
    RadBuilder b;
    RadModelMeta meta = gemma4_meta();
    RadBuildCtx  ctx  = build_ctx();
    CHECK_OK(gemma4_bf16::declare(&b, &meta, &ctx));

    /* layer 0 (sliding): q 32x256, k/v 16x256, windowed. */
    {
        const RecOp* at = find_op(b, "attn_paged", 0);
        CHECK(at != nullptr);
        CHECK_EQ(pint(at, "head_dim"), 256);
        CHECK_EQ(pint(at, "gqa"),      2);
        CHECK_EQ(pint(at, "window"),   1024);
        CHECK_EQ(pint(at, "n_head"),   32);
        CHECK_EQ(pint(at, "block_size"), 16);
        CHECK_EQ(pstr(at, "q_dtype"), std::string("bf16"));
    }
    /* layer 5 (the first global, (5+1)%6==0): q 32x512, k 4x512, windowless. */
    {
        const RecOp* at = find_op(b, "attn_paged", 5);
        CHECK(at != nullptr);
        CHECK_EQ(pint(at, "head_dim"), 512);
        CHECK_EQ(pint(at, "gqa"),      8);
        CHECK_EQ(pint(at, "window"),   0);
        CHECK_EQ(pint(at, "n_head"),   32);
    }

    /* rope: sliding is standard over the full 256 (theta 1e4); global is proportional over 128 of
     * 512 (the "head" ladder, theta 1e6). Ropes are declared q, k per layer, so index =
     * 2*layer + (q ? 0 : 1). */
    {
        const RecOp* r  = find_op(b, "rope", 0);   /* layer 0, q */
        CHECK(r != nullptr);
        CHECK_EQ(pint(r, "head_dim"),   256);
        CHECK_EQ(pint(r, "rotary_dim"), 256);
        CHECK_NEAR(pflt(r, "theta"),    1e4, 1.0);
        CHECK_EQ(pstr(r, "ladder"), std::string("rotary"));
        CHECK_EQ(pint(r, "n_head"),    32);

        const RecOp* rg = find_op(b, "rope", 10);  /* layer 5, q */
        CHECK(rg != nullptr);
        CHECK_EQ(pint(rg, "head_dim"),   512);
        CHECK_EQ(pint(rg, "rotary_dim"), 128);
        CHECK_NEAR(pflt(rg, "theta"),    1e6, 1.0);
        CHECK_EQ(pstr(rg, "ladder"), std::string("head"));
        CHECK_EQ(pint(rg, "n_head"),    32);

        /* the k rope is a separate buffer, run as a q-only form over the k heads: n_head is the
         * count to rotate (n_head_kv = 4) and n_head_kv is 0. */
        const RecOp* rkg = find_op(b, "rope", 11); /* layer 5, k */
        CHECK(rkg != nullptr);
        CHECK_EQ(pint(rkg, "n_head"),    4);
        CHECK_EQ(pint(rkg, "n_head_kv"), 0);
    }

    /* the weightless value norm reads 256 dims on a sliding layer and 512 on a global one, and
     * the global layer has no v_proj (v is k). */
    {
        const RecOp* vn  = find_op(b, "rmsnorm_p", 0);   /* layer 0 */
        CHECK(vn != nullptr);
        CHECK_EQ(pint(vn, "n"), 256);
        const RecOp* vng = find_op(b, "rmsnorm_p", 5);   /* layer 5 */
        CHECK(vng != nullptr);
        CHECK_EQ(pint(vng, "n"), 512);
    }
    CHECK(find_w(b, "blk.0.attn_v.weight") != nullptr);  /* sliding has a v projection */
    CHECK(find_w(b, "blk.5.attn_v.weight") == nullptr);  /* global: k == v */
    CHECK(find_w(b, "blk.5.attn_q.weight") != nullptr);
    CHECK(find_w(b, "blk.5.attn_o.weight") != nullptr);
}

TEST(gemma4_final_norm_softcap_and_vocab) {
    RadBuilder b;
    RadModelMeta meta = gemma4_meta();
    RadBuildCtx  ctx  = build_ctx();
    CHECK_OK(gemma4_bf16::declare(&b, &meta, &ctx));

    const RecOp* cap = find_op(b, "logit_softcap", 0);
    CHECK(cap != nullptr);
    CHECK_EQ(pint(cap, "n"), 262144);
    CHECK_NEAR(pflt(cap, "cap"), 30.0, 1e-9);
    CHECK_EQ(pstr(cap, "dtype"), std::string("f32"));

    const RecOp* lg = find_op(b, "logits_gemm", 0);
    CHECK(lg != nullptr);
    CHECK_EQ(pint(lg, "n_vocab"), 262144);
    CHECK_EQ(pint(lg, "n_embd"),  5376);

    const RecWeight* emb = find_w(b, "token_embd.weight");
    CHECK(emb != nullptr);
    CHECK_EQ(emb->d.shape[0], 262144);
    CHECK_EQ(emb->d.shape[1], 5376);
    CHECK_EQ(emb->d.shard, RAD_SHARD_ROW);

    /* lm_head is tied to the embedding. */
    CHECK(find_map(b, "output.weight") != nullptr);

    /* The embedding is scaled by sqrt(n_embd) at lookup (as the reference's build_inp_embd and
     * HF's ScaledWordEmbedding do), not baked into the table, so the table stays tied to the head.
     * HF multiplies by `embed_scale.to(bf16)`, so sqrt(5376) = 73.32 is 73.5. */
    const RecOp* el = find_op(b, "embed_lookup", 0);
    CHECK(el != nullptr);
    CHECK_NEAR(pflt(el, "mult"), 73.5, 1e-9);
}

TEST(gemma4_every_op_declares_the_buffers_it_touches) {
    RadBuilder b;
    RadModelMeta meta = gemma4_meta();
    RadBuildCtx  ctx  = build_ctx();
    CHECK_OK(gemma4_bf16::declare(&b, &meta, &ctx));
    for (const auto& o : b.ops)
        if (o.resolved) CHECK(o.uses_declared);
}

/* attention_k_eq_v decides whether global layers have a v_proj: 1 (31B) reads V from K, 0 declares
 * one, and absence is refused. */
TEST(gemma4_global_v_follows_attention_k_eq_v) {
    for (const char* v : { "1", "0", "" }) {
        std::vector<const char*> keys(std::begin(k_gem4_keys), std::end(k_gem4_keys));
        std::vector<const char*> vals(std::begin(k_gem4_vals), std::end(k_gem4_vals));
        if (*v) vals.back() = v;
        else { keys.pop_back(); vals.pop_back(); }
        RadModelMeta meta = gemma4_meta();
        meta.n_kv = (int)keys.size(); meta.kv_key = keys.data(); meta.kv_val = vals.data();
        RadBuilder b;
        RadBuildCtx ctx = build_ctx();
        const int rc = gemma4_bf16::declare(&b, &meta, &ctx);
        if (!*v) { CHECK(rc != RAD_OK); continue; }
        CHECK_OK(rc);
        CHECK(find_w(b, "blk.0.attn_v.weight") != nullptr);              /* sliding: always */
        CHECK_EQ(find_w(b, "blk.5.attn_v.weight") != nullptr, *v == '0');  /* global */
    }
}

TEST(gemma4_every_weight_has_a_name_map) {
    RadBuilder b;
    RadModelMeta meta = gemma4_meta();
    RadBuildCtx  ctx  = build_ctx();
    CHECK_OK(gemma4_bf16::declare(&b, &meta, &ctx));
    for (const auto& w : b.weights)
        CHECK(find_map(b, w.name) != nullptr);
}

TEST(a_gemma4_decode_step_runs_both_classes_in_order) {
    RadBuilder b;
    b.refuse.insert("qkv_norm_rope");   /* force the unfused prologue; fused is checked below */
    b.refuse.insert("qkv_norm_rope_kv_store");
    RadModelMeta meta = gemma4_meta();
    RadBuildCtx  ctx  = build_ctx();
    CHECK_OK(gemma4_bf16::declare(&b, &meta, &ctx));

    RadBatch batch = decode_batch();
    RadCtx c{ .b = &b, .batch = &batch };
    gemma4_bf16::step(&c, &batch);
    CHECK_LINT(b, &c);

    std::vector<std::string> want = { "embed_lookup" };
    for (int l = 0; l < 12; ++l) {
        if ((l + 1) % 6 == 0) {
            /* global: k == v, so no v gemm; the weightless v norm derives from k. */
            for (const char* s : { "rmsnorm", "gemm_nt", "gemm_nt",
                                   "rmsnorm_p", "rmsnorm", "rmsnorm", "rope", "rope",
                                   "kv_store", "attn_paged", "gemm_nt", "rmsnorm", "add" })
                want.push_back(s);
        } else {
            /* sliding: a v gemm feeds the weightless v norm. */
            for (const char* s : { "rmsnorm", "gemm_nt", "gemm_nt", "gemm_nt",
                                   "rmsnorm_p", "rmsnorm", "rmsnorm", "rope", "rope",
                                   "kv_store", "attn_paged", "gemm_nt", "rmsnorm", "add" })
                want.push_back(s);
        }
        for (const char* s : { "rmsnorm", "gemm_nt", "gelu_mul", "gemm_nt", "rmsnorm", "add" })
            want.push_back(s);
        want.push_back("scale");   /* per-layer scalar over the residual stream */
    }
    for (const char* s : { "rmsnorm", "gather_rows", "logits_gemm", "logit_softcap" })
        want.push_back(s);
    CHECK_EQ(join(issued_ops(b, c)), join(want));

    /* The sampled-row ops band on n_out; the attention bands on q_len. */
    for (const auto& i : c.issues) {
        const RecOp* o = b.op_of(i.op);
        if (!o) continue;
        if (o->op == "attn_paged")
            CHECK_EQ(i.n, (int64_t)batch.max_q_len);
        else if (o->op == "gather_rows" || o->op == "logits_gemm" || o->op == "logit_softcap")
            CHECK_EQ(i.n, (int64_t)batch.n_out);
    }
}

/* The w4a8 trunk fuses its residual junctions: the first block's entry, each attention ->
 * feed-forward and each feed-forward -> next attention is one `rmsnorm_quant_i8` (post-norm, add,
 * layer scalar, norm and quantiser), and q, k and v read one quantised pair. The last layer goes to
 * the final norm unfused. Without the fused op the whole chain stays unfused, still with the shared
 * q/k/v pair. */
static std::vector<std::string> gemma4_w4_step(const std::set<std::string>& refuse, int world = 1,
                                               bool prefetch_off = false) {
    RadBuilder b;
    const RadEncoding w4 = rad_enc_affine(RAD_I4, RAD_F16, 1, 128);
    b.encs = { { "attn_q.", w4 }, { "attn_k.", w4 }, { "attn_v.", w4 }, { "attn_o.", w4 },
               { "ffn_gate_up.", w4 }, { "ffn_down.", w4 } };
    for (const auto& r : refuse) b.refuse.insert(r);
    RadModelMeta meta = gemma4_meta();
    RadBuildCtx  ctx  = build_ctx(0, world);
    ctx.weight_prefetch_off = prefetch_off ? 1 : 0;
    CHECK_OK(gemma4_bf16::declare(&b, &meta, &ctx));
    RadBatch batch = decode_batch();
    RadCtx c{ .b = &b, .batch = &batch, .world = world };
    gemma4_bf16::step(&c, &batch);
    CHECK_LINT(b, &c);
    return issued_ops(b, c);
}

/* At two ranks the all-reduce before each junction is folded into it; only the embedding's and
 * the last feed-forward's (which feeds the final norm, not a quantiser) remain standalone. Without
 * the fused collective, junctions keep their preceding all-reduces. Beside each reduction a
 * prefetch of the next GEMM's weight (the lm_head after the last), and down_proj's beside the
 * attention (prefetch_beside). */
TEST(a_gemma4_w4a8_step_at_two_ranks_folds_the_all_reduce_into_the_junction) {
    std::vector<std::string> want = { "embed_lookup", "all_reduce", "rmsnorm_quant_i8" };
    for (int l = 0; l < 12; ++l) {
        const bool global = (l + 1) % 6 == 0;
        for (int i = 0; i < (global ? 2 : 3); ++i) want.push_back("gemm_nt_q");
        for (const char* s : { "prefetch", "qkv_norm_rope_kv_store", "attn_paged", "quant_act_i8",
                               "gemm_nt_q", "prefetch", "ar_rmsnorm_quant_i8", "gemm_nt_q",
                               "gelu_mul_quant_i8", "gemm_nt_q" })
            want.push_back(s);
        want.push_back("prefetch");
        if (l < 11) want.push_back("ar_rmsnorm_quant_i8");
        else for (const char* s : { "all_reduce", "rmsnorm", "add", "scale" }) want.push_back(s);
    }
    for (const char* s : { "rmsnorm", "gather_rows", "logits_gemm", "logit_softcap" })
        want.push_back(s);
    CHECK_EQ(join(gemma4_w4_step({}, 2)), join(want));

    std::vector<std::string> plain = { "embed_lookup", "all_reduce", "rmsnorm_quant_i8" };
    for (int l = 0; l < 12; ++l) {
        const bool global = (l + 1) % 6 == 0;
        for (int i = 0; i < (global ? 2 : 3); ++i) plain.push_back("gemm_nt_q");
        for (const char* s : { "prefetch", "qkv_norm_rope_kv_store", "attn_paged", "quant_act_i8",
                               "gemm_nt_q", "prefetch", "all_reduce", "rmsnorm_quant_i8", "gemm_nt_q",
                               "gelu_mul_quant_i8", "gemm_nt_q" })
            plain.push_back(s);
        plain.push_back("prefetch");
        plain.push_back("all_reduce");
        if (l < 11) plain.push_back("rmsnorm_quant_i8");
        else for (const char* s : { "rmsnorm", "add", "scale" }) plain.push_back(s);
    }
    for (const char* s : { "rmsnorm", "gather_rows", "logits_gemm", "logit_softcap" })
        plain.push_back(s);
    CHECK_EQ(join(gemma4_w4_step({ "ar_rmsnorm_quant_i8" }, 2)), join(plain));
}

/* --weight-prefetch off (RadBuildCtx::weight_prefetch_off) declares none of the reads beside the
 * reductions, and the rest of the step is the step with them. */
TEST(a_gemma4_step_under_weight_prefetch_off_issues_no_prefetch) {
    const std::vector<std::string> on = gemma4_w4_step({}, 2), off = gemma4_w4_step({}, 2, true);
    CHECK_EQ(count_issued(on, "prefetch"), 36);
    CHECK_EQ(count_issued(off, "prefetch"), 0);
    std::vector<std::string> rest;
    for (const std::string& s : on)
        if (s != "prefetch") rest.push_back(s);
    CHECK_EQ(join(off), join(rest));
}

TEST(a_gemma4_w4a8_step_fuses_its_residual_junctions) {
    std::vector<std::string> want = { "embed_lookup", "rmsnorm_quant_i8" };
    for (int l = 0; l < 12; ++l) {
        const bool global = (l + 1) % 6 == 0;
        for (int i = 0; i < (global ? 2 : 3); ++i) want.push_back("gemm_nt_q");
        for (const char* s : { "qkv_norm_rope_kv_store",
                               "attn_paged", "quant_act_i8", "gemm_nt_q", "rmsnorm_quant_i8",
                               "gemm_nt_q", "gelu_mul_quant_i8", "gemm_nt_q" })
            want.push_back(s);
        if (l < 11) want.push_back("rmsnorm_quant_i8");
        else for (const char* s : { "rmsnorm", "add", "scale" }) want.push_back(s);
    }
    for (const char* s : { "rmsnorm", "gather_rows", "logits_gemm", "logit_softcap" })
        want.push_back(s);
    CHECK_EQ(join(gemma4_w4_step({})), join(want));
}

TEST(a_gemma4_w4a8_step_without_the_fused_ops_keeps_the_chain_and_one_qkv_quantiser) {
    std::vector<std::string> want = { "embed_lookup" };
    for (int l = 0; l < 12; ++l) {
        const bool global = (l + 1) % 6 == 0;
        want.push_back("rmsnorm");
        want.push_back("quant_act_i8");
        for (int i = 0; i < (global ? 2 : 3); ++i) want.push_back("gemm_nt_q");
        for (const char* s : { "rmsnorm_p", "rmsnorm", "rmsnorm", "rope", "rope", "kv_store",
                               "attn_paged", "quant_act_i8", "gemm_nt_q", "rmsnorm", "add",
                               "rmsnorm", "quant_act_i8", "gemm_nt_q", "gelu_mul", "quant_act_i8",
                               "gemm_nt_q", "rmsnorm", "add", "scale" })
            want.push_back(s);
    }
    for (const char* s : { "rmsnorm", "gather_rows", "logits_gemm", "logit_softcap" })
        want.push_back(s);
    CHECK_EQ(join(gemma4_w4_step({ "rmsnorm_quant_i8", "qkv_norm_rope", "qkv_norm_rope_kv_store",
                                   "gelu_mul_quant_i8" })), join(want));
}

/* =============================== gemma4: the assistant (MTP) head =============================== */

namespace {
/* The draft passes the core stages for a head with no cache of its own: one row per drafting
 * sequence. Four sequences; the history pass marks every row as a draft row. */
static const int32_t kHeadRows[] = { 0, 1, 2, 3 };
RadBatch head_batch(int pass) {
    RadBatch b{};
    b.phase         = RAD_PHASE_DECODE;
    b.n_tok         = 4;
    b.n_seq         = 4;
    b.max_q_len     = 1;
    b.max_ctx_len   = 100;
    b.draft_pass    = pass;
    if (pass < 0) {
        b.n_out         = 4;
        b.out_ids       = kHeadRows;
        b.n_draft_out   = 4;
        b.draft_out_ids = kHeadRows;
    }
    return b;
}
}  /* namespace */

TEST(gemma4_declares_no_head_without_one_or_without_speculation) {
    {
        RadBuilder b;
        RadModelMeta meta = gemma4_meta();
        RadBuildCtx  ctx  = build_ctx();
        ctx.max_spec = 3;
        CHECK_OK(gemma4_bf16::declare(&b, &meta, &ctx));
        CHECK_EQ((int)b.drafter.kind, (int)RAD_DRAFT_NONE);
        CHECK(find_w(b, "mtp.pre_proj.weight") == nullptr);
    }
    {
        RadBuilder b;
        RadModelMeta meta = gemma4_draft_meta();
        RadBuildCtx  ctx  = build_ctx();      /* max_spec 0 */
        CHECK_OK(gemma4_bf16::declare(&b, &meta, &ctx));
        CHECK_EQ((int)b.drafter.kind, (int)RAD_DRAFT_NONE);
        CHECK(find_w(b, "mtp.pre_proj.weight") == nullptr);
        CHECK_EQ(count_op(b, "attn_paged"), 12);
    }
}

TEST(gemma4_assistant_is_a_serial_head_with_no_cache_of_its_own) {
    RadBuilder b;
    RadModelMeta meta = gemma4_draft_meta();
    RadBuildCtx  ctx  = build_ctx();
    ctx.max_spec = 3;
    CHECK_OK(gemma4_bf16::declare(&b, &meta, &ctx));

    CHECK_EQ((int)b.drafter.kind, (int)RAD_DRAFT_SERIAL);
    CHECK_EQ(b.drafter.depth, 3);
    CHECK_EQ(b.drafter_name, std::string("mtp"));
    CHECK_EQ((int)b.drafter.proposal, 0);         /* proposes through the sampler chain */
    CHECK(b.drafter_shared);
    CHECK_EQ(b.drafter_pos, gemma4_bf16::kHeadPosOffset);

    /* It binds no layer and writes no K or V; only the trunk's twelve bindings exist. */
    CHECK_EQ((int)b.binds.size(), 12);
    CHECK_EQ((int)b.kv_groups.size(), 2);

    /* Four head attention layers beside the trunk's twelve, none storing. */
    CHECK_EQ(count_op(b, "attn_paged"), 16);
    CHECK_EQ(count_op(b, "kv_store") + count_op(b, "qkv_norm_rope_kv_store"), 12);
    CHECK_EQ(count_op(b, "logit_softcap"), 1);    /* trunk only; head logits are not capped */
    CHECK_EQ(count_op(b, "logits_gemm"), 2);

    for (int l = 0; l < 4; ++l) {
        const RecOp* at = find_op(b, "attn_paged", 12 + l);
        REQUIRE(at != nullptr);
        const bool full = (l == 3);
        CHECK_EQ(pint(at, "head_dim"), full ? 512 : 256);
        CHECK_EQ(pint(at, "gqa"), full ? 8 : 2);
        CHECK_EQ(pint(at, "window"), full ? 0 : 1024);
        CHECK_EQ(pint(at, "causal"), 1);
        CHECK_NEAR(pflt(at, "scale"), 1.0, 1e-12);
        const RecParam* ql = param(at, "q_len");
        REQUIRE(ql != nullptr);
        CHECK_EQ(ql->ival, 1);                        /* one row per sequence: decode band only */
        CHECK_EQ(ql->ihi, 1);
    }

    /* Weights: q-only attention, the two projections and the head's own tied table. */
    const RecWeight* wq0 = find_w(b, "mtp.blk.0.attn_q.weight");
    const RecWeight* wq3 = find_w(b, "mtp.blk.3.attn_q.weight");
    REQUIRE(wq0 != nullptr); REQUIRE(wq3 != nullptr);
    CHECK_EQ(wq0->d.shape[0], 32 * 256); CHECK_EQ(wq0->d.shape[1], 1024);
    CHECK_EQ(wq3->d.shape[0], 32 * 512); CHECK_EQ(wq3->d.shape[1], 1024);
    const RecWeight* wo3 = find_w(b, "mtp.blk.3.attn_o.weight");
    REQUIRE(wo3 != nullptr);
    CHECK_EQ(wo3->d.shape[0], 1024); CHECK_EQ(wo3->d.shape[1], 32 * 512);
    CHECK(find_w(b, "mtp.blk.0.attn_k.weight") == nullptr);
    CHECK(find_w(b, "mtp.blk.0.attn_v.weight") == nullptr);
    const RecWeight* gu = find_w(b, "mtp.blk.1.ffn_gate_up.weight");
    REQUIRE(gu != nullptr);
    CHECK_EQ(gu->d.shape[0], 2 * 8192); CHECK_EQ(gu->d.shape[1], 1024);
    const RecWeight* pre  = find_w(b, "mtp.pre_proj.weight");
    const RecWeight* post = find_w(b, "mtp.post_proj.weight");
    REQUIRE(pre != nullptr); REQUIRE(post != nullptr);
    CHECK_EQ(pre->d.shape[0], 1024);  CHECK_EQ(pre->d.shape[1], 2 * 5376);
    CHECK_EQ(post->d.shape[0], 5376); CHECK_EQ(post->d.shape[1], 1024);
    CHECK_EQ(pre->d.shard, RAD_SHARD_NONE);
    const RecWeight* lm = find_w(b, "mtp.output.weight");
    REQUIRE(lm != nullptr);
    CHECK_EQ(lm->d.shape[0], 262144); CHECK_EQ(lm->d.shape[1], 1024);
    CHECK_EQ(lm->d.shard, RAD_SHARD_ROW);
    CHECK_EQ(lm->d.access, RAD_ACCESS_VOCAB);

    /* Checkpoint names merged under `draft.`: the head's table is its own embedding (no
     * fallback), and gate and up are fused like the trunk's. */
    const RecMap* mlm = find_map(b, "mtp.output.weight");
    REQUIRE(mlm != nullptr);
    CHECK_EQ(mlm->src[0], std::string("draft.model.embed_tokens.weight"));
    const RecMap* mgu = find_map(b, "mtp.blk.1.ffn_gate_up.weight");
    REQUIRE(mgu != nullptr);
    CHECK_EQ(mgu->mode, RAD_MAP_CONCAT);
    CHECK_EQ(mgu->src[0], std::string("draft.model.layers.1.mlp.gate_proj.weight"));
    CHECK_EQ(mgu->src[1], std::string("draft.model.layers.1.mlp.up_proj.weight"));
    const RecMap* mpre = find_map(b, "mtp.pre_proj.weight");
    REQUIRE(mpre != nullptr);
    CHECK_EQ(mpre->src[0], std::string("draft.pre_projection.weight"));

    /* The entry embeds through the trunk's table with the trunk's scale, sqrt(5376) rounded to
     * bf16 as the reference's embedding module holds it. */
    const RecOp* el = find_op(b, "embed_lookup", 1);
    REQUIRE(el != nullptr);
    CHECK_EQ(pint(el, "n_embd"), 5376);
    CHECK_NEAR(pflt(el, "mult"), 73.5, 1e-9);
    CHECK(el->w.size() == 1 && find_op(b, "embed_lookup", 0)->w == el->w);

    for (const auto& o : b.ops)
        if (o.resolved) CHECK(o.uses_declared);
    for (const auto& w : b.weights)
        CHECK(find_map(b, w.name) != nullptr);
}

TEST(gemma4_head_passes_read_the_last_trunk_layer_of_their_class) {
    RadBuilder b;
    RadModelMeta meta = gemma4_draft_meta();
    RadBuildCtx  ctx  = build_ctx();
    ctx.max_spec = 3;
    CHECK_OK(gemma4_bf16::declare(&b, &meta, &ctx));

    for (int pass : { -1, 2 }) {
        RadBatch batch = head_batch(pass);
        RadCtx c{ .b = &b, .batch = &batch };
        gemma4_bf16::step(&c, &batch);
        CHECK(c.step_fail.empty());

        std::vector<std::string> want;
        want.push_back(pass < 0 ? "gather_rows" : "cast");   /* the trunk's h or the head's h' */
        for (const char* s : { "embed_lookup", "cast", "gemm_nt" }) want.push_back(s);
        for (int l = 0; l < 4; ++l)
            for (const char* s : { "rmsnorm", "gemm_nt", "rmsnorm", "rope", "attn_paged", "gemm_nt",
                                   "rmsnorm", "add", "rmsnorm", "gemm_nt", "gelu_mul", "gemm_nt",
                                   "rmsnorm", "add", "scale" })
                want.push_back(s);
        for (const char* s : { "rmsnorm", "logits_gemm", "gemm_nt" }) want.push_back(s);
        CHECK_EQ(join(issued_ops(b, c)), join(want));

        /* Attention reads the trunk's cache: head layers 0..2 the last sliding trunk layer (10),
         * layer 3 the last full one (11). Groups: 1 sliding, 2 full. */
        int seen = 0;
        for (const auto& i : c.issues) {
            const RecOp* o = b.op_of(i.op);
            if (!o || o->op != "attn_paged") continue;
            REQUIRE(i.opd.size() > 1);
            CHECK_EQ((int)i.opd[1].kind, (int)RAD_OPK_KV);
            CHECK_EQ((int)i.opd[1].handle, seen < 3 ? 1 : 2);
            CHECK_EQ((long long)i.opd[1].offset, seen < 3 ? 10LL : 11LL);
            CHECK_EQ(i.n, 1);
            ++seen;
        }
        CHECK_EQ(seen, 4);
    }
}

TEST(gemma4_head_at_two_ranks_reduces_before_each_post_norm) {
    RadBuilder b;
    RadModelMeta meta = gemma4_draft_meta();
    RadBuildCtx  ctx  = build_ctx(0, 2);
    ctx.max_spec = 3;
    CHECK_OK(gemma4_bf16::declare(&b, &meta, &ctx));

    const RecWeight* wq0 = find_w(b, "mtp.blk.0.attn_q.weight");
    REQUIRE(wq0 != nullptr);
    CHECK_EQ(wq0->d.shape[0], 16 * 256);
    const RecWeight* lm = find_w(b, "mtp.output.weight");
    REQUIRE(lm != nullptr);
    CHECK_EQ(lm->d.shape[0], 131072);

    RadBatch batch = head_batch(-1);
    RadCtx c{ .b = &b, .batch = &batch, .world = 2 };
    gemma4_bf16::step(&c, &batch);
    CHECK(c.step_fail.empty());
    const std::vector<std::string> got = issued_ops(b, c);
    std::vector<std::string> want = { "gather_rows", "embed_lookup", "all_reduce", "cast", "gemm_nt" };
    for (int l = 0; l < 4; ++l)
        for (const char* s : { "rmsnorm", "gemm_nt", "rmsnorm", "rope", "attn_paged", "gemm_nt",
                               "all_reduce", "rmsnorm", "add", "rmsnorm", "gemm_nt", "gelu_mul",
                               "gemm_nt", "all_reduce", "rmsnorm", "add", "scale" })
            want.push_back(s);
    for (const char* s : { "rmsnorm", "logits_gemm", "gemm_nt" }) want.push_back(s);
    CHECK_EQ(join(got), join(want));
}

TEST(gemma4_head_refuses_a_history_pass_shaped_for_a_cache_of_its_own) {
    RadBuilder b;
    RadModelMeta meta = gemma4_draft_meta();
    RadBuildCtx  ctx  = build_ctx();
    ctx.max_spec = 3;
    CHECK_OK(gemma4_bf16::declare(&b, &meta, &ctx));
    RadBatch batch = head_batch(-1);
    batch.n_draft_out = 1;                 /* a history pass with non-drafting rows */
    RadCtx c{ .b = &b, .batch = &batch };
    gemma4_bf16::step(&c, &batch);
    CHECK(!c.step_fail.empty());
    CHECK(c.issues.empty());
}

TEST(gemma4_probe_names_the_heads_operating_depth) {
    RadArchProbe p{};
    RadModelMeta with = gemma4_draft_meta();
    CHECK_OK(gemma4_bf16::probe(&with, &p));
    CHECK_EQ(p.draft_depth, gemma4_bf16::kHeadDepth);
    CHECK_EQ(p.draft_depth_fixed, 0);
    CHECK_EQ(p.chain_pays, 0);   /* chained launches never measured with the head */
    RadArchProbe q{};
    RadModelMeta without = gemma4_meta();
    CHECK_OK(gemma4_bf16::probe(&without, &q));
    CHECK_EQ(q.draft_depth, 0);
}

/* The 12B's assistant: the same head under the name Gemma4UnifiedAssistantForCausalLM, width
 * 1024 over a 3840 trunk, 16 q heads over the trunk's 8 sliding and one global KV head. */
const char* k_gem12d_keys[] = {
    "model_type", "sliding_window", "global_head_dim", "num_global_key_value_heads",
    "rope_parameters.sliding_attention.rope_theta", "rope_parameters.full_attention.rope_theta",
    "rope_parameters.full_attention.partial_rotary_factor", "num_kv_shared_layers",
    "final_logit_softcapping", "attention_k_eq_v", "hidden_size_per_layer_input", "layer_types",
    "draft.architectures", "draft.backbone_hidden_size", "draft.use_ordered_embeddings",
    "draft.text_config.hidden_size", "draft.text_config.num_hidden_layers",
    "draft.text_config.layer_types", "draft.text_config.num_attention_heads",
    "draft.text_config.num_key_value_heads", "draft.text_config.num_global_key_value_heads",
    "draft.text_config.head_dim", "draft.text_config.global_head_dim",
    "draft.text_config.intermediate_size", "draft.text_config.sliding_window",
    "draft.text_config.vocab_size", "draft.text_config.rms_norm_eps",
    "draft.text_config.rope_parameters.sliding_attention.rope_theta",
    "draft.text_config.rope_parameters.full_attention.rope_theta",
    "draft.text_config.rope_parameters.full_attention.partial_rotary_factor",
};
std::vector<const char*> gem12d_vals() {
    std::vector<const char*> v(std::begin(k_gem12_vals), std::end(k_gem12_vals));
    for (const char* s : { "Gemma4UnifiedAssistantForCausalLM", "3840", "0", "1024", "4",
                           "sliding_attention sliding_attention sliding_attention full_attention",
                           "16", "8", "1", "256", "512", "8192", "1024", "262144", "1e-06", "10000",
                           "1000000", "0.25" })
        v.push_back(s);
    return v;
}

/* Declared at one, two and four ranks: the head's full layer is gqa 16, 8 and 4 over the trunk's
 * one (replicated) global KV head, its sliding layers gqa 2. A pass reads layers 10 and 11. A head
 * stating another global KV count than the trunk's is still refused. */
TEST(the_gemma4_12b_assistant_is_declared_at_one_two_and_four_ranks) {
    const std::vector<const char*> vals = gem12d_vals();
    REQUIRE_EQ(vals.size(), sizeof(k_gem12d_keys) / sizeof(k_gem12d_keys[0]));
    for (int world : { 1, 2, 4 }) {
        for (int rank : { 0, world - 1 }) {
            RadBuilder b;
            RadModelMeta meta = gemma4_12b_meta();
            meta.n_kv = (int)vals.size(); meta.kv_key = k_gem12d_keys; meta.kv_val = vals.data();
            RadBuildCtx ctx = build_ctx(rank, world);
            ctx.max_spec = 3;
            CHECK_OK(gemma4_bf16::declare(&b, &meta, &ctx));
            CHECK_EQ((int)b.drafter.kind, (int)RAD_DRAFT_SERIAL);
            CHECK_EQ(b.drafter.depth, 3);
            CHECK_EQ(count_op(b, "attn_paged"), 16);
            const int64_t nq = 16 / world;
            for (int l = 0; l < 4; ++l) {
                const RecOp* at = find_op(b, "attn_paged", 12 + l);
                REQUIRE(at != nullptr);
                CHECK_EQ(pint(at, "n_head"), nq);
                CHECK_EQ(pint(at, "head_dim"), l == 3 ? 512 : 256);
                CHECK_EQ(pint(at, "gqa"), l == 3 ? nq : 2);
            }
            const RecWeight* wq3 = find_w(b, "mtp.blk.3.attn_q.weight");
            const RecWeight* pre = find_w(b, "mtp.pre_proj.weight");
            const RecWeight* post = find_w(b, "mtp.post_proj.weight");
            REQUIRE(wq3 && pre && post);
            CHECK_EQ(wq3->d.shape[0], nq * 512); CHECK_EQ(wq3->d.shape[1], 1024);
            CHECK_EQ(pre->d.shape[0], 1024);     CHECK_EQ(pre->d.shape[1], 2 * 3840);
            CHECK_EQ(post->d.shape[0], 3840);    CHECK_EQ(post->d.shape[1], 1024);
            const RecMap* mpre = find_map(b, "mtp.pre_proj.weight");
            REQUIRE(mpre != nullptr);
            CHECK_EQ(mpre->src[0], std::string("draft.pre_projection.weight"));

            RadBatch batch = head_batch(-1);
            RadCtx c; c.b = &b; c.rank = rank; c.world = world; c.batch = &batch;
            gemma4_bf16::step(&c, &batch);
            CHECK(c.step_fail.empty());
            int seen = 0;
            for (const auto& i : c.issues) {
                const RecOp* o = b.op_of(i.op);
                if (!o || o->op != "attn_paged") continue;
                REQUIRE(i.opd.size() > 1);
                CHECK_EQ((int)i.opd[1].handle, seen < 3 ? 1 : 2);
                CHECK_EQ((long long)i.opd[1].offset, seen < 3 ? 10LL : 11LL);
                ++seen;
            }
            CHECK_EQ(seen, 4);
        }
    }
    std::vector<const char*> two = gem12d_vals();
    two[20] = "2";   /* draft.text_config.num_global_key_value_heads */
    for (int world : { 1, 2 }) {
        RadBuilder b;
        RadModelMeta meta = gemma4_12b_meta();
        meta.n_kv = (int)two.size(); meta.kv_key = k_gem12d_keys; meta.kv_val = two.data();
        RadBuildCtx ctx = build_ctx(0, world);
        ctx.max_spec = 3;
        CHECK_EQ(stderr_of_rc([&] { return gemma4_bf16::declare(&b, &meta, &ctx); }),
                 (int)RAD_E_INVAL);
    }
    RadArchProbe p{};
    RadModelMeta with = gemma4_12b_meta();
    with.n_kv = (int)vals.size(); with.kv_key = k_gem12d_keys; with.kv_val = vals.data();
    CHECK_OK(gemma4_bf16::probe(&with, &p));
    CHECK_EQ(p.draft_depth, gemma4_bf16::kHeadDepth);
}

/* ===================== gemma4: the 26B-A4B, a dense and a routed arm side by side ===================== */

namespace {

/* gemma-4-26B-A4B-it's text geometry cut to six layers (five sliding then one full, the model's
 * 5:1) with the routed arm on. Keys are the checkpoint's flattened text_config, as arch/gemma4
 * reads them; quant is empty, the container this plugin claims. */
const char* k_g4moe_keys[] = {
    "hidden_size", "num_attention_heads", "num_key_value_heads", "head_dim", "global_head_dim",
    "num_global_key_value_heads", "attention_k_eq_v", "vocab_size", "intermediate_size",
    "rms_norm_eps", "sliding_window", "final_logit_softcapping", "hidden_activation", "layer_types",
    "rope_parameters.sliding_attention.rope_theta", "rope_parameters.sliding_attention.rope_type",
    "rope_parameters.full_attention.rope_theta", "rope_parameters.full_attention.rope_type",
    "rope_parameters.full_attention.partial_rotary_factor", "enable_moe_block", "num_experts",
    "top_k_experts", "moe_intermediate_size",
};
const char* k_g4moe_vals[] = {
    "2816", "16", "8", "256", "512",
    "2", "true", "262144", "2112",
    "1e-06", "1024", "30.0", "gelu_pytorch_tanh",
    "[\"sliding_attention\", \"sliding_attention\", \"sliding_attention\", \"sliding_attention\", "
    "\"sliding_attention\", \"full_attention\"]",
    "10000.0", "default",
    "1000000.0", "proportional",
    "0.25", "true", "128",
    "8", "704",
};
static_assert(sizeof(k_g4moe_keys) == sizeof(k_g4moe_vals), "one value a key");

RadModelMeta gemma4_moe_meta() {
    RadModelMeta m{};
    m.arch_id     = "gemma4";
    m.name        = "test-gemma4-26b-a4b";
    m.quant       = "";
    m.n_layers    = 6;
    m.n_embd      = 2816;
    m.n_head      = 16;
    m.n_head_kv   = 8;
    m.head_dim    = 256;
    m.n_ff        = 2112;
    m.n_vocab     = 262144;
    m.n_ctx_train = 262144;
    m.rms_eps     = 1e-6f;
    m.n_kv        = (int)(sizeof(k_g4moe_keys) / sizeof(k_g4moe_keys[0]));
    m.kv_key      = k_g4moe_keys;
    m.kv_val      = k_g4moe_vals;
    return m;
}

int count_resolved(const RadBuilder& b, const std::string& name) {
    int n = 0;
    for (const auto& o : b.ops) if (o.op == name && o.resolved) ++n;
    return n;
}

}  /* namespace */

TEST(a_gemma4_moe_trunk_declares_both_arms_and_the_joins) {
    RadBuilder b;
    RadModelMeta meta = gemma4_moe_meta();
    RadBuildCtx  ctx  = build_ctx();
    CHECK_OK(gemma4::declare(&b, &meta, &ctx));

    /* five sliding layers read q from the fused row (attn_paged_qrow); the full one attn_paged */
    CHECK_EQ(count_op(b, "attn_paged_qrow"), 5);
    CHECK_EQ(count_op(b, "attn_paged"),      1);
    CHECK_EQ(count_op(b, "kv_store"),   6);
    /* Per layer, one join after attention and one after the two feed-forward arms. */
    CHECK_EQ(count_resolved(b, "norm_add_norm"),  6);
    CHECK_EQ(count_resolved(b, "join_add_scale"), 6);
    /* The routed arm: experts are bf16 where the container has no encoding for them. */
    CHECK(count_op(b, "moe_gemm") > 0);
    CHECK_EQ(count_op(b, "moe_gemm_q"), 0);
    CHECK_EQ(count_op(b, "logit_softcap"), 1);
    CHECK_EQ(count_op(b, "all_reduce"),    0);   /* world 1 */

    for (const auto& o : b.ops)
        if (o.resolved) CHECK(o.uses_declared);
    for (const auto& w : b.weights)
        CHECK(find_map(b, w.name) != nullptr);
}

/* The sliding group is RAD_KV_FULL with the window on the attention op, since a window group is
 * not prefix-cached (arch/gemma4/gemma4.cpp, the KV groups). */
TEST(gemma4_moe_kv_groups_are_both_full_and_the_window_rides_the_op) {
    RadBuilder b;
    RadModelMeta meta = gemma4_moe_meta();
    RadBuildCtx  ctx  = build_ctx();
    CHECK_OK(gemma4::declare(&b, &meta, &ctx));

    REQUIRE((int)b.kv_groups.size() == 2);
    for (const auto& g : b.kv_groups) {
        CHECK_EQ((int)g.d.kind, RAD_KV_FULL);
        CHECK_EQ(g.d.window, 0);
    }
    const RecOp* sl = find_op(b, "attn_paged_qrow", 0);
    REQUIRE(sl != nullptr);
    CHECK_EQ(pint(sl, "head_dim"), 256);
    CHECK_EQ(pint(sl, "window"),   1024);
    const RecOp* fu = find_op(b, "attn_paged", 0);
    REQUIRE(fu != nullptr);
    CHECK_EQ(pint(fu, "head_dim"), 512);
    CHECK_EQ(pint(fu, "gqa"),      8);
    CHECK_EQ(pint(fu, "window"),   0);
}

/* Proportional RoPE is not a partial rotary: full layers rotate the whole 512-wide head as NeoX
 * pairs (j, j + 256), with frequencies past pair 63 removed by the YaRN ramp. rotary_dim 128 would
 * pair (j, j + 64), which is wrong. */
TEST(gemma4_full_rope_is_the_whole_head_with_the_frequencies_past_64_pairs_cut) {
    RadBuilder b;
    RadModelMeta meta = gemma4_moe_meta();
    RadBuildCtx  ctx  = build_ctx();
    CHECK_OK(gemma4::declare(&b, &meta, &ctx));

    int full = 0;
    for (const auto& o : b.ops) {
        if (o.op != "rope" || pint(&o, "head_dim") != 512) continue;
        ++full;
        CHECK_EQ(pint(&o, "rotary_dim"), 512);
        CHECK_EQ(pstr(&o, "mode"), std::string("neox"));
        CHECK_NEAR(pflt(&o, "theta"),     1e6, 1.0);
        CHECK_NEAR(pflt(&o, "yarn_low"),  63.5, 1e-9);
        CHECK_NEAR(pflt(&o, "yarn_high"), 64.0, 1e-9);
        CHECK(pflt(&o, "yarn_factor") >= 1e30);
    }
    CHECK(full > 0);
}

/* Where no kernel library serves a join, the plugin declares and issues the rmsnorm / add chain;
 * libref deliberately has no row for the joins so this path stays reachable (docs/OPS.md). */
TEST(gemma4_falls_back_to_the_chain_where_no_join_resolves) {
    std::vector<std::string> fused, chain;
    for (int refuse = 0; refuse < 2; ++refuse) {
        RadBuilder b;
        if (refuse) { b.refuse.insert("norm_add_norm"); b.refuse.insert("join_add_scale"); }
        RadModelMeta meta = gemma4_moe_meta();
        RadBuildCtx  ctx  = build_ctx();
        CHECK_OK(gemma4::declare(&b, &meta, &ctx));

        RadBatch batch = decode_batch();
        RadCtx c{ .b = &b, .batch = &batch };
        gemma4::step(&c, &batch);
        CHECK_LINT(b, &c);
        CHECK(c.step_fail.empty());
        (refuse ? chain : fused) = issued_ops(b, c);
    }
    CHECK_EQ(count_issued(fused, "norm_add_norm"),  6);
    CHECK_EQ(count_issued(fused, "join_add_scale"), 6);
    CHECK_EQ(count_issued(chain, "norm_add_norm"),  0);
    CHECK_EQ(count_issued(chain, "join_add_scale"), 0);
    for (const auto* v : { &fused, &chain }) {
        CHECK_EQ(count_issued(*v, "attn_paged_qrow"), 5);
        CHECK_EQ(count_issued(*v, "attn_paged"),      1);
    }
    /* The chain is longer by the norms and adds the joins fold in. */
    CHECK(count_issued(chain, "rmsnorm") > count_issued(fused, "rmsnorm"));
    CHECK(count_issued(chain, "add") > count_issued(fused, "add"));
}

/* Both Gemma 4 plugins export the same reply-format declaration. */
TEST(both_gemma4_plugins_export_one_reply_format) {
    RadModelMeta moe = gemma4_moe_meta(), dense = gemma4_meta();
    CHECK(gemma4::chat_format(&moe) == rad::arch::gemma4_chat_format());
    CHECK(gemma4_bf16::chat_format(&dense) == rad::arch::gemma4_chat_format());
}

/* ================== gemma4 + DFlash: the drafter's taps, live where they are written ================== */

namespace {

/* The MoE trunk above with z-lab's DFlash drafter merged: five layers (four sliding, one full)
 * reading the trunk at layers 1, 3 and 5. */
std::vector<const char*> g4df_keys() {
    std::vector<const char*> k(std::begin(k_g4moe_keys), std::end(k_g4moe_keys));
    for (const char* s : { "draft.architectures", "draft.num_hidden_layers", "draft.head_dim",
                           "draft.num_attention_heads", "draft.num_key_value_heads",
                           "draft.intermediate_size", "draft.rms_norm_eps", "draft.rope_theta",
                           "draft.hidden_size", "draft.vocab_size", "draft.block_size",
                           "draft.dflash_config.target_layer_ids",
                           "draft.dflash_config.mask_token_id", "draft.layer_types",
                           "draft.sliding_window" })
        k.push_back(s);
    return k;
}
std::vector<const char*> g4df_vals() {
    std::vector<const char*> v(std::begin(k_g4moe_vals), std::end(k_g4moe_vals));
    for (const char* s : { "[\"DFlashDraftModel\"]", "5", "128", "32", "8", "5632", "1e-06",
                           "1000000.0", "2816", "262144", "16", "[1, 3, 5]", "4",
                           "[\"sliding_attention\", \"sliding_attention\", \"sliding_attention\", "
                           "\"sliding_attention\", \"full_attention\"]",
                           "2048" })
        v.push_back(s);
    return v;
}

int buf_named(const RadBuilder& b, const char* name) {
    for (size_t i = 0; i < b.bufs.size(); ++i)
        if (b.bufs[i].name == name) return (int)i + 1;
    return 0;
}

}  /* namespace */

/* DFlash proposes a block in one pass, so the probe's depth is the trained block size minus the
 * anchor, and fixed. Without a drafter, or with DFlash2 (not served by this plugin), it is 0. */
TEST(gemma4_probe_names_the_dflash_blocks_depth) {
    std::vector<const char*> keys = g4df_keys(), vals = g4df_vals();
    RadModelMeta meta = gemma4_moe_meta();
    meta.n_kv   = (int)keys.size();
    meta.kv_key = keys.data();
    meta.kv_val = vals.data();
    RadArchProbe p{};
    CHECK_OK(gemma4::probe(&meta, &p));
    CHECK_EQ(p.draft_depth, 15);
    CHECK_EQ(p.draft_depth_fixed, 1);
    CHECK_EQ(p.chain_pays, 1);   /* chained launches measured a gain with DFlash */

    for (size_t i = 0; i < keys.size(); ++i)
        if (!std::strcmp(keys[i], "draft.architectures")) vals[i] = "[\"DFlash2DraftModel\"]";
    meta.kv_val = vals.data();
    RadArchProbe q{};
    CHECK_OK(gemma4::probe(&meta, &q));
    CHECK_EQ(q.draft_depth, 0);

    RadModelMeta plain = gemma4_moe_meta();
    RadArchProbe r{};
    CHECK_OK(gemma4::probe(&plain, &r));
    CHECK_EQ(r.draft_depth, 0);
}

/* Each tap is declared where it is issued. The buffer planner takes liveness from declaration
 * order, so `dflash_src` is live from its first declared write; a tap declared after the trunk but
 * issued inside it would let the plan alias it with `moe_edn`, which every MoE layer writes,
 * silently corrupting what the drafter reads. The two live ranges must overlap. */
TEST(gemma4_dflash_taps_are_live_from_the_layer_that_writes_them) {
    const std::vector<const char*> keys = g4df_keys(), vals = g4df_vals();
    RadModelMeta meta = gemma4_moe_meta();
    meta.n_kv   = (int)keys.size();
    meta.kv_key = keys.data();
    meta.kv_val = vals.data();
    RadBuilder b;
    RadBuildCtx ctx = build_ctx();
    ctx.max_spec = 15;
    CHECK_OK(gemma4::declare(&b, &meta, &ctx));

    const int src = buf_named(b, "dflash_src"), edn = buf_named(b, "moe_edn");
    REQUIRE(src > 0 && edn > 0);
    int first_src = -1, last_edn = -1;
    for (size_t i = 0; i < b.ops.size(); ++i)
        for (rad_buf w : b.ops[i].writes) {
            if ((int)w == src && first_src < 0) first_src = (int)i;
            if ((int)w == edn) last_edn = (int)i;
        }
    REQUIRE(first_src >= 0 && last_edn >= 0);
    CHECK(first_src < last_edn);

    /* A trunk step writes each tap once: three copies into `dflash_src`. */
    RadBatch batch = decode_batch();
    RadCtx c{ .b = &b, .batch = &batch };
    gemma4::step(&c, &batch);
    CHECK_LINT(b, &c);
    CHECK(c.step_fail.empty());
    int taps = 0;
    for (const auto& i : c.issues) {
        const RecOp* o = b.op_of(i.op);
        if (o && std::find(o->writes.begin(), o->writes.end(), (rad_buf)src) != o->writes.end())
            ++taps;
    }
    CHECK_EQ(taps, 3);
}

/* Sliding attention reads q in place in the fused projection row where attn_paged_qrow is served,
 * and lifts q into its own buffer for attn_paged where it is not. */
TEST(gemma4_sliding_attention_reads_q_in_the_fused_row) {
    /* Served: attn_paged_qrow reads the slice and nothing is lifted. Refused: q is lifted into q_s
     * for attn_paged. attn_paged never gets the slice, since its kernel may read q only dense. */
    for (int refuse = 0; refuse < 2; ++refuse) {
        RadBuilder b;
        if (refuse) b.refuse.insert("attn_paged_qrow");
        RadModelMeta meta = gemma4_moe_meta();
        RadBuildCtx  ctx  = build_ctx();
        CHECK_OK(gemma4::declare(&b, &meta, &ctx));
        const int qkv = buf_named(b, "qkv_s"), qs = buf_named(b, "q_s");
        REQUIRE(qkv > 0);
        CHECK_EQ(qs > 0, refuse == 1);
        auto reads = [](const RecOp& o, int buf) {
            return buf > 0 && std::find(o.reads.begin(), o.reads.end(), (rad_buf)buf) != o.reads.end();
        };
        int qrow = 0, paged_slice = 0, paged_lifted = 0;
        for (const auto& o : b.ops) {
            if (!o.resolved) continue;
            if (o.op == "attn_paged_qrow" && reads(o, qkv)) ++qrow;
            if (o.op == "attn_paged" && reads(o, qkv)) ++paged_slice;
            if (o.op == "attn_paged" && reads(o, qs)) ++paged_lifted;
        }
        const int sliding = refuse ? paged_lifted : qrow;
        CHECK(sliding > 0);
        CHECK_EQ(refuse ? qrow : paged_lifted, 0);
        CHECK_EQ(paged_slice, 0);
        CHECK_EQ(count_op(b, "cast"), refuse ? sliding : 0);   /* the lifts (no drafter taps) */

        RadBatch batch = decode_batch();
        RadCtx c{ .b = &b, .batch = &batch };
        gemma4::step(&c, &batch);
        CHECK_LINT(b, &c);
        CHECK(c.step_fail.empty());
        const std::vector<std::string> issued = issued_ops(b, c);
        CHECK_EQ(count_issued(issued, "attn_paged_qrow"), refuse ? 0 : sliding);
        CHECK_EQ(count_issued(issued, "cast"), refuse ? sliding : 0);
        for (const auto& o : b.ops)
            if (o.resolved) CHECK(o.uses_declared);
    }
}

/* The feed-forward join writes the next layer's input norm. With joins served, the only rmsnorm
 * from residual `x` into `h` is layer 0's, the last join produces the final norm, and every join
 * writes `h`. Refused, the chain declares them all. */
TEST(gemma4_feed_forward_join_writes_the_next_input_norm) {
    for (int refuse = 0; refuse < 2; ++refuse) {
        RadBuilder b;
        if (refuse) { b.refuse.insert("norm_add_norm"); b.refuse.insert("join_add_scale"); }
        RadModelMeta meta = gemma4_moe_meta();
        RadBuildCtx  ctx  = build_ctx();
        CHECK_OK(gemma4::declare(&b, &meta, &ctx));
        const int x = buf_named(b, "x"), h = buf_named(b, "h");
        REQUIRE(x > 0 && h > 0);
        int x_to_h = 0, joins_to_h = 0;
        for (const auto& o : b.ops) {
            if (!o.resolved) continue;
            const bool rx = std::find(o.reads.begin(), o.reads.end(), (rad_buf)x) != o.reads.end();
            const bool wh = std::find(o.writes.begin(), o.writes.end(), (rad_buf)h) != o.writes.end();
            if (o.op == "rmsnorm" && rx && wh) ++x_to_h;
            if (o.op == "join_add_scale" && wh) ++joins_to_h;
        }
        /* fused: layer 0's input norm. Chained: six input norms, six pre-feedforward norms and the
         * final norm. */
        CHECK_EQ(x_to_h, refuse ? 13 : 1);
        CHECK_EQ(joins_to_h, refuse ? 0 : 6);

        RadBatch batch = decode_batch();
        RadCtx c{ .b = &b, .batch = &batch };
        gemma4::step(&c, &batch);
        CHECK_LINT(b, &c);
        CHECK(c.step_fail.empty());
        const std::vector<std::string> issued = issued_ops(b, c);
        CHECK_EQ(count_issued(issued, "join_add_scale"), refuse ? 0 : 6);
        CHECK_EQ(count_issued(issued, "logits_gemm"), 1);
    }
}

/* At decode heights the router GEMM, top-k and sort are one launch (libr4d's
 * router_gemm_topk_scatter); if refused, router_topk_scatter follows the router GEMM; if both are
 * refused, three separate ops. The routing buffers are the same in all cases. */
TEST(gemma4_routes_a_decode_step_in_one_launch) {
    for (int refuse = 0; refuse < 3; ++refuse) {
        RadBuilder b;
        if (refuse >= 1) b.refuse.insert("router_gemm_topk_scatter");
        if (refuse >= 2) b.refuse.insert("router_topk_scatter");
        RadModelMeta meta = gemma4_moe_meta();
        RadBuildCtx  ctx  = build_ctx();
        CHECK_OK(gemma4::declare(&b, &meta, &ctx));
        RadBatch batch = decode_batch();
        RadCtx c{ .b = &b, .batch = &batch };
        gemma4::step(&c, &batch);
        CHECK_LINT(b, &c);
        CHECK(c.step_fail.empty());
        const std::vector<std::string> issued = issued_ops(b, c);
        CHECK_EQ(count_issued(issued, "router_gemm_topk_scatter"), refuse == 0 ? 6 : 0);
        CHECK_EQ(count_issued(issued, "router_topk_scatter"), refuse == 1 ? 6 : 0);
        CHECK_EQ(count_issued(issued, "router_topk"), refuse == 2 ? 6 : 0);
        CHECK_EQ(count_issued(issued, "moe_scatter"), refuse == 2 ? 6 : 0);
        /* the per-expert scale and gather run whichever routing form was used */
        CHECK_EQ(count_issued(issued, "expert_scale"), 6);
        CHECK_EQ(count_issued(issued, "moe_gather"), 6);
    }
}

/* The per-expert scale is one launch where `expert_scale` is served, else a table lookup and a
 * multiply over the same buffers. */
TEST(gemma4_scales_the_routing_weights_in_one_launch) {
    for (int refuse = 0; refuse < 2; ++refuse) {
        RadBuilder b;
        if (refuse) b.refuse.insert("expert_scale");
        RadModelMeta meta = gemma4_moe_meta();
        RadBuildCtx  ctx  = build_ctx();
        CHECK_OK(gemma4::declare(&b, &meta, &ctx));
        RadBatch batch = decode_batch();
        RadCtx c{ .b = &b, .batch = &batch };
        gemma4::step(&c, &batch);
        CHECK_LINT(b, &c);
        CHECK(c.step_fail.empty());
        const std::vector<std::string> issued = issued_ops(b, c);
        CHECK_EQ(count_issued(issued, "expert_scale"), refuse ? 0 : 6);
        CHECK_EQ(count_issued(issued, "embed_lookup"), refuse ? 1 + 6 : 1);   /* 1: the token embedding */
        CHECK_EQ(count_issued(issued, "mul"), refuse ? 6 : 0);
        for (const auto& o : b.ops)
            if (o.resolved) CHECK(o.uses_declared);
    }
}

/* The drafter's head reads the container's block-fp8 copy of the target's table
 * (`dflash.draft_head.weight`) through quant_act_fp8 and gemm_nt_q where present, else the bf16
 * table through gemm_nt. The copy is only declared when present, so older containers are served
 * unchanged. */
TEST(gemma4_dflash_head_reads_the_fp8_copy_where_the_container_holds_one) {
    const std::vector<const char*> keys = g4df_keys(), vals = g4df_vals();
    for (int fp8 = 0; fp8 < 2; ++fp8) {
        RadModelMeta meta = gemma4_moe_meta();
        meta.n_kv   = (int)keys.size();
        meta.kv_key = keys.data();
        meta.kv_val = vals.data();
        RadBuilder b;
        if (fp8)
            b.encs = { { "dflash.draft_head", rad_enc_affine(RAD_F8E4M3, RAD_BF16, 128, 128) } };
        RadBuildCtx ctx = build_ctx();
        ctx.max_spec = 15;
        CHECK_OK(gemma4::declare(&b, &meta, &ctx));
        CHECK_EQ(find_w(b, "dflash.draft_head.weight") != nullptr, fp8 == 1);

        const int dlog = buf_named(b, "df_dlog"), selh = buf_named(b, "df_selh");
        REQUIRE(dlog > 0 && selh > 0);
        const RecOp* head = nullptr;
        for (const auto& o : b.ops)
            if (o.resolved &&
                std::find(o.writes.begin(), o.writes.end(), (rad_buf)dlog) != o.writes.end())
                head = &o;
        REQUIRE(head != nullptr);
        CHECK_EQ(head->op, std::string(fp8 ? "gemm_nt_q" : "gemm_nt"));
        const bool reads_selh =
            std::find(head->reads.begin(), head->reads.end(), (rad_buf)selh) != head->reads.end();
        CHECK_EQ(reads_selh, fp8 == 0);

        /* a draft pass issues it */
        RadBatch batch = decode_batch();
        batch.draft_pass = 1;
        RadCtx c{ .b = &b, .batch = &batch };
        gemma4::step(&c, &batch);
        CHECK(c.step_fail.empty());
        int head_issues = 0;
        for (const auto& i : c.issues)
            if (b.op_of(i.op) == head) ++head_issues;
        CHECK_EQ(head_issues, 1);
    }
}

/* The drafter fuses residual add, norm and quantiser into `rmsnorm_quant_fp8`: ten per draft pass
 * over five layers (each layer's two inputs; layer 0's attention input takes x as the embedding
 * left it), leaving one `add`, the last layer's, before the final norm. Refused: two adds and two
 * quantisers of x per layer. */
TEST(gemma4_dflash_folds_the_residual_add_norm_and_quantiser_into_one_launch) {
    const std::vector<const char*> keys = g4df_keys(), vals = g4df_vals();
    for (int refuse = 0; refuse < 2; ++refuse) {
        RadModelMeta meta = gemma4_moe_meta();
        meta.n_kv   = (int)keys.size();
        meta.kv_key = keys.data();
        meta.kv_val = vals.data();
        RadBuilder b;
        if (refuse) b.refuse.insert("rmsnorm_quant_fp8");
        RadBuildCtx ctx = build_ctx();
        ctx.max_spec = 15;
        CHECK_OK(gemma4::declare(&b, &meta, &ctx));

        RadBatch batch = decode_batch();
        batch.draft_pass = 1;
        RadCtx c{ .b = &b, .batch = &batch };
        gemma4::step(&c, &batch);
        CHECK(c.step_fail.empty());
        const std::vector<std::string> ops = issued_ops(b, c);
        CHECK_EQ(count_issued(ops, "rmsnorm_quant_fp8"), refuse ? 0 : 10);
        CHECK_EQ(count_issued(ops, "add"), refuse ? 10 : 1);
        /* chain: x quantised twice per layer; attention output quantised once per layer always */
        CHECK_EQ(count_issued(ops, "quant_act_fp8"), refuse ? 15 : 5);
        if (refuse) continue;

        /* the delta then the residual x past layer 0; layer 0 reads x and adds nothing */
        const uint32_t x = (uint32_t)buf_named(b, "df_x"), h = (uint32_t)buf_named(b, "df_h");
        int k = 0;
        for (const auto& i : c.issues) {
            const RecOp* o = b.op_of(i.op);
            if (!o || o->op != "rmsnorm_quant_fp8") continue;
            REQUIRE(i.opd.size() == 6);
            if (k++ == 0) {
                CHECK_EQ(i.opd[0].handle, x);
                CHECK_EQ((int)i.opd[1].kind, (int)RAD_OPK_NONE);
            } else {
                CHECK_EQ(i.opd[0].handle, h);
                CHECK_EQ(i.opd[1].handle, x);
            }
        }
    }
}

/* ============ gemma4: the prefill overlap -- two slices, the reductions on lane 1 ============ */

namespace {

/* The elements [lo, hi) of its buffer an operand can reach, in whole rows at the declared width.
 * False for a non-buffer operand. */
bool reach(const RadBuilder& b, const RadOperand& o, rad_buf* buf, int64_t* lo, int64_t* hi) {
    if (o.kind != RAD_OPK_BUF || o.handle == 0 || o.handle > b.bufs.size()) return false;
    const RadBufDecl& d = b.bufs[o.handle - 1].d;
    int64_t pitch = 1;
    for (uint32_t i = 1; i < d.rank; ++i) pitch *= d.shape[i];
    *buf = o.handle;
    *lo  = o.offset - o.offset % pitch;
    *hi  = *lo + (o.rows > 0 ? o.rows : d.shape[0]) * pitch;
    return true;
}

/* Whether issue a runs before issue b (a < b): on one lane by issue order; across lanes only via a
 * join from a's lane to b's issued between them. */
bool ordered(const RadCtx& c, size_t a, size_t b) {
    const int la = c.issues[a].lane, lb = c.issues[b].lane;
    if (la == lb) return true;
    for (const RecJoin& j : c.joins)
        if (j.from == la && j.to == lb && j.at > a && j.at <= b && a < j.upto) return true;   /* upto: a lane mark's reach */
    return false;
}

/* Pairs of unordered issues on different lanes that reach a common element. Every operand counts
 * as read and written, so this can only over-count. */
int races(const RadBuilder& b, const RadCtx& c) {
    int n = 0;
    for (size_t i = 0; i < c.issues.size(); ++i)
        for (size_t j = i + 1; j < c.issues.size(); ++j) {
            if (ordered(c, i, j)) continue;
            bool meet = false;
            for (const RadOperand& p : c.issues[i].opd)
                for (const RadOperand& q : c.issues[j].opd) {
                    rad_buf bp = 0, bq = 0;
                    int64_t pl = 0, ph = 0, ql = 0, qh = 0;
                    if (reach(b, p, &bp, &pl, &ph) && reach(b, q, &bq, &ql, &qh) && bp == bq &&
                        pl < qh && ql < ph)
                        meet = true;
                }
            n += meet ? 1 : 0;
        }
    return n;
}

/* One prompt of T tokens, sampling its last. */
RadBatch one_prompt(int64_t T, const int32_t* out) {
    RadBatch b{};
    b.phase       = RAD_PHASE_PREFILL;
    b.n_tok       = T;
    b.n_seq       = 1;
    b.max_q_len   = T;
    b.max_ctx_len = T;
    b.n_out       = 1;
    b.out_ids     = out;
    return b;
}

/* Rows issued, summed by op: a slice's n is its rows; RAD_N_BATCH counts as T. */
std::map<std::string, int64_t> rows_by_op(const RadBuilder& b, const RadCtx& c, int64_t T) {
    std::map<std::string, int64_t> w;
    for (const auto& i : c.issues) {
        const RecOp* o = b.op_of(i.op);
        w[o ? o->op : "<null>"] += i.n < 0 ? T : i.n;
    }
    return w;
}

/* The n of each issue of one op, in issue order. */
std::vector<int64_t> ns_of(const RadBuilder& b, const RadCtx& c, const char* op) {
    std::vector<int64_t> v;
    for (const auto& i : c.issues) {
        const RecOp* o = b.op_of(i.op);
        if (o && o->op == op) v.push_back(i.n);
    }
    return v;
}

bool noted(const RadBuilder& b, const char* text) {
    for (const auto& n : b.notes)
        if (n.find(text) != std::string::npos) return true;
    return false;
}

}  /* namespace */

/* A prefill chunk in two slices (arch/gemma4, trunk_overlap). Checked: every reduction runs on
 * lane 1 after its producer and before its consumer, and nothing else does; the cut is a whole
 * number of routed passes; and the slices issue exactly the whole step's rows (same routed
 * passes, same drafter taps), so the output matches. A chunk under two passes, and a decode step,
 * run whole: reductions on lane 0 and the dense arm on lane 1 beside the routed arm, all ordered. */
TEST(a_gemma4_prefill_chunk_runs_as_two_slices_with_its_reductions_on_the_second_lane) {
    const std::vector<const char*> keys = g4df_keys(), vals = g4df_vals();
    const int64_t E = 2816, L = 6;
    auto model = [&](RadBuilder& b, bool whole) {
        RadModelMeta meta = gemma4_moe_meta();
        meta.n_kv   = (int)keys.size();
        meta.kv_key = keys.data();
        meta.kv_val = vals.data();
        RadBuildCtx ctx = build_ctx(0, 4);
        ctx.max_tok  = 8192;
        ctx.max_spec = 15;
        /* The lossy wire runs every chunk whole, since a slice is not shown to get the same bits
         * as the whole step. */
        if (whole) ctx.tp_wire_lossy = 1;
        return gemma4::declare(&b, &meta, &ctx);
    };
    auto run = [&](RadBuilder& b, RadCtx& c, RadBatch& batch) {
        c = RadCtx{ .b = &b, .batch = &batch, .world = 4 };
        gemma4::step(&c, &batch);
        CHECK_LINT(b, &c);
    };

    struct Case { int64_t T, cut; };
    for (const Case k : { Case{8192, 4096}, Case{6144, 4096}, Case{6143, 2048}, Case{4096, 2048},
                          Case{4095, 0} }) {
        const int32_t out[1] = { (int32_t)(k.T - 1) };
        RadBuilder b;
        CHECK_OK(model(b, false));
        CHECK(noted(b, "prefill overlap: a chunk of two routed passes"));
        CHECK_EQ((int)b.concurrent.size(), 5);
        for (const char* name : { "o", "ff2", "h", "gate_up", "ffn" })
            CHECK(std::count(b.concurrent.begin(), b.concurrent.end(),
                             (rad_buf)buf_named(b, name)) == 1);
        RadBatch batch = one_prompt(k.T, out);
        RadCtx c;
        run(b, c, batch);
        CHECK(c.step_fail.empty());
        CHECK_EQ(c.lane, 0);
        CHECK_EQ(races(b, c), 0);

        std::vector<int64_t> lane1;   /* reductions on lane 1 */
        int dense1 = 0;               /* dense-arm launches on lane 1 */
        for (const auto& i : c.issues) {
            if (i.lane != 1) continue;
            const RecOp* o = b.op_of(i.op);
            REQUIRE(o != nullptr);
            if (o->op == "all_reduce") lane1.push_back(i.n);
            else ++dense1;
        }
        if (k.cut == 0) {
            CHECK(lane1.empty());
            CHECK_EQ(dense1, 3 * (int)L);    /* gate_up, act_mul, down beside the routed arm */
        } else {
            CHECK_EQ(dense1, 0);
            REQUIRE(lane1.size() == (size_t)(4 * L));
            for (int64_t l = 0; l < L; ++l) {
                CHECK_EQ(lane1[4 * l + 0], k.cut * E);               /* attention, slice A */
                CHECK_EQ(lane1[4 * l + 1], (k.T - k.cut) * E);       /* attention, slice B */
                CHECK_EQ(lane1[4 * l + 2], 2 * k.cut * E);           /* both arms, slice A */
                CHECK_EQ(lane1[4 * l + 3], 2 * (k.T - k.cut) * E);   /* both arms, slice B */
            }
        }

        /* The whole step on the lossy wire: the same rows by op and routed passes, reductions on
         * lane 0, only the dense arm on lane 1. */
        RadBuilder w;
        CHECK_OK(model(w, true));
        CHECK(noted(w, "prefill overlap: off (the lossy all-reduce wire)"));
        CHECK(std::count(w.concurrent.begin(), w.concurrent.end(), (rad_buf)buf_named(w, "o")) == 0);
        RadBatch wbatch = one_prompt(k.T, out);
        RadCtx wc;
        run(w, wc, wbatch);
        CHECK(wc.step_fail.empty());
        CHECK_EQ(races(w, wc), 0);
        for (const auto& i : wc.issues) {
            const RecOp* o = w.op_of(i.op);
            if (i.lane == 1) CHECK(o == nullptr || o->op != "all_reduce");
        }
        CHECK(rows_by_op(b, c, k.T) == rows_by_op(w, wc, k.T));
        CHECK(ns_of(b, c, "moe_gather") == ns_of(w, wc, "moe_gather"));
        CHECK_EQ((int)ns_of(b, c, "cast").size(), k.cut ? 6 : 3);   /* three taps, per slice */
    }

    /* A decode step: reductions on lane 0, the dense arm on lane 1 joined before the feed-forward
     * reduction, all ordered. */
    RadBuilder b;
    CHECK_OK(model(b, false));
    CHECK(noted(b, "the two arms: in a step that runs whole"));
    RadBatch d = decode_batch();
    RadCtx c;
    run(b, c, d);
    CHECK(c.step_fail.empty());
    CHECK_EQ(c.lane, 0);
    CHECK_EQ(races(b, c), 0);
    int dense1 = 0;
    for (const auto& i : c.issues) {
        const RecOp* o = b.op_of(i.op);
        REQUIRE(o != nullptr);
        if (o->op == "all_reduce") CHECK_EQ(i.lane, 0);
        if (i.lane == 1) {
            ++dense1;
            CHECK(o->op == "gemm_nt" || o->op == "act_mul");
        }
    }
    CHECK_EQ(dense1, 3 * (int)L);
    CHECK_EQ((int)c.joins.size(), 2 * (int)L);
}

/* Where no loaded library declares the fused ops (CPU-only, or no libr4d), asking for one would
 * stop the engine, so the plugin checks rad_op_declared first and declares the chains: rmsnorm /
 * add joins, embed_lookup and mul for the expert scale, and q lifted for attn_paged. */
TEST(gemma4_without_the_fused_ops_declares_the_chains_and_asks_for_no_undeclared_op) {
    const RadEncoding fp8 = rad_enc_affine(RAD_F8E4M3, RAD_BF16, 128, 128);
    RadBuilder b;
    b.encs = { { "ffn_gate_up_exps", fp8 } };
    for (const char* op : { "norm_add_norm", "norm_add_norm_route", "join_add_scale",
                            "expert_scale", "attn_paged_qrow" })
        b.undeclared.insert(op);
    RadModelMeta meta = gemma4_moe_meta();
    RadBuildCtx  ctx  = build_ctx();
    CHECK_OK(gemma4::declare(&b, &meta, &ctx));
    CHECK(b.asked_undeclared.empty());
    CHECK(noted(b, "sandwich joins: 0 of 12 fused"));
    CHECK(noted(b, "routed inputs: 0 of 6"));
    CHECK(noted(b, "sliding attention: q lifted"));

    RadBatch batch = decode_batch();
    RadCtx c{ .b = &b, .batch = &batch };
    gemma4::step(&c, &batch);
    CHECK_LINT(b, &c);
    CHECK(c.step_fail.empty());
    const std::vector<std::string> ops = issued_ops(b, c);
    CHECK_EQ(count_issued(ops, "rmsnorm_quant_fp8"), 6);
    CHECK_EQ(count_issued(ops, "cast"), 5);
    CHECK(count_issued(ops, "add") > 0);
}

/* On a layer whose gate_up is block fp8 the attention join (norm_add_norm_route) also writes the
 * routed arm's inputs: the router's norm into moe_rn and the experts' codes into moe_hq / moe_hqs,
 * so neither the router's rmsnorm nor rmsnorm_quant_fp8 is issued. Refused: norm_add_norm plus
 * those two launches. A tp-4 prefill through the overlap keeps every reduction ordered too. */
TEST(gemma4_attention_join_writes_the_routed_inputs_on_fp8_experts) {
    const RadEncoding fp8 = rad_enc_affine(RAD_F8E4M3, RAD_BF16, 128, 128);
    std::map<std::string, int> issued[2];
    for (int refuse = 0; refuse < 2; ++refuse) {
        RadBuilder b;
        b.encs = { { "ffn_gate_up_exps", fp8 } };
        if (refuse) b.refuse.insert("norm_add_norm_route");
        RadModelMeta meta = gemma4_moe_meta();
        RadBuildCtx  ctx  = build_ctx();
        CHECK_OK(gemma4::declare(&b, &meta, &ctx));
        CHECK_EQ(count_resolved(b, "norm_add_norm_route"), refuse ? 0 : 6);
        CHECK_EQ(count_resolved(b, "norm_add_norm"), refuse ? 6 : 0);
        CHECK(noted(b, refuse ? "routed inputs: 0 of 6" : "routed inputs: 6 of 6"));
        if (!refuse) {
            const RecOp* r = find_op(b, "norm_add_norm_route");
            REQUIRE(r != nullptr);
            for (const char* name : { "moe_rn", "moe_hq", "moe_hqs", "x", "h" })
                CHECK(std::count(r->writes.begin(), r->writes.end(),
                                 (rad_buf)buf_named(b, name)) == 1);
        }

        RadBatch batch = decode_batch();
        RadCtx c{ .b = &b, .batch = &batch };
        gemma4::step(&c, &batch);
        CHECK_LINT(b, &c);
        CHECK(c.step_fail.empty());
        for (const auto& n : issued_ops(b, c)) ++issued[refuse][n];
    }
    CHECK_EQ(issued[0]["norm_add_norm_route"], 6);
    CHECK_EQ(issued[0]["norm_add_norm"], 0);
    CHECK_EQ(issued[0]["rmsnorm_quant_fp8"], 0);
    CHECK_EQ(issued[1]["norm_add_norm_route"], 0);
    CHECK_EQ(issued[1]["norm_add_norm"], 6);
    CHECK_EQ(issued[1]["rmsnorm_quant_fp8"], 6);
    CHECK_EQ(issued[1]["rmsnorm"] - issued[0]["rmsnorm"], 6);   /* the router's input norm */
    CHECK_EQ(issued[0]["moe_gemm_q"], 6);

    /* tp 4, an 8192-token chunk in two slices */
    RadBuilder b;
    b.encs = { { "ffn_gate_up_exps", fp8 } };
    RadModelMeta meta = gemma4_moe_meta();
    RadBuildCtx  ctx  = build_ctx(0, 4);
    ctx.max_tok = 8192;
    CHECK_OK(gemma4::declare(&b, &meta, &ctx));
    CHECK(noted(b, "prefill overlap: a chunk of two routed passes"));
    const int32_t out[1] = { 8191 };
    RadBatch batch = one_prompt(8192, out);
    RadCtx c{ .b = &b, .batch = &batch, .world = 4 };
    gemma4::step(&c, &batch);
    CHECK_LINT(b, &c);
    CHECK(c.step_fail.empty());
    CHECK_EQ(races(b, c), 0);
    CHECK_EQ(count_issued(issued_ops(b, c), "norm_add_norm_route"), 12);
    CHECK_EQ(count_issued(issued_ops(b, c), "rmsnorm_quant_fp8"), 0);
}

/* At four ranks the junctions carry their reductions at decode heights, in the same issue order as
 * at two ranks (only the embedding's and the last layer's feed-forward reduction stand alone),
 * through ar_rmsnorm_quant_i8 declared at world_size 4 up to 16 rows (kAr4FoldRows: a DFlash
 * verify's rows), and beside each the same op with `sp` (the all-reduce split around the
 * junction) over the same 16 rows, which a step from 4 rows takes. A taller step issues each
 * reduction and its junction apart, and where no library declares the fold every step issues the
 * pair. */
TEST(a_gemma4_w4a8_step_at_four_ranks_folds_the_all_reduce_into_the_junction_at_decode_heights) {
    const int L = 12;
    std::vector<std::string> folded = { "embed_lookup", "all_reduce", "rmsnorm_quant_i8" };
    std::vector<std::string> apart  = folded;
    /* beside each reduction, up to a step of 16 rows: a prefetch (prefetch_beside) */
    auto pf = [](std::vector<std::string>& v, std::vector<std::string> s, bool next) {
        std::vector<std::string> out = { "prefetch" };   /* o_proj's, beside the attention */
        for (const auto& x : s) {
            if ((x == "ar_rmsnorm_quant_i8" || x == "all_reduce") && (next || &x != &s.back()))
                out.push_back("prefetch");
            out.push_back(x);
        }
        v.insert(v.end(), out.begin(), out.end());
    };
    std::vector<std::string> apart_tall = folded, folded_bare = folded;
    for (int l = 0; l < L; ++l) {
        const bool global = (l + 1) % 6 == 0;
        for (int i = 0; i < (global ? 2 : 3); ++i)
            for (auto* v : { &folded, &apart, &apart_tall, &folded_bare }) v->push_back("gemm_nt_q");
        const std::vector<std::string> fs = { "qkv_norm_rope_kv_store", "attn_paged", "quant_act_i8",
                                              "gemm_nt_q", "ar_rmsnorm_quant_i8", "gemm_nt_q",
                                              "gelu_mul_quant_i8", "gemm_nt_q" };
        const std::vector<std::string> as = { "qkv_norm_rope_kv_store", "attn_paged", "quant_act_i8",
                                              "gemm_nt_q", "all_reduce", "rmsnorm_quant_i8",
                                              "gemm_nt_q", "gelu_mul_quant_i8", "gemm_nt_q",
                                              "all_reduce" };
        pf(folded, fs, true);
        folded_bare.insert(folded_bare.end(), fs.begin(), fs.end());
        pf(apart, as, true);
        apart_tall.insert(apart_tall.end(), as.begin(), as.end());
        if (l < L - 1) {
            folded.push_back("prefetch");
            apart_tall.push_back("rmsnorm_quant_i8");
            folded_bare.push_back("ar_rmsnorm_quant_i8");
            folded.push_back("ar_rmsnorm_quant_i8");
            apart.push_back("rmsnorm_quant_i8");
        } else {
            folded.push_back("prefetch");   /* the lm_head's */
            for (const char* s : { "all_reduce", "rmsnorm", "add", "scale" }) {
                folded.push_back(s);
                folded_bare.push_back(s);
            }
            for (const char* s : { "rmsnorm", "add", "scale" }) {
                apart.push_back(s);
                apart_tall.push_back(s);
            }
        }
    }
    for (const char* s : { "rmsnorm", "gather_rows", "logits_gemm", "logit_softcap" })
        for (auto* v : { &folded, &apart, &apart_tall, &folded_bare }) v->push_back(s);
    /* a decode step folds */
    CHECK_EQ(join(gemma4_w4_step({}, 4)), join(folded));
    /* where the library refuses `prefetch`, no reads */
    CHECK_EQ(join(gemma4_w4_step({ "prefetch" }, 4)), join(folded_bare));

    auto declare4 = [](RadBuilder& b) {
        const RadEncoding w4 = rad_enc_affine(RAD_I4, RAD_F16, 1, 128);
        b.encs = { { "attn_q.", w4 }, { "attn_k.", w4 }, { "attn_v.", w4 }, { "attn_o.", w4 },
                   { "ffn_gate_up.", w4 }, { "ffn_down.", w4 } };
        RadModelMeta meta = gemma4_meta();
        RadBuildCtx  ctx  = build_ctx(0, 4);
        return gemma4_bf16::declare(&b, &meta, &ctx);
    };
    RadBuilder b;
    CHECK_OK(declare4(b));
    CHECK(noted(b, "folded in at steps of 16 rows or fewer"));
    auto fold_hi = [](const RadBuilder& bb, int* n) {
        int64_t hi = -1;
        *n = 0;
        for (const auto& o : bb.ops) {
            if (o.op != "ar_rmsnorm_quant_i8" || pint(&o, "sp") != -12345) continue;
            ++*n;
            CHECK_EQ(pint(&o, "world_size"), 4);
            for (const auto& p : o.p)
                if (p.key == "M") hi = p.ihi;
        }
        return hi;
    };
    int n_ar = 0;
    CHECK_EQ(fold_hi(b, &n_ar), 16);
    CHECK_EQ(n_ar, 2 * L - 1);
    /* the split form beside each fold, over its 16 rows; the residual on every row (sp 2) only
     * before the last layer's feed-forward, with no drafter tapping the stream here */
    auto sp_hi = [](const RadBuilder& bb, int* n, int* n2) {
        int64_t hi = -1;
        *n = 0; *n2 = 0;
        for (const auto& o : bb.ops) {
            if (o.op != "ar_rmsnorm_quant_i8" || pint(&o, "sp") == -12345) continue;
            ++*n;
            if (pint(&o, "sp") == 2) ++*n2;
            else CHECK_EQ(pint(&o, "sp"), 1);
            CHECK_EQ(pint(&o, "world_size"), 4);
            for (const auto& p : o.p)
                if (p.key == "M") hi = p.ihi;
        }
        return hi;
    };
    int n_sp = 0, n_sp2 = 0;
    CHECK_EQ(sp_hi(b, &n_sp, &n_sp2), 16);
    CHECK_EQ(n_sp, 2 * L - 1);
    CHECK_EQ(n_sp2, 1);
    /* which form a step's junctions take: the split one from 4 rows, the fold below */
    auto sp_issued = [&b](const RadCtx& c) {
        int n = 0, folds = 0;
        for (const auto& i : c.issues) {
            const RecOp* o = b.op_of(i.op);
            if (!o || o->op != "ar_rmsnorm_quant_i8") continue;
            ++folds;
            if (pint(o, "sp") != -12345) ++n;
        }
        return std::make_pair(n, folds);
    };

    /* 20 MB of gate_up beside the attention's reduction and of the next layer's q beside the
     * feed-forward's, and 9 MB of down_proj beside the attention */
    int n_pf = 0, n_pf9 = 0;
    for (const auto& o : b.ops)
        if (o.op == "prefetch") {
            ++n_pf;
            if (pint(&o, "bytes") == (int64_t)9 << 20) ++n_pf9;
            else CHECK_EQ(pint(&o, "bytes"), (int64_t)20 << 20);
        }
    CHECK_EQ(n_pf, 3 * L);
    CHECK_EQ(n_pf9, (int)L);

    /* a verify's height folds (libr4d's tail form) and a step past 16 rows issues the pair; the
     * prefetches ride a decode step's (a verify's) 16 rows, never a prompt's rows and not a step
     * past 16 */
    const int32_t out[1] = { 127 };
    for (int rows : { 16, 128 }) {
        RadBatch tall = one_prompt(rows, out);
        RadCtx c; c.b = &b; c.rank = 0; c.world = 4; c.batch = &tall;
        gemma4_bf16::step(&c, &tall);
        CHECK(c.step_fail.empty());
        /* a prompt's rows: no reads */
        CHECK_EQ(join(issued_ops(b, c)), join(rows <= 16 ? folded_bare : apart_tall));
        /* the same rows as a decode step (a verify's) take them, up to 16 */
        tall.phase = RAD_PHASE_DECODE;
        RadCtx d; d.b = &b; d.rank = 0; d.world = 4; d.batch = &tall;
        gemma4_bf16::step(&d, &tall);
        CHECK(d.step_fail.empty());
        CHECK_EQ(join(issued_ops(b, d)), join(rows <= 16 ? folded : apart_tall));
        if (rows <= 16) CHECK(sp_issued(d) == std::make_pair(2 * L - 1, 2 * L - 1));
    }
    /* three rows: the fold; eight users' verify (64 rows): the pair */
    for (int rows : { 3, 64 }) {
        RadBatch v = one_prompt(rows, out);
        v.phase = RAD_PHASE_DECODE;
        RadCtx d; d.b = &b; d.rank = 0; d.world = 4; d.batch = &v;
        gemma4_bf16::step(&d, &v);
        CHECK(d.step_fail.empty());
        if (rows == 64) CHECK_EQ(join(issued_ops(b, d)), join(apart_tall));
        CHECK(sp_issued(d) == (rows == 3 ? std::make_pair(0, 2 * L - 1) : std::make_pair(0, 0)));
    }


    /* no library declares the fold: none declared, every step issues the pair */
    RadBuilder off;
    off.undeclared.insert("ar_rmsnorm_quant_i8");
    CHECK_OK(declare4(off));
    CHECK(noted(off, "issued apart"));
    for (const auto& o : off.ops) CHECK(o.op != "ar_rmsnorm_quant_i8");
}

/* ============ gemma4 31B + DFlash: z-lab's block drafter on the w4a8 / w8a8 trunk ============ */

namespace {

/* The twelve-layer 31B above with z-lab/gemma-4-31B-it-DFlash merged under `draft.` as
 * `rad-convert --draft-model` writes it: its own geometry (5376 wide, 64 heads / 8 kv x 128, ffn
 * 10752, five layers -- four sliding over 2048, one full -- at block 16), reading the trunk at three
 * of the fixture's twelve layers where the real one reads six of sixty. */
std::vector<const char*> g431df_keys() {
    std::vector<const char*> k(std::begin(k_gem4_keys), std::end(k_gem4_keys));
    for (const char* s : { "draft.architectures", "draft.num_hidden_layers", "draft.head_dim",
                           "draft.num_attention_heads", "draft.num_key_value_heads",
                           "draft.intermediate_size", "draft.rms_norm_eps", "draft.rope_theta",
                           "draft.hidden_size", "draft.vocab_size", "draft.block_size",
                           "draft.dflash_config.target_layer_ids",
                           "draft.dflash_config.mask_token_id", "draft.layer_types",
                           "draft.sliding_window" })
        k.push_back(s);
    return k;
}
std::vector<const char*> g431df_vals() {
    std::vector<const char*> v(std::begin(k_gem4_vals), std::end(k_gem4_vals));
    for (const char* s : { "[\"DFlashDraftModel\"]", "5", "128", "64", "8", "10752", "1e-06",
                           "1000000", "5376", "262144", "16", "[1, 5, 9]", "4",
                           "[\"sliding_attention\", \"sliding_attention\", \"sliding_attention\", "
                           "\"sliding_attention\", \"full_attention\"]",
                           "2048" })
        v.push_back(s);
    return v;
}

struct G431Df {
    std::vector<const char*> keys = g431df_keys(), vals = g431df_vals();
    RadModelMeta meta() const {
        RadModelMeta m = gemma4_meta();
        m.n_kv   = (int)keys.size();
        m.kv_key = keys.data();
        m.kv_val = vals.data();
        return m;
    }
};

/* The trunk at w4a8 as the -df recipe makes it, the drafter's linears on one 8-bit grid -- the
 * E4M3 one (block fp8) or the int8 one (w8a8) -- and, with `head`, the table's 8-bit copy in the
 * same grid. The drafter's keys come FIRST: the fake answers the first key a name contains, and
 * `attn_q.` is in `dflash.blk.0.attn_q.weight` too. With `fused`, the trunk's q, k and v are one
 * linear, as a recipe naming `blk.*.attn_qkv.weight` converts them. */
void g431df_encs(RadBuilder& b, bool i8, bool head, bool fused = false) {
    const RadEncoding w4  = rad_enc_affine(RAD_I4, RAD_F16, 1, 128);
    const RadEncoding fp8 = rad_enc_affine(RAD_F8E4M3, RAD_BF16, 128, 128);
    const RadEncoding q8  = rad_enc_affine(RAD_I8, RAD_F16, 1, 128);
    const RadEncoding& d  = i8 ? q8 : fp8;
    b.encs = { { "dflash.fc.", d }, { "dflash.blk.", d } };
    if (head) b.encs.push_back({ "dflash.draft_head.", d });
    if (fused) b.encs.push_back({ "attn_qkv.", w4 });
    else
        for (const char* s : { "attn_q.", "attn_k.", "attn_v." }) b.encs.push_back({ s, w4 });
    for (const char* s : { "attn_o.", "ffn_gate_up.", "ffn_down." })
        b.encs.push_back({ s, w4 });
}

int count_writes_to(const RadBuilder& b, const RadCtx& c, int buf) {
    int n = 0;
    for (const auto& i : c.issues) {
        const RecOp* o = b.op_of(i.op);
        if (o && std::find(o->writes.begin(), o->writes.end(), (rad_buf)buf) != o->writes.end())
            ++n;
    }
    return n;
}

rad_kvgroup kv_named(const RadBuilder& b, const char* name) {
    for (size_t i = 0; i < b.kv_groups.size(); ++i)
        if (b.kv_groups[i].name == name) return (rad_kvgroup)(i + 1);
    return 0;
}

}  /* namespace */

/* The 31B declares z-lab's drafter as a block drafter past its trunk: five layers at 12..16 on a KV
 * group of their own, the trunk's taps in one plane, its embedding read at the reference's scale,
 * and the depth the block was trained at, the only one it serves, which probe names for rad-convert
 * and `--num-speculative-tokens auto`. Without speculation none of it is declared. */
TEST(gemma4_31b_declares_dflash_as_a_block_drafter_past_its_trunk) {
    G431Df f;
    const RadModelMeta meta = f.meta();
    for (const bool served : { true, false }) {
    RadBuilder b;
    g431df_encs(b, false, false);
    if (!served) b.refuse.insert("attn_paged_qrow");
    RadBuildCtx ctx = build_ctx();
    ctx.max_spec = 15;
    CHECK_OK(gemma4_bf16::declare(&b, &meta, &ctx));

    CHECK_EQ(b.drafter_name, std::string("dflash"));
    CHECK_EQ((int)b.drafter.kind, (int)RAD_DRAFT_BLOCK);
    CHECK_EQ(b.drafter.depth, 15);
    CHECK_EQ((int)b.drafter.block, 16);
    CHECK_EQ(b.drafter.mask_token, 4);
    CHECK(!b.drafter_shared);
    CHECK_EQ(b.drafter.proposal, (rad_buf)buf_named(b, "dflash_tokens"));

    /* its own cache, the five layers past the trunk's twelve bound to it */
    const rad_kvgroup kvd = kv_named(b, "kv_draft");
    REQUIRE(kvd != 0);
    CHECK_EQ((int)b.kv_groups[kvd - 1].d.kind, (int)RAD_KV_FULL);
    CHECK_EQ(b.kv_groups[kvd - 1].d.head_dim, 128);
    /* 64 heads over 8 kv heads is gqa 8. Where a card serves it under attn_paged_qrow (libr4d's
     * head-128 kernel with two query groups a kv head), the cache holds each kv head once and
     * attention runs at gqa 8. Where not, libr4d's head-128 attention takes 4 queries per kv head
     * at a block of 16: the cache holds each kv head twice, the projections stay 8 heads wide, and
     * every attention and cache write of the drafter sees 16 kv heads at gqa 4. */
    const int64_t heads = served ? 8 : 16;
    CHECK_EQ(b.kv_groups[kvd - 1].d.n_head_kv, heads);
    CHECK_EQ(b.bufs[buf_named(b, "df_k") - 1].d.shape[1], 8 * 128);
    if (served) CHECK_EQ(buf_named(b, "df_k4"), 0);
    else        CHECK_EQ(b.bufs[buf_named(b, "df_k4") - 1].d.shape[1], 16 * 128);
    {
        int n_attn = 0, n_store = 0;
        for (const auto& o : b.ops) {
            /* the asking ops (qrow_serves) name no buffer */
            if (o.op == (served ? "attn_paged_qrow" : "attn_paged") && pint(&o, "head_dim") == 128 &&
                !o.reads.empty()) {
                ++n_attn;
                CHECK_EQ(pint(&o, "gqa"), served ? 8 : 4);
                CHECK_EQ(pint(&o, "n_head"), 64);
            }
            if (o.op == "kv_store" && pint(&o, "head_dim") == 128) {
                ++n_store;
                CHECK_EQ(pint(&o, "n_head_kv"), heads);
            }
        }
        CHECK_EQ(n_attn, 2);    /* the sliding layers' and the full layer's */
        CHECK_EQ(n_store, 2);   /* the context pass's and the query pass's */
    }
    std::vector<int> bound;
    for (const auto& [layer, g] : b.binds) if (g == kvd) bound.push_back(layer);
    CHECK(bound == (std::vector<int>{ 12, 13, 14, 15, 16 }));

    /* three taps of 5376 a row */
    const int src = buf_named(b, "dflash_src");
    REQUIRE(src > 0);
    CHECK_EQ(b.bufs[src - 1].d.shape[1], 3 * 5376);

    /* the drafter embeds the anchor and the masks through the TRUNK's table at 73.5 */
    const RecOp* te = find_op(b, "embed_lookup", 0);
    const RecOp* de = find_op(b, "embed_lookup", 1);
    REQUIRE(te != nullptr && de != nullptr);
    CHECK(te->w == de->w);
    CHECK_NEAR(pflt(de, "mult"), 73.5, 1e-9);

    /* one name map a declared weight: a COPY map repeated is refused by the real builder */
    std::map<std::string, int> maps;
    for (const auto& mp : b.maps) if (mp.mode == RAD_MAP_COPY) ++maps[mp.declared];
    for (const auto& [name, n] : maps) CHECK_EQ(name + " x" + std::to_string(n), name + " x1");

    RadArchProbe p{};
    CHECK_OK(gemma4_bf16::probe(&meta, &p));
    CHECK_EQ(p.draft_depth, 15);
    CHECK_EQ(p.draft_depth_fixed, 1);
    CHECK_EQ(p.chain_pays, 1);

    /* no speculation: no drafter, no taps */
    RadBuilder b0;
    g431df_encs(b0, false, false);
    RadBuildCtx c0 = build_ctx();
    CHECK_OK(gemma4_bf16::declare(&b0, &meta, &c0));
    CHECK_EQ(buf_named(b0, "dflash_src"), 0);
    CHECK(b0.drafter_name.empty());

    /* and a depth the block was not trained at is refused by name */
    RadBuilder b4;
    g431df_encs(b4, false, false);
    RadBuildCtx c4 = build_ctx();
    c4.max_spec = 4;
    CHECK_EQ(gemma4_bf16::declare(&b4, &meta, &c4), RAD_E_UNSUPPORTED);
    }
}

/* The taps on the w4a8 trunk are declared in the layer they copy, so `dflash_src` is live from its
 * first write on (the arch/gemma4 trap that cost 98% of the drafts). Each is issued once its
 * layer's output is whole, after the junction that adds the feed-forward, applies the layer scalar
 * and quantises the next layer's input, so the copy is HF's hidden_states[l + 1]. */
TEST(gemma4_31b_dflash_taps_the_stream_the_junction_leaves) {
    G431Df f;
    const RadModelMeta meta = f.meta();
    RadBuilder b;
    g431df_encs(b, false, false);
    RadBuildCtx ctx = build_ctx();
    ctx.max_spec = 15;
    CHECK_OK(gemma4_bf16::declare(&b, &meta, &ctx));

    const int src = buf_named(b, "dflash_src"), gu = buf_named(b, "gate_up");
    REQUIRE(src > 0 && gu > 0);
    int first_src = -1, last_gu = -1;
    for (size_t i = 0; i < b.ops.size(); ++i)
        for (rad_buf w : b.ops[i].writes) {
            if ((int)w == src && first_src < 0) first_src = (int)i;
            if ((int)w == gu) last_gu = (int)i;
        }
    REQUIRE(first_src >= 0 && last_gu >= 0);
    CHECK(first_src < last_gu);

    RadCtx c; c.b = &b; c.rank = 0; c.world = 1;
    RadBatch batch = decode_batch();
    c.batch = &batch;
    gemma4_bf16::step(&c, &batch);
    CHECK(c.step_fail.empty());
    CHECK_EQ(count_writes_to(b, c, src), 3);
    int t = 0;
    for (size_t i = 0; i < c.issues.size(); ++i) {
        const RecOp* o = b.op_of(c.issues[i].op);
        if (!o || std::find(o->writes.begin(), o->writes.end(), (rad_buf)src) == o->writes.end())
            continue;
        REQUIRE(i > 0);
        CHECK_EQ(b.op_of(c.issues[i - 1].op)->op, std::string("rmsnorm_quant_i8"));
        REQUIRE(c.issues[i].opd.size() == 2);
        CHECK_EQ(c.issues[i].opd[1].handle, (uint32_t)src);
        CHECK_EQ(c.issues[i].opd[1].offset, (int64_t)t * 5376);   /* the tap's own column slice */
        ++t;
    }
}

/* A draft pass runs only the drafter: the context pass from the taps into the drafter's cache,
 * the query pass over the block to the proposal. */
TEST(gemma4_31b_dflash_passes_run_the_drafter_and_nothing_else) {
    G431Df f;
    const RadModelMeta meta = f.meta();
    RadBuilder b;
    g431df_encs(b, false, true);
    RadBuildCtx ctx = build_ctx();
    ctx.max_spec = 15;
    CHECK_OK(gemma4_bf16::declare(&b, &meta, &ctx));
    const int src = buf_named(b, "dflash_src"), tok = buf_named(b, "dflash_tokens");

    for (int pass : { -1, 1 }) {
        RadCtx c; c.b = &b; c.rank = 0; c.world = 1;
        RadBatch batch = decode_batch();
        batch.draft_pass = pass;
        c.batch = &batch;
        gemma4_bf16::step(&c, &batch);
        CHECK(c.step_fail.empty());
        const std::vector<std::string> ops = issued_ops(b, c);
        REQUIRE(!ops.empty());
        CHECK_EQ(count_issued(ops, "gelu_mul_quant_i8"), 0);   /* no trunk layer */
        CHECK_EQ(count_issued(ops, "kv_store"), 5);
        if (pass < 0) {
            CHECK_EQ(ops.front(), std::string("quant_act_fp8"));
            const RecOp* o = b.op_of(c.issues.front().op);
            CHECK(std::find(o->reads.begin(), o->reads.end(), (rad_buf)src) != o->reads.end());
            CHECK_EQ(count_issued(ops, "attn_paged") + count_issued(ops, "attn_paged_qrow"), 0);
        } else {
            CHECK_EQ(ops.front(), std::string("embed_lookup"));
            CHECK_EQ(count_issued(ops, "attn_paged") + count_issued(ops, "attn_paged_qrow"), 5);
            CHECK_EQ(count_writes_to(b, c, tok), 1);
        }
    }
}

/* Q8, the drafter on the int8 grid. Every linear is gemm_nt_q at w8a8 over quant_act_i8's per-row
 * activation, each residual add, norm and quantiser is one rmsnorm_quant_i8 (ten per draft pass, as
 * rmsnorm_quant_fp8 is on the E4M3 grid), and nothing on the E4M3 grid is declared. The
 * gate_up|silu|quant fold is fp8a8 only, so the int8 grid keeps silu_mul and the quantiser. Where
 * rmsnorm_quant_i8 is refused, the chain runs. */
TEST(gemma4_31b_dflash_on_the_int8_grid_reads_w8a8_and_folds_its_norms) {
    G431Df f;
    const RadModelMeta meta = f.meta();
    for (int refuse = 0; refuse < 2; ++refuse) {
        RadBuilder b;
        g431df_encs(b, true, true);
        if (refuse) b.refuse.insert("rmsnorm_quant_i8");
        RadBuildCtx ctx = build_ctx();
        ctx.max_spec = 15;
        CHECK_OK(gemma4_bf16::declare(&b, &meta, &ctx));
        CHECK(b.bufs[buf_named(b, "df_hq") - 1].d.dtype == RAD_I8);
        CHECK_EQ(b.bufs[buf_named(b, "df_hs") - 1].d.shape[1], 1);   /* a scale a row */
        const RecWeight* wq = find_w(b, "dflash.blk.0.attn_q.weight");
        const RecWeight* sq = find_w(b, "dflash.blk.0.attn_q.scale");
        REQUIRE(wq != nullptr && sq != nullptr);
        CHECK(wq->d.dtype == RAD_I8 && sq->d.dtype == RAD_F16);
        CHECK_EQ(sq->d.shape[1], 5376 / 128);

        RadCtx c; c.b = &b; c.rank = 0; c.world = 1;
        RadBatch batch = decode_batch();
        batch.draft_pass = 1;
        c.batch = &batch;
        gemma4_bf16::step(&c, &batch);
        CHECK(c.step_fail.empty());
        const std::vector<std::string> ops = issued_ops(b, c);
        CHECK_EQ(count_issued(ops, "rmsnorm_quant_i8"), refuse ? 0 : 10);
        CHECK_EQ(count_issued(ops, "add"), refuse ? 10 : 1);
        /* the attention output's and the gated product's a layer, x's twice a layer in the chain,
         * and the head's copy of the gathered rows */
        CHECK_EQ(count_issued(ops, "quant_act_i8"), (refuse ? 20 : 10) + 1);
        CHECK_EQ(count_issued(ops, "silu_mul"), 5);
        for (const char* fp : { "quant_act_fp8", "rmsnorm_quant_fp8", "gemm_nt_q_gated" })
            CHECK_EQ(count_issued(ops, fp), 0);
        int q = 0;
        for (const auto& i : c.issues) {
            const RecOp* o = b.op_of(i.op);
            if (!o || o->op != "gemm_nt_q") continue;
            CHECK_EQ(pstr(o, "dtype"), std::string("w8a8"));
            ++q;
        }
        CHECK_EQ(q, 5 * 6 + 1);   /* six linears a layer, and the head */
        if (refuse) continue;

        /* the fused form's operands: rmsnorm_quant_i8's eight, the delta and the residual past
         * layer 0, and no junction gains */
        const uint32_t x = (uint32_t)buf_named(b, "df_x"), h = (uint32_t)buf_named(b, "df_h");
        int k = 0;
        for (const auto& i : c.issues) {
            const RecOp* o = b.op_of(i.op);
            if (!o || o->op != "rmsnorm_quant_i8") continue;
            REQUIRE(i.opd.size() == 8);
            CHECK_EQ(i.opd[0].handle, k++ == 0 ? x : h);
            CHECK_EQ((int)i.opd[6].kind, (int)RAD_OPK_NONE);
            CHECK_EQ((int)i.opd[7].kind, (int)RAD_OPK_NONE);
        }

        /* and the context pass: two quantisers, eleven w8a8 GEMMs (fc, then k and v a layer) */
        RadCtx cc; cc.b = &b; cc.rank = 0; cc.world = 1;
        RadBatch cb = decode_batch();
        cb.draft_pass = -1;
        cc.batch = &cb;
        gemma4_bf16::step(&cc, &cb);
        CHECK(cc.step_fail.empty());
        const std::vector<std::string> cops = issued_ops(b, cc);
        CHECK_EQ(count_issued(cops, "quant_act_i8"), 2);
        CHECK_EQ(count_issued(cops, "gemm_nt_q"), 11);
    }
}

/* The drafter's linears take one grid: one quantised activation feeds several of them, so an fc on
 * the E4M3 grid and layers on the int8 one would read pairs nothing writes. Refused by name. */
TEST(gemma4_31b_dflash_refuses_linears_on_two_grids) {
    G431Df f;
    const RadModelMeta meta = f.meta();
    RadBuilder b;
    g431df_encs(b, true, false);
    b.encs[0].second = rad_enc_affine(RAD_F8E4M3, RAD_BF16, 128, 128);   /* fc on E4M3 */
    RadBuildCtx ctx = build_ctx();
    ctx.max_spec = 15;
    CHECK_EQ(gemma4_bf16::declare(&b, &meta, &ctx), RAD_E_DTYPE);
}

/* The head's int8 copy: where the container holds one, the gathered rows are quantised a row at a
 * time and read by gemm_nt_q at w8a8 over it; otherwise the head reads the tied bf16 table. */
TEST(gemma4_31b_dflash_head_reads_the_int8_copy_where_the_container_holds_one) {
    G431Df f;
    const RadModelMeta meta = f.meta();
    for (int copy = 0; copy < 2; ++copy) {
        RadBuilder b;
        g431df_encs(b, true, copy == 1);
        RadBuildCtx ctx = build_ctx();
        ctx.max_spec = 15;
        CHECK_OK(gemma4_bf16::declare(&b, &meta, &ctx));
        const int dlog = buf_named(b, "df_dlog");
        const RecOp* head = nullptr;
        for (const auto& o : b.ops)
            if (o.resolved &&
                std::find(o.writes.begin(), o.writes.end(), (rad_buf)dlog) != o.writes.end())
                head = &o;
        REQUIRE(head != nullptr);
        CHECK_EQ(head->op, std::string(copy ? "gemm_nt_q" : "gemm_nt"));
        if (!copy) continue;
        CHECK_EQ(pstr(head, "dtype"), std::string("w8a8"));
        const int selq = buf_named(b, "df_selq"), sels = buf_named(b, "df_sels");
        REQUIRE(selq > 0 && sels > 0);
        CHECK(b.bufs[selq - 1].d.dtype == RAD_I8);
        CHECK_EQ(b.bufs[sels - 1].d.shape[1], 1);
        const RecWeight* hs = find_w(b, "dflash.draft_head.scale");
        REQUIRE(hs != nullptr);
        CHECK(hs->d.dtype == RAD_F16);
        CHECK_EQ(hs->d.shape[0], 262144);
        CHECK_EQ(hs->d.shape[1], 5376 / 128);
    }
}

/* At four ranks, as the R9700 box serves it: the drafter's heads split 16 / 2 kv per rank, its head
 * is vocab-sharded with the trunk's and merged by pair_argmax, and both 8-bit grids declare (the
 * int8 one's prefill GEMM takes N in 256s, which a 256-row k and v still are). */
TEST(gemma4_31b_dflash_at_four_ranks) {
    G431Df f;
    const RadModelMeta meta = f.meta();
    for (int i8 = 0; i8 < 2; ++i8)
    for (const bool served : { true, false }) {
        RadBuilder b;
        g431df_encs(b, i8 == 1, true);
        if (!served) b.refuse.insert("attn_paged_qrow");
        RadBuildCtx ctx = build_ctx(1, 4);
        ctx.max_spec = 15;
        CHECK_OK(gemma4_bf16::declare(&b, &meta, &ctx));
        const rad_kvgroup kvd = kv_named(b, "kv_draft");
        REQUIRE(kvd != 0);
        /* two kv heads a rank: once at gqa 8 where attn_paged_qrow serves it, else each held twice
         * at gqa 4 (the declares test says why) */
        CHECK_EQ(b.kv_groups[kvd - 1].d.n_head_kv, served ? 2 : 4);
        CHECK_EQ(b.bufs[buf_named(b, "df_q") - 1].d.shape[1], 16 * 128);
        CHECK_EQ(b.bufs[buf_named(b, "df_k") - 1].d.shape[1], 2 * 128);
        CHECK(buf_named(b, "df_dgath") > 0);
        for (const auto& o : b.ops)
            if ((o.op == "attn_paged" || o.op == "attn_paged_qrow") && pint(&o, "head_dim") == 128 &&
                !o.reads.empty())
                CHECK_EQ(pint(&o, "gqa"), served ? 8 : 4);

        RadCtx c; c.b = &b; c.rank = 1; c.world = 4;
        RadBatch batch = decode_batch();
        batch.draft_pass = 1;
        c.batch = &batch;
        gemma4_bf16::step(&c, &batch);
        CHECK(c.step_fail.empty());
        const std::vector<std::string> ops = issued_ops(b, c);
        CHECK_EQ(count_issued(ops, "pair_argmax"), 1);
        CHECK_EQ(count_issued(ops, "all_gather"), 1);
        /* the embedding's reduction and two a layer */
        CHECK_EQ(count_issued(ops, "all_reduce"), 1 + 2 * 5);
        /* k and v into the cache's layout: two heads, two copies each, a layer -- or none */
        CHECK_EQ(count_issued(ops, "cast"), served ? 0 : 5 * 2 * (2 * 2));
    }
}

/* The 31B's prefill in two slices (gemma4_bf16, trunk_overlap). The order and the work: every
 * trunk reduction rides lane 1 behind its producer and ahead of its consumer and nothing else does;
 * no two issues on different lanes reach the same rows unordered (`h` carries both reductions); the
 * cut leaves both slices at least 512 rows; and the slices issue exactly the rows the whole step
 * issues, the drafter's taps a slice each. Only `h` is taken out of the arena's sharing. A step
 * under two slices, and a decode step, run whole with their reductions on lane 0. At two ranks the
 * slices take the plain junctions, the whole step the ones with the all-reduce folded in. */
TEST(a_gemma4_31b_prefill_step_runs_as_two_slices_with_its_reductions_on_the_second_lane) {
    G431Df f;
    const RadModelMeta meta = f.meta();
    const int64_t E = 5376, L = 12;
    for (int world : { 4, 2 }) {
        auto model = [&](RadBuilder& b, bool lossy) {
            g431df_encs(b, false, true);
            RadBuildCtx ctx = build_ctx(0, world);
            ctx.max_tok  = 4096;
            ctx.max_spec = 15;
            if (lossy) ctx.tp_wire_lossy = 1;   /* nothing shows a slice its bits on that wire */
            return gemma4_bf16::declare(&b, &meta, &ctx);
        };
        auto run = [&](RadBuilder& b, RadCtx& c, RadBatch& batch) {
            c.b = &b; c.rank = 0; c.world = world; c.batch = &batch;
            gemma4_bf16::step(&c, &batch);
        };

        struct Case { int64_t T, cut; };
        for (const Case k : { Case{4096, 2048}, Case{1100, 512}, Case{1024, 512}, Case{1023, 0} }) {
            const int32_t out[1] = { (int32_t)(k.T - 1) };
            RadBuilder b;
            CHECK_OK(model(b, false));
            CHECK(noted(b, "prefill overlap: a step of 1024 rows or more runs as two slices"));
            /* `h`, and slice A's context end a KV group the attention reads (per-slice
             * attention: the sliding and the global class) */
            REQUIRE(b.concurrent.size() == 3);
            CHECK_EQ(b.concurrent[0], (rad_buf)buf_named(b, "h"));
            CHECK_EQ(b.concurrent[1], (rad_buf)buf_named(b, "slice_used_0"));
            CHECK_EQ(b.concurrent[2], (rad_buf)buf_named(b, "slice_used_1"));
            RadBatch batch = one_prompt(k.T, out);
            RadCtx c;
            run(b, c, batch);
            CHECK(c.step_fail.empty());
            CHECK_EQ(c.lane, 0);
            CHECK_EQ(races(b, c), 0);

            std::vector<int64_t> lane1;
            int other1 = 0;
            for (const auto& i : c.issues) {
                if (i.lane != 1) continue;
                const RecOp* o = b.op_of(i.op);
                REQUIRE(o != nullptr);
                if (o->op == "all_reduce") {
                    lane1.push_back(i.n);
                    /* the narrow launch beside compute, not the wide one op_ar resolves to */
                    CHECK_EQ(pint(o, "overlap"), 1);
                } else {
                    ++other1;
                }
            }
            CHECK_EQ(other1, 0);
            if (k.cut == 0) {
                CHECK(lane1.empty());
            } else {
                REQUIRE(lane1.size() == (size_t)(4 * L));
                for (int64_t l = 0; l < L; ++l) {
                    CHECK_EQ(lane1[4 * l + 0], k.cut * E);              /* attention, slice A */
                    CHECK_EQ(lane1[4 * l + 1], (k.T - k.cut) * E);      /* attention, slice B */
                    CHECK_EQ(lane1[4 * l + 2], k.cut * E);              /* feed-forward, slice A */
                    CHECK_EQ(lane1[4 * l + 3], (k.T - k.cut) * E);      /* feed-forward, slice B */
                }
                CHECK_EQ(count_issued(issued_ops(b, c), "ar_rmsnorm_quant_i8"), 0);
            }

            /* The whole step, on the lossy wire: the same rows by op -- every junction, GEMM and
             * quantiser over the same rows, the reductions over the same elements. */
            RadBuilder w;
            CHECK_OK(model(w, true));
            CHECK(noted(w, "prefill overlap: off (the lossy all-reduce wire)"));
            CHECK(w.concurrent.empty());
            RadBatch wbatch = one_prompt(k.T, out);
            RadCtx wc;
            run(w, wc, wbatch);
            CHECK(wc.step_fail.empty());
            for (const auto& i : wc.issues) CHECK_EQ(i.lane, 0);
            std::map<std::string, int64_t> sliced = rows_by_op(b, c, k.T), whole = rows_by_op(w, wc, k.T);
            if (k.cut) {
                /* attention once a slice, slice A's over its context end: one kv_len_trim a KV
                 * group, which the whole step has no use for */
                CHECK_EQ((int)ns_of(b, c, "kv_len_trim").size(), 2);
                CHECK_EQ((int)ns_of(b, c, "attn_paged").size() + (int)ns_of(b, c, "attn_paged_qrow").size(),
                         2 * (int)L);
                sliced.erase("kv_len_trim");
            }
            if (world == 2 && k.cut == 0) {
                /* At two ranks on the exact wire a step that runs whole folds all but two of its
                 * reductions -- the embedding's and the last layer's feed-forward -- into its
                 * 2L - 1 junctions; the lossy wire folds none. */
                CHECK_EQ(sliced["ar_rmsnorm_quant_i8"], (2 * L - 1) * k.T);
                sliced.erase("ar_rmsnorm_quant_i8");
                sliced["all_reduce"] += (2 * L - 1) * k.T * E;
                sliced["rmsnorm_quant_i8"] += (2 * L - 1) * k.T;
            }
            CHECK(sliced == whole);
            CHECK_EQ((int)ns_of(b, c, "cast").size(), k.cut ? 6 : 3);   /* three taps, a slice each */
        }

        /* a library without kv_len_trim: the slices keep each layer's attention whole between them,
         * with only `h` out of the arena's sharing and the reductions still on lane 1 */
        {
            const int32_t out[1] = { 4095 };
            RadBuilder b;
            b.undeclared.insert("kv_len_trim");
            CHECK_OK(model(b, false));
            REQUIRE(b.concurrent.size() == 1);
            CHECK_EQ(b.concurrent[0], (rad_buf)buf_named(b, "h"));
            RadBatch batch = one_prompt(4096, out);
            RadCtx c;
            run(b, c, batch);
            CHECK(c.step_fail.empty());
            CHECK_EQ(races(b, c), 0);
            CHECK(ns_of(b, c, "kv_len_trim").empty());
            CHECK_EQ((int)ns_of(b, c, "attn_paged").size() + (int)ns_of(b, c, "attn_paged_qrow").size(),
                     (int)L);
            int lane1 = 0;
            for (const auto& i : c.issues) lane1 += i.lane == 1;
            CHECK_EQ(lane1, 4 * (int)L);
        }

        /* a decode step runs whole: every reduction on lane 0; the prefetches beside them
         * (prefetch_beside) follow lane 0's GEMM before each -- on lane 0 itself where launches
         * chain (prefetch_lane0), else on lane 1 behind a join from that GEMM */
        for (const bool pf_lane0 : { false, true }) {
            const ChainOn chain(pf_lane0);
            RadBuilder b;
            CHECK_OK(model(b, false));
            RadBatch d = decode_batch();
            RadCtx c;
            run(b, c, d);
            CHECK(c.step_fail.empty());
            const std::vector<std::string> ops = issued_ops(b, c);
            int n_pf = 0;
            for (size_t i = 0; i < c.issues.size(); ++i) {
                const bool pf = ops[i] == "prefetch";
                CHECK_EQ(c.issues[i].lane, pf && !pf_lane0 ? 1 : 0);
                if (!pf) continue;
                ++n_pf;
                CHECK(i > 0 && ops[i - 1] == "gemm_nt_q" && ordered(c, i - 1, i));
            }
            CHECK_EQ(n_pf, 3 * (int)L);
            CHECK_EQ((int)c.joins.size(), pf_lane0 ? 0 : n_pf);
            CHECK_EQ(races(b, c), 0);
            CHECK_EQ(count_issued(ops, "ar_rmsnorm_quant_i8"), 2 * (int)L - 1);
        }
    }

    /* the overlap needs the fused junctions: a bf16 trunk keeps its chain and runs whole */
    RadBuilder b;
    RadModelMeta plain = gemma4_meta();
    RadBuildCtx ctx = build_ctx(0, 4);
    ctx.max_tok = 4096;
    CHECK_OK(gemma4_bf16::declare(&b, &plain, &ctx));
    CHECK(noted(b, "prefill overlap: off (the residual junctions are not fused)"));
    CHECK(b.concurrent.empty());

    /* and the lossy wire, which gives no slice the whole step's bits: every step whole, nothing on
     * the second lane */
    RadBuilder sw;
    g431df_encs(sw, false, true);
    RadBuildCtx sctx = build_ctx(0, 4);
    sctx.max_tok       = 4096;
    sctx.max_spec      = 15;
    sctx.tp_wire_lossy = 1;
    CHECK_OK(gemma4_bf16::declare(&sw, &meta, &sctx));
    CHECK(noted(sw, "prefill overlap: off (the lossy all-reduce wire)"));
    CHECK(sw.concurrent.empty());
    const int32_t out[1] = { 4095 };
    RadBatch big = one_prompt(4096, out);
    RadCtx sc; sc.b = &sw; sc.rank = 0; sc.world = 4; sc.batch = &big;
    gemma4_bf16::step(&sc, &big);
    CHECK(sc.step_fail.empty());
    for (const auto& i : sc.issues) CHECK_EQ(i.lane, 0);
}

/* The 31B on the grids that read quant_act_i8g's pair -- int8 a 128 (i8a8), a4 and its five-bit
 * form -- fuses its residual junctions as w4a8 does, through the `_i8g` twins: one
 * rmsnorm_quant_i8g a junction (2L), one gelu_mul_quant_i8g a feed-forward, at two ranks the
 * all-reduce folded in (ar_rmsnorm_quant_i8g on all but the embedding's and the last
 * feed-forward's) and a prefill of 1024 rows or more in two slices. An a4 or w5 linear reads bf16
 * up to 64 rows: in such a step every junction also writes the norm output into `h`, the row each
 * linear's cast reads, and the feed-forward keeps gelu_mul and down's own cast; above that no
 * junction writes `h` and no linear casts. Either way the fused step runs the unfused step's GEMMs
 * and casts over the same rows. Without the twins (a CPU-only engine) the chains are declared and no
 * undeclared op is asked for. */
TEST(the_gemma4_31b_fuses_its_junctions_on_the_grouped_int8_grids) {
    RadEncoding u4 = rad_enc_affine(RAD_U4, RAD_F16, 1, 128);
    rad_enc_add_plane(&u4, "zero", RAD_U8, 1, 128);
    RadEncoding u5 = rad_enc_affine(RAD_U5, RAD_F16, 1, 128);
    rad_enc_add_plane(&u5, "zero", RAD_U8, 1, 128);
    struct Fmt { const char* name; RadEncoding e; bool band; };
    const Fmt fmts[] = { { "i8g", rad_enc_affine(RAD_I8, RAD_BF16, 1, 128), false },
                         { "a4", u4, true }, { "w5", u5, true } };
    const int64_t L = 12;
    const char* const twins[] = { "rmsnorm_quant_i8g", "gelu_mul_quant_i8g", "ar_rmsnorm_quant_i8g" };
    for (const Fmt& f : fmts)
        for (int world : { 1, 2 }) {
            auto model = [&](RadBuilder& b, bool fused, bool lossy) {
                b.encs = { { "attn_qkv.", f.e }, { "attn_o.", f.e }, { "ffn_gate_up.", f.e },
                           { "ffn_down.", f.e } };
                if (!fused) for (const char* op : twins) b.undeclared.insert(op);
                RadModelMeta meta = gemma4_meta();
                RadBuildCtx ctx = build_ctx(0, world);
                ctx.max_tok = 4096;
                if (lossy) ctx.tp_wire_lossy = 1;
                return gemma4_bf16::declare(&b, &meta, &ctx);
            };
            {
                RadBuilder d;
                CHECK_OK(model(d, true, false));
                const gemma4_bf16::Model& m = gemma4_bf16::g_model[0];
                CHECK(m.fuse);
                CHECK_EQ(m.fuse_ar, world == 2);
                CHECK_EQ(m.overlap, world == 2);
                if (world == 2)
                    CHECK(noted(d, "prefill overlap: a step of 1024 rows or more runs as two slices"));
                CHECK_EQ(count_op(d, "rmsnorm_quant_i8g"), 2 * (int)L);
                CHECK_EQ(count_op(d, "gelu_mul_quant_i8g"), (int)L);
                CHECK_EQ(count_op(d, "ar_rmsnorm_quant_i8g"), world == 2 ? 2 * (int)L - 1 : 0);
                for (const char* op : { "rmsnorm_quant_i8", "gelu_mul_quant_i8", "ar_rmsnorm_quant_i8" })
                    CHECK_EQ(count_op(d, op), 0);
                /* a junction declares `h` written only where a linear after it has a decode band;
                 * the all-reduce form writes `h` (its `x`, the reduced sum) either way, and the bf16
                 * row besides in the band */
                const rad_buf h = (rad_buf)buf_named(d, "h");
                for (const RecOp& o : d.ops) {
                    if (o.op == "rmsnorm_quant_i8g")
                        CHECK_EQ(std::find(o.writes.begin(), o.writes.end(), h) != o.writes.end(), f.band);
                    if (o.op == "ar_rmsnorm_quant_i8g") {
                        CHECK_EQ(o.writes.size(), (size_t)(f.band ? 5 : 4));
                        CHECK(param(&o, "sp") == nullptr);
                    }
                }
            }
            {
                RadBuilder u;
                CHECK_OK(model(u, false, false));
                CHECK(!gemma4_bf16::g_model[0].fuse);
                CHECK(u.asked_undeclared.empty());
            }

            /* step() runs the model declare last made, so each step below follows its own */
            auto linears = [](const RadBuilder& bb, const RadCtx& cc, int64_t TT) {
                std::map<std::string, int64_t> w;
                for (const auto& i : cc.issues) {
                    const RecOp* o = bb.op_of(i.op);
                    if (!o) continue;
                    if (o->op == "gemm_nt_q") w["gemm_nt_q " + pstr(o, "dtype")] += i.n < 0 ? TT : i.n;
                    if (o->op == "cast" && pstr(o, "to") == "f16") w["cast f16"] += i.n < 0 ? TT : i.n;
                }
                return w;
            };
            for (const int64_t T : { (int64_t)1, (int64_t)16, (int64_t)64, (int64_t)65, (int64_t)200,
                                     (int64_t)4096 }) {
                const int32_t out[1] = { (int32_t)(T - 1) };
                const bool band = f.band && T <= 64;
                const bool sliced = world == 2 && T >= 1024;
                RadBuilder b;
                CHECK_OK(model(b, true, false));
                RadBatch batch = one_prompt(T, out);
                RadCtx c; c.b = &b; c.rank = 0; c.world = world; c.batch = &batch;
                gemma4_bf16::step(&c, &batch);
                CHECK(c.step_fail.empty());
                CHECK_LINT(b, &c);
                CHECK_EQ(races(b, c), 0);
                const std::vector<std::string> ops = issued_ops(b, c);
                const rad_buf h = (rad_buf)buf_named(b, "h");
                const int k = sliced ? 2 : 1;   /* issues a row op takes: one a slice */
                const int n_ar = count_issued(ops, "ar_rmsnorm_quant_i8g");
                CHECK_EQ(count_issued(ops, "rmsnorm_quant_i8g") + n_ar, 1 + (k * (2 * (int)L - 1)));
                CHECK_EQ(n_ar, world == 2 && !sliced ? 2 * (int)L - 1 : 0);
                CHECK_EQ(count_issued(ops, "gelu_mul_quant_i8g"), band ? 0 : k * (int)L);
                CHECK_EQ(count_issued(ops, "gelu_mul"), band ? (int)L : 0);
                /* o_proj's own quantiser only: every other linear reads a junction's pair */
                CHECK_EQ(count_issued(ops, "quant_act_i8g"), band ? 0 : k * (int)L);
                int y_written = 0;
                for (size_t i = 0; i < c.issues.size(); ++i) {
                    if (ops[i] != "rmsnorm_quant_i8g" && ops[i] != "ar_rmsnorm_quant_i8g") continue;
                    REQUIRE(c.issues[i].opd.size() > 5);
                    const RadOperand& y = c.issues[i].opd[5];
                    if (y.kind != RAD_OPK_BUF) continue;
                    ++y_written;
                    CHECK_EQ((rad_buf)y.handle, h);
                }
                CHECK_EQ(y_written, band ? 2 * (int)L : 0);
                /* Every int8 pair a step writes or reads, a slice's included, is the same rows of codes
                 * and of scales: a scale row is a codes row's 128th. */
                int pairs = 0;
                for (size_t i = 0; i < c.issues.size(); ++i) {
                    const RecOp* o = b.op_of(c.issues[i].op);
                    if (!o) continue;
                    int iq = -1;
                    if (o->op == "rmsnorm_quant_i8g" || o->op == "ar_rmsnorm_quant_i8g") iq = 3;
                    else if (o->op == "gelu_mul_quant_i8g" || o->op == "quant_act_i8g") iq = 1;
                    else if (o->op == "gemm_nt_q" && pstr(o, "dtype") != "w4a16_asym" &&
                             pstr(o, "dtype") != "w5a16") iq = 0;
                    if (iq < 0) continue;
                    REQUIRE(c.issues[i].opd.size() > (size_t)iq + 1);
                    const RadOperand& q = c.issues[i].opd[(size_t)iq];
                    const RadOperand& s = c.issues[i].opd[(size_t)iq + 1];
                    CHECK_EQ(s.offset * 128, q.offset);
                    CHECK_EQ(s.rows, q.rows);
                    ++pairs;
                }
                CHECK(pairs > 0);
                int lane1 = 0;
                for (const auto& i : c.issues) lane1 += i.lane == 1;
                CHECK_EQ(lane1, sliced ? 4 * (int)L : 0);
                const std::map<std::string, int64_t> fused_lin = linears(b, c, T);
                const int64_t casts = fused_lin.count("cast f16") ? fused_lin.at("cast f16") : 0;
                CHECK_EQ(casts, band ? 4 * L * T : 0);

                /* the same GEMMs and casts over the same rows as the unfused step */
                RadBuilder u;
                CHECK_OK(model(u, false, false));
                RadBatch ub = one_prompt(T, out);
                RadCtx uc; uc.b = &u; uc.rank = 0; uc.world = world; uc.batch = &ub;
                gemma4_bf16::step(&uc, &ub);
                CHECK(uc.step_fail.empty());
                CHECK_LINT(u, &uc);
                CHECK(fused_lin == linears(u, uc, T));

                /* the slices issue the rows the whole step issues (the lossy wire runs it whole) */
                if (sliced) {
                    std::map<std::string, int64_t> sl = rows_by_op(b, c, T);
                    RadBuilder w;
                    CHECK_OK(model(w, true, true));
                    CHECK(!gemma4_bf16::g_model[0].overlap);
                    RadBatch wb = one_prompt(T, out);
                    RadCtx wc; wc.b = &w; wc.rank = 0; wc.world = world; wc.batch = &wb;
                    gemma4_bf16::step(&wc, &wb);
                    CHECK(wc.step_fail.empty());
                    sl.erase("kv_len_trim");
                    CHECK(sl == rows_by_op(w, wc, T));
                }
            }
        }

    /* At four ranks libr4d has no ar_rmsnorm_quant_i8g row: the junctions fuse, the all-reduce in
     * front of each is issued apart, and the prefill still runs as two slices. */
    for (const Fmt& f : fmts)
        for (const int64_t T : { (int64_t)1, (int64_t)4096 }) {
            const int32_t out[1] = { (int32_t)(T - 1) };
            RadBuilder b;
            b.refuse.insert("ar_rmsnorm_quant_i8g");
            b.encs = { { "attn_qkv.", f.e }, { "attn_o.", f.e }, { "ffn_gate_up.", f.e }, { "ffn_down.", f.e } };
            RadModelMeta meta = gemma4_meta();
            RadBuildCtx ctx = build_ctx(0, 4);
            ctx.max_tok = 4096;
            CHECK_OK(gemma4_bf16::declare(&b, &meta, &ctx));
            const gemma4_bf16::Model& m = gemma4_bf16::g_model[0];
            CHECK(m.fuse);
            CHECK(!m.fuse_ar);
            CHECK(m.overlap);
            CHECK(noted(b, "residual junctions: the all-reduce in front of each issued apart"));
            RadBatch batch = one_prompt(T, out);
            RadCtx c; c.b = &b; c.rank = 0; c.world = 4; c.batch = &batch;
            gemma4_bf16::step(&c, &batch);
            CHECK(c.step_fail.empty());
            CHECK_LINT(b, &c);
            CHECK_EQ(races(b, c), 0);
            const std::vector<std::string> ops = issued_ops(b, c);
            CHECK_EQ(count_issued(ops, "ar_rmsnorm_quant_i8g"), 0);
            CHECK_EQ(count_issued(ops, "rmsnorm_quant_i8g"), T > 1 ? 1 + 2 * (2 * 12 - 1) : 2 * 12);
            CHECK_EQ(count_issued(ops, "all_reduce"), T > 1 ? 1 + 4 * 12 : 1 + 2 * 12);
        }

    /* The E2B/E4B form (KV-shared layers, the per-layer branch) on the same grids. With q, k and v
     * apart, i8g's k and v read q's pair and the junctions fuse; an a4 linear shares no pair, so an
     * a4 trunk with q, k and v apart keeps its chain. With q|k|v one linear (and the KV-shared
     * layers' q on the same grid) it fuses, and its decode band reads the junctions' bf16 output. */
    struct E4 { const Fmt* f; bool qkv; bool fuse; };
    for (const E4 k : { E4{ &fmts[0], false, true }, E4{ &fmts[1], false, false },
                        E4{ &fmts[2], true, true } })
        for (int world : { 1, 2 })
            for (const int64_t T : { (int64_t)4, (int64_t)200 }) {
                RadBuilder b;
                const RadEncoding& e = k.f->e;
                b.encs = { { "attn_q.", e }, { "attn_o.", e }, { "ffn_gate_up.", e }, { "ffn_down.", e } };
                if (k.qkv) b.encs.push_back({ "attn_qkv.", e });
                else       for (const char* x : { "attn_k.", "attn_v." }) b.encs.push_back({ x, e });
                RadModelMeta meta = gemma4_e4b_meta();
                RadBuildCtx ctx = build_ctx(0, world);
                CHECK_OK(gemma4_bf16::declare(&b, &meta, &ctx));
                CHECK_EQ(gemma4_bf16::g_model[0].fuse, k.fuse);
                CHECK(!gemma4_bf16::g_model[0].overlap);
                static const int32_t outs[] = { 99, 199 };
                RadBatch batch = T == 4 ? decode_batch() : prefill_batch();
                if (T != 4) {
                    batch.n_tok = 200; batch.max_q_len = 100; batch.max_ctx_len = 100;
                    batch.out_ids = outs;
                }
                RadCtx c; c.b = &b; c.rank = 0; c.world = world; c.batch = &batch;
                gemma4_bf16::step(&c, &batch);
                CHECK(c.step_fail.empty());
                CHECK_LINT(b, &c);
                const std::vector<std::string> ops = issued_ops(b, c);
                CHECK_EQ(count_issued(ops, "rmsnorm_quant_i8g") + count_issued(ops, "ar_rmsnorm_quant_i8g"),
                         k.fuse ? 2 * 12 : 0);
            }
}

/* Where no loaded library declares libr4d's fused ops (a CPU-only build, where rad-convert and the
 * host backend run), asking for one is an error, so the 31B with its DFlash drafter asks first and
 * declares the chains: the junctions, the attention prologue, the gated quantiser, the folded
 * all-reduce, and the drafter's fused norm on the int8 grid. It declares on both grids, at one rank
 * and two, and never asks for an undeclared op. */
TEST(gemma4_31b_without_libr4d_declares_the_chains_and_asks_for_no_undeclared_op) {
    G431Df f;
    const RadModelMeta meta = f.meta();
    for (int i8 = 0; i8 < 2; ++i8)
        for (int world : { 1, 2 }) {
            RadBuilder b;
            g431df_encs(b, i8 == 1, true);
            for (const char* op : { "rmsnorm_quant_i8", "gelu_mul_quant_i8", "qkv_norm_rope",
                                    "qkv_norm_rope_kv_store", "ar_rmsnorm_quant_i8" })
                b.undeclared.insert(op);
            RadBuildCtx ctx = build_ctx(0, world);
            ctx.max_spec = 15;
            CHECK_OK(gemma4_bf16::declare(&b, &meta, &ctx));
            CHECK(b.asked_undeclared.empty());
            RadCtx c; c.b = &b; c.rank = 0; c.world = world;
            RadBatch batch = decode_batch();
            c.batch = &batch;
            gemma4_bf16::step(&c, &batch);
            CHECK(c.step_fail.empty());
            const std::vector<std::string> ops = issued_ops(b, c);
            CHECK_EQ(count_issued(ops, "rmsnorm_p"), 12);    /* the prologue's value norm, unfused */
            CHECK_EQ(count_issued(ops, "gelu_mul"), 12);
            batch.draft_pass = 1;
            RadCtx d; d.b = &b; d.rank = 0; d.world = world; d.batch = &batch;
            gemma4_bf16::step(&d, &batch);
            CHECK(d.step_fail.empty());
            CHECK_EQ(count_issued(issued_ops(b, d), "rmsnorm_quant_i8"), 0);
        }
}

/* The 31B's engine steps lint clean with z-lab's drafter, on both of the drafter's grids, at one,
 * two and four ranks (the first and last rank of each): a decode step, a mixed step, a prefill
 * chunk tall enough to run as two slices, and a verify step with the drafter's context and query
 * passes behind it. The lint holds the buffers each pass reads to what an earlier op of the step
 * wrote and the planner kept alive, across the passes, so a tap whose plane the planner let another
 * buffer share, or a drafter buffer read after its arena slot was reused, fails here. Eight
 * sequences at a block of 16 is 128 query rows, past every fused band the drafter has. Both trunk
 * layouts: q, k and v apart, and as one linear, where a one-row decode reads q in the row and a
 * taller step copies it out. */
TEST(gemma4_31b_steps_lint_clean_with_a_dflash_drafter) {
    G431Df f;
    const RadModelMeta meta = f.meta();
    for (int fused = 0; fused < 2; ++fused)
    for (int i8 = 0; i8 < 2; ++i8)
        for (int world : { 1, 2, 4 })
            for (int rank : { 0, world - 1 }) {
                if (world == 1 && rank > 0) continue;
                RadBuilder b;
                g431df_encs(b, i8 == 1, true, fused == 1);
                RadBuildCtx ctx = build_ctx(rank, world);
                ctx.max_tok = 2048;
                ctx.max_spec = 15;
                REQUIRE_EQ(gemma4_bf16::declare(&b, &meta, &ctx), RAD_OK);
                REQUIRE_EQ((int)b.drafter.kind, (int)RAD_DRAFT_BLOCK);
                for (const auto& k : { kit(b, { 1 }, {}), kit(b, { 1, 1, 1 }, {}),
                                       kit(b, { 8, 1 }, { 5 }), kit(b, {}, { 1500 }) }) {
                    const auto v = run_passes(b, gemma4_bf16::step, { k.get() }, rank, world);
                    CHECK_PASSES(b, v);
                }
                for (int64_t n_seq : { 2, 8 }) {
                    const auto ver = kit(b, std::vector<int>((size_t)n_seq, 16), {});
                    const auto ctxp = context_pass(b, *ver);
                    const auto qry = query_pass(b, n_seq, 16, 15);
                    const auto v = run_passes(b, gemma4_bf16::step,
                                              { ver.get(), ctxp.get(), qry.get() }, rank, world);
                    CHECK_PASSES(b, v);
                }
            }
}

/* ============ gemma4 31B + DFlash2: RedHatAI's speculators-format drafter ============ */
namespace {
/* The 31B fixture with a DFlash2 drafter in vLLM's speculators layout, as rad-convert merges
 * RedHatAI/gemma-4-31B-it-speculator.dflash2's config.json: the speculator's own keys at the top of
 * `draft.`, the decoder layers' config under `draft.transformer_layer_config.`, booleans as 1/0.
 * Taps at aux ids 1 5 9 (the residual entering those layers) for the fixture's twelve layers. */
struct G431Df2 {
    std::vector<const char*> keys, vals;
    G431Df2() {
        keys.assign(std::begin(k_gem4_keys), std::end(k_gem4_keys));
        vals.assign(std::begin(k_gem4_vals), std::end(k_gem4_vals));
        const char* kv[][2] = {
            { "draft.architectures", "[\"DFlash2DraftModel\"]" },
            { "draft.speculators_model_type", "dflash2" },
            { "draft.block_size", "8" },
            { "draft.mask_token_id", "4" },
            { "draft.aux_hidden_state_layer_ids", "[1, 5, 9]" },
            { "draft.selector_rank", "256" },
            { "draft.selector_top_k", "16" },
            { "draft.conv_kernel_size", "2" },
            { "draft.conv_group_size", "16" },
            { "draft.sample_from_anchor", "0" },
            { "draft.sliding_window_non_causal", "1" },
            { "draft.draft_vocab_size", "262144" },
            { "draft.transformer_layer_config.num_hidden_layers", "5" },
            { "draft.transformer_layer_config.head_dim", "256" },
            { "draft.transformer_layer_config.num_attention_heads", "32" },
            { "draft.transformer_layer_config.num_key_value_heads", "16" },
            { "draft.transformer_layer_config.intermediate_size", "21504" },
            { "draft.transformer_layer_config.rms_norm_eps", "1e-06" },
            { "draft.transformer_layer_config.rope_parameters.rope_theta", "10000.0" },
            { "draft.transformer_layer_config.hidden_size", "5376" },
            { "draft.transformer_layer_config.vocab_size", "262144" },
            { "draft.transformer_layer_config.hidden_act", "silu" },
            { "draft.transformer_layer_config.sliding_window", "2048" },
            { "draft.transformer_layer_config.use_sliding_window", "1" },
            { "draft.transformer_layer_config.layer_types",
              "[\"sliding_attention\", \"sliding_attention\", \"sliding_attention\", "
              "\"sliding_attention\", \"sliding_attention\"]" },
        };
        for (const auto& p : kv) { keys.push_back(p[0]); vals.push_back(p[1]); }
    }
    RadModelMeta meta() const {
        RadModelMeta m = gemma4_meta();
        m.n_kv   = (int)keys.size();
        m.kv_key = keys.data();
        m.kv_val = vals.data();
        return m;
    }
};

/* The -df2 recipe's grids: the drafter's linears at block fp8, its head copy int8 (or, without
 * `head8`, no 8-bit encoding, which leaves the 2-bit grid), and the trunk at w4a8 with q|k|v fused. */
void g431df2_encs(RadBuilder& b, bool head8) {
    g431df_encs(b, false, false, true);
    if (head8) b.encs.insert(b.encs.begin(), { "dflash.draft_head.", rad_enc_affine(RAD_I8, RAD_F16, 1, 128) });
}
}  /* namespace */

/* The 31B declares RedHatAI's DFlash2 drafter as a block drafter past its trunk, read from the
 * speculators layout: depth 7 (block 8, the anchor predicting nothing), mask 4, every layer on a
 * 2048-token window, non-causal, its own windowed KV group of 16 kv heads x 256, the taps on the
 * layers BEFORE the aux ids (1 5 9 -> 0 4 8), the trunk's table read unscaled, and its head on the
 * 8-bit copy, the candidates merged across ranks where the head is vocab-sharded. */
TEST(gemma4_31b_declares_redhats_dflash2_from_the_speculators_layout) {
    G431Df2 f;
    const RadModelMeta meta = f.meta();
    RadBuildCtx pc = build_ctx();
    pc.max_spec = 7;
    int taps[8] = {};
    CHECK_EQ(gemma4::dflash2_taps(&meta, &pc, 12, taps, 8), 3);
    CHECK_EQ(taps[0], 0);
    CHECK_EQ(taps[1], 4);
    CHECK_EQ(taps[2], 8);
    RadArchProbe p{};
    CHECK_OK(gemma4_bf16::probe(&meta, &p));
    CHECK_EQ(p.draft_depth, 7);
    CHECK_EQ(p.draft_depth_fixed, 1);
    CHECK_EQ(p.chain_pays, 1);   /* and with DFlash2 */

    for (int world : { 1, 4 })
    for (int head8 = 0; head8 < 2; ++head8) {
        RadBuilder b;
        g431df2_encs(b, head8 == 1);
        RadBuildCtx ctx = build_ctx(0, world);
        ctx.max_spec = 7;
        REQUIRE_EQ(gemma4_bf16::declare(&b, &meta, &ctx), RAD_OK);

        CHECK_EQ(b.drafter_name, std::string("dflash2"));
        CHECK_EQ((int)b.drafter.kind, (int)RAD_DRAFT_BLOCK);
        CHECK_EQ(b.drafter.depth, 7);
        CHECK_EQ((int)b.drafter.block, 8);
        CHECK_EQ(b.drafter.mask_token, 4);
        CHECK_EQ(b.drafter.window, 2048);
        CHECK_EQ(b.drafter.proposal, (rad_buf)buf_named(b, "dflash_tokens"));

        const rad_kvgroup kvd = kv_named(b, "kv_draft");
        REQUIRE(kvd != 0);
        CHECK_EQ((int)b.kv_groups[kvd - 1].d.kind, (int)RAD_KV_WINDOW);
        CHECK_EQ(b.kv_groups[kvd - 1].d.head_dim, 256);
        CHECK_EQ(b.kv_groups[kvd - 1].d.n_head_kv, 16 / world);

        const int src = buf_named(b, "dflash_src");
        REQUIRE(src > 0);
        CHECK_EQ(b.bufs[src - 1].d.shape[1], 3 * 5376);

        /* attention: head 256, gqa 2, non-causal, the window */
        int n_attn = 0;
        for (const auto& o : b.ops)
            if (o.op == "attn_paged" && pint(&o, "head_dim") == 256 && pint(&o, "window") == 2048 &&
                pint(&o, "causal") == 0) {
                ++n_attn;
                CHECK_EQ(pint(&o, "gqa"), 2);
            }
        CHECK_EQ(n_attn, 1);

        /* the drafter's lookup reads the trunk's table without Gemma's scale */
        const RecOp* te = find_op(b, "embed_lookup", 0);
        const RecOp* de = find_op(b, "embed_lookup", 1);
        REQUIRE(te != nullptr && de != nullptr);
        CHECK(te->w == de->w);
        CHECK_NEAR(pflt(te, "mult"), 73.5, 1e-9);
        CHECK(param(de, "mult") == nullptr);

        /* the head: 8-bit where the copy is int8, else the 2-bit grid; merged across ranks */
        bool head_seen = false;
        for (const auto& o : b.ops)
            if (o.op == "gemm_nt_q" && pint(&o, "K") == 5376 && pint(&o, "N") == 262144 / world) {
                head_seen = true;
                CHECK_EQ(pstr(&o, "dtype"), std::string(head8 ? "w8a8" : "w2a8"));
            }
        CHECK(head_seen);
        CHECK_EQ(count_op(b, "row_topk_merge"), world > 1 ? 1 : 0);
        CHECK_EQ(count_op(b, "dflash_select"), 1);
    }
}

/* DFlash2's two passes each run their attention prologue as one launch a layer where
 * qkv_norm_rope_kv_store resolves: the query pass with its q heads (8 a rank at four ranks; v_norm
 * 0), the context pass with none (n_head 0: the keys alone, q passed as k's buffer, which it does
 * not read). With the fold refused, both chains return: the norms, the rotaries and kv_store. */
TEST(gemma4_31b_dflash2_folds_both_passes_prologues) {
    G431Df2 f;
    const RadModelMeta meta = f.meta();
    const int L = 5;
    for (int off = 0; off < 2; ++off) {
        RadBuilder b;
        g431df2_encs(b, true);
        if (off) b.refuse.insert("qkv_norm_rope_kv_store");
        RadBuildCtx ctx = build_ctx(0, 4);
        ctx.max_tok = 2048;
        ctx.max_spec = 7;
        REQUIRE_EQ(gemma4_bf16::declare(&b, &meta, &ctx), RAD_OK);
        const auto ver = kit(b, { 8 }, {});
        const auto ctxp = context_pass(b, *ver);
        const auto qry = query_pass(b, 1, 8, 7);
        const auto v = run_passes(b, gemma4_bf16::step, { ctxp.get(), qry.get() }, 0, 4);
        REQUIRE(steps_ok(v));
        for (int p = 0; p < 2; ++p) {
            const RadCtx& c = *v[(size_t)p];
            int fused = 0;
            for (const RecIssue& is : c.issues) {
                const RecOp* o = b.op_of(is.op);
                if (!o || o->op != "qkv_norm_rope_kv_store") continue;
                ++fused;
                CHECK_EQ(pint(o, "n_head"), p == 0 ? 0 : 8);
                CHECK_EQ(pint(o, "v_norm"), 0);
                if (p == 0) {
                    REQUIRE(is.opd.size() >= 2);
                    CHECK_EQ(is.opd[0].handle, is.opd[1].handle);
                }
            }
            const std::vector<std::string> ops = issued_ops(b, c);
            CHECK_EQ(fused, off ? 0 : L);
            CHECK_EQ(count_issued(ops, "kv_store"), off ? L : 0);
            CHECK_EQ(count_issued(ops, "rope"), off ? (p == 0 ? L : 2 * L) : 0);
        }
    }
}

/* The block-16 DFlash2 drafter (the DBloom fine-tune) as a tree: its query pass also runs at its
 * short block of 8 rows (rad_drafter_short_block), whose selector grows a 7-node tree at an anchor
 * stride of 8, beside its own block's 15 at 16; a block it has no ops for fails the step. A
 * 7-node tree over the block-16 drafter (--num-speculative-tokens 7) declares the same short
 * block. At block 8 the drafter declares none. */
TEST(gemma4_31b_dflash2_block16_tree_runs_its_short_block) {
    for (int b16 = 0; b16 < 3; ++b16)
        for (int world : { 1, 4 }) {
            G431Df2 f;
            for (size_t i = 0; i < f.keys.size(); ++i)
                if (!std::strcmp(f.keys[i], "draft.block_size")) f.vals[i] = b16 ? "16" : "8";
            const int64_t own = b16 == 2 ? 7 : b16 ? 15 : 7;   /* the tree's nodes */
            const RadModelMeta meta = f.meta();
            RadBuilder b;
            g431df2_encs(b, true);
            RadBuildCtx ctx = build_ctx(0, world);
            ctx.max_tok = 2048;
            ctx.max_spec = (int)own;
            ctx.draft_tree = 1;
            REQUIRE_EQ(gemma4_bf16::declare(&b, &meta, &ctx), RAD_OK);
            REQUIRE(b.drafter_parents != 0);
            CHECK_EQ(b.drafter_short, b16 ? 8 : 0);
            const int64_t full = b16 ? 16 : 8;
            std::vector<int64_t> blocks = { full };
            if (b16) blocks.push_back(8);
            for (int64_t rows : blocks) {
                const auto qry = query_pass(b, 2, rows, rows - 1);
                const auto v = run_passes(b, gemma4_bf16::step, { qry.get() }, 0, world);
                REQUIRE(steps_ok(v));
                int64_t nodes = -1, stride = -1, n_tree = 0;
                for (const RecIssue& is : v[0]->issues)
                    if (const RecOp* o = b.op_of(is.op); o && o->op == "dflash_tree") {
                        nodes = pint(o, "nodes");
                        stride = pint(o, "anchor_stride");
                        ++n_tree;
                    }
                CHECK_EQ(n_tree, 1);
                CHECK_EQ(nodes, std::min<int64_t>(own, rows - 1));
                CHECK_EQ(stride, rows);
            }
            const auto qbad = query_pass(b, 2, 4, 3);
            const auto vb = run_passes(b, gemma4_bf16::step, { qbad.get() }, 0, world);
            CHECK(!vb[0]->step_fail.empty());
        }
}

/* DFlash2's query pass issues each residual add with the norm after it, as one add_rmsnorm where it
 * resolves: after every attention (the feed-forward norm) and every feed-forward (the next layer's
 * attention norm, after the last the final norm), ten on the 31B's five layers, no add left and
 * one plain norm (layer 0's, after the embedding). With add_rmsnorm refused, the pairs. */
TEST(gemma4_31b_dflash2_folds_each_residual_add_into_the_next_norm) {
    G431Df2 f;
    const RadModelMeta meta = f.meta();
    const int L = 5;
    for (int off = 0; off < 2; ++off) {
        RadBuilder b;
        g431df2_encs(b, true);
        if (off) b.refuse.insert("add_rmsnorm");
        RadBuildCtx ctx = build_ctx(0, 4);
        ctx.max_tok = 2048;
        ctx.max_spec = 7;
        REQUIRE_EQ(gemma4_bf16::declare(&b, &meta, &ctx), RAD_OK);
        const auto qry = query_pass(b, 1, 8, 7);
        const auto v = run_passes(b, gemma4_bf16::step, { qry.get() }, 0, 4);
        REQUIRE(steps_ok(v));
        const std::vector<std::string> ops = issued_ops(b, *v[0]);
        CHECK_EQ(count_issued(ops, "add_rmsnorm"), off ? 0 : 2 * L);
        CHECK_EQ(count_issued(ops, "add"), off ? 2 * L : 0);
        CHECK_EQ(count_issued(ops, "rmsnorm"), off ? 2 * L + 1 : 1);
    }
}

/* DFlash2's query pass reads the next GEMM's weight into the cache beside each of its all-reduces
 * (prefetch_beside, rad_arch.h): the layer's gate_up beside the attention's, the next layer's q --
 * after the last layer, the draft head -- beside the feed-forward's, and o's beside the attention,
 * 20 MB each, after the GEMM before it: on lane 0 where launches chain (prefetch_lane0), else on
 * lane 1 behind a join. One rank has no reduction to sit beside and declares none, and neither
 * does a library without `prefetch`. */
TEST(gemma4_31b_dflash2_query_pass_prefetches_beside_its_all_reduces) {
    G431Df2 f;
    const RadModelMeta meta = f.meta();
    const int L = 5;
    for (int world : { 1, 4 })
        for (int k = 0; k < 4; ++k) {
            const int off = k & 1, pf_lane = k < 2 ? 1 : 0;   /* lane 0 where launches chain */
            const ChainOn chain(pf_lane == 0);
            RadBuilder b;
            g431df2_encs(b, true);
            if (off) b.undeclared.insert("prefetch");
            RadBuildCtx ctx = build_ctx(0, world);
            ctx.max_tok = 2048;
            ctx.max_spec = 7;
            const int rc = gemma4_bf16::declare(&b, &meta, &ctx);
            REQUIRE_EQ(rc, RAD_OK);
            const auto qry = query_pass(b, 1, 8, 7);
            const auto v = run_passes(b, gemma4_bf16::step, { qry.get() }, 0, world);
            REQUIRE(steps_ok(v));
            const RadCtx& c = *v[0];
            const std::vector<std::string> ops = issued_ops(b, c);
            std::vector<std::string> read;
            for (size_t i = 0; i < c.issues.size(); ++i) {
                if (ops[i] != "prefetch") {
                    CHECK_EQ(c.issues[i].lane, 0);
                    continue;
                }
                CHECK_EQ(c.issues[i].lane, pf_lane);
                size_t g = i;   /* the GEMM before this read (and any read issued with it) */
                while (g > 0 && ops[g - 1] == "prefetch") --g;
                CHECK(g > 0 && ops[g - 1] == "gemm_nt_q" &&
                      ordered(c, g - 1, i));
                CHECK(i + 1 < ops.size() &&
                      (ops[i + 1] == "all_reduce" || ops[i + 1] == "qkv_norm_rope_kv_store" ||
                       ops[i + 1] == "prefetch"));
                const RecOp* o = b.op_of(c.issues[i].op);
                REQUIRE(o != nullptr && o->w.size() == 1);
                CHECK_EQ(pint(o, "bytes"), (int64_t)20 << 20);
                read.push_back(b.weights[o->w[0] - 1].name);
            }
            CHECK_EQ(races(b, c), 0);
            if (world == 1 || off) {
                CHECK(read.empty());
                continue;
            }
            /* a layer: o; the feed-forward's coefficient projection and gate_up; the next
             * layer's attention coefficient projection and q -- after the last, the draft head */
            REQUIRE_EQ((int)read.size(), 5 * L - 1);
            std::vector<std::string> want;
            for (int l = 0; l < L; ++l) {
                const std::string bl = "dflash.blk." + std::to_string(l) + ".";
                const std::string nx = "dflash.blk." + std::to_string(l + 1) + ".";
                for (const std::string& s : { bl + "attn_output", bl + "ffn_conv_proj",
                                              bl + "ffn_gate_up" })
                    want.push_back(s);
                if (l + 1 < L) { want.push_back(nx + "attn_conv_proj"); want.push_back(nx + "attn_q"); }
                else           want.push_back("dflash.draft_head");
            }
            for (size_t k = 0; k < want.size(); ++k) CHECK(read[k].find(want[k]) == 0);
        }
}

/* Every engine step with RedHatAI's DFlash2 behind the trunk lints clean at one, two and four ranks:
 * decode, a mixed step, a prefill chunk, and a verify step with the drafter's context and query
 * passes behind it (block 8). */
TEST(gemma4_31b_steps_lint_clean_with_a_dflash2_drafter) {
    G431Df2 f;
    const RadModelMeta meta = f.meta();
    for (int world : { 1, 2, 4 })
        for (int rank : { 0, world - 1 }) {
            if (world == 1 && rank > 0) continue;
            RadBuilder b;
            g431df2_encs(b, true);
            RadBuildCtx ctx = build_ctx(rank, world);
            ctx.max_tok = 2048;
            ctx.max_spec = 7;
            REQUIRE_EQ(gemma4_bf16::declare(&b, &meta, &ctx), RAD_OK);
            for (const auto& k : { kit(b, { 1 }, {}), kit(b, { 1, 1, 1 }, {}),
                                   kit(b, { 8, 1 }, { 5 }), kit(b, {}, { 1500 }) }) {
                const auto v = run_passes(b, gemma4_bf16::step, { k.get() }, rank, world);
                CHECK_PASSES(b, v);
            }
            for (int64_t n_seq : { 2, 8 }) {
                const auto ver = kit(b, std::vector<int>((size_t)n_seq, 8), {});
                const auto ctxp = context_pass(b, *ver);
                const auto qry = query_pass(b, n_seq, 8, 7);
                const auto v = run_passes(b, gemma4_bf16::step,
                                          { ver.get(), ctxp.get(), qry.get() }, rank, world);
                CHECK_PASSES(b, v);
            }
        }
}

/* DFlash2's fc, split by rows over the ranks and kept bit for bit. At four ranks each rank hands
 * over 1344 of c's 5376 columns and computes the 11 whole scale blocks covering them (1408 rows: a
 * span of the one stored weight, so a container converted before the split serves it), its window
 * starting 0 or 64 rows in; the GEMM takes its K split from the whole 5376 rows (split_n), and the
 * all_gather reads each window at the GEMM output's pitch and writes c whole. At two ranks a share
 * is 21 whole blocks; at one rank the fc is whole, and so is an MXFP4 fc at four (its GEMM picks
 * its own K split, so only block fp8 splits). */
TEST(gemma4_31b_dflash2_fc_splits_by_rows_without_changing_a_bit) {
    G431Df2 f;
    const RadModelMeta meta = f.meta();
    const int64_t E = 5376, K = 3 * E;   /* the fixture taps three trunk layers */
    struct Case { int world; int rank; int64_t lo, hi, share; };
    for (const Case cs : { Case{ 4, 0, 0, 1408, 1344 }, Case{ 4, 1, 1280, 2688, 1344 },
                           Case{ 4, 2, 2688, 4096, 1344 }, Case{ 4, 3, 3968, 5376, 1344 },
                           Case{ 2, 0, 0, 2688, 2688 }, Case{ 2, 1, 2688, 5376, 2688 },
                           Case{ 1, 0, 0, 0, 0 } }) {
        RadBuilder b;
        g431df2_encs(b, true);
        RadBuildCtx ctx = build_ctx(cs.rank, cs.world);
        ctx.max_tok = 2048;
        ctx.max_spec = 7;
        REQUIRE_EQ(gemma4_bf16::declare(&b, &meta, &ctx), RAD_OK);
        const RecWeight* fw = find_w(b, "dflash.fc.weight");
        const RecWeight* fs = find_w(b, "dflash.fc.scale");
        REQUIRE(fw != nullptr);
        REQUIRE(fs != nullptr);
        CHECK_EQ(fw->d.shape[1], K);
        CHECK(find_w(b, "dflash.fc_tail.weight") == nullptr);
        int split_gemms = 0, fc_gathers = 0;
        for (const RecOp& o : b.ops) {
            if (o.op == "gemm_nt_q" && pint(&o, "split_n") == E) {
                ++split_gemms;
                CHECK_EQ(pint(&o, "N"), (long long)(cs.hi - cs.lo));
            }
            if (o.op == "all_gather" && pint(&o, "row") == cs.share) {
                ++fc_gathers;
                /* The trunk's instance, and a range: a sizing declare may not change it. */
                const RecParam* ne = param(&o, "numel");
                REQUIRE(ne != nullptr);
                CHECK_EQ(ne->kind, (int)RAD_P_RANGE);
                CHECK_EQ(ne->ihi, (long long)(2048 * E));
                CHECK_EQ(pint(&o, "world_size"), (long long)cs.world);
            }
        }
        if (!cs.share) {
            CHECK_EQ(fw->d.shape[0], E);
            CHECK_EQ(fw->d.shard, RAD_SHARD_NONE);
            CHECK(!fw->span_set);
            CHECK_EQ(split_gemms, 0);
            continue;
        }
        CHECK_EQ(fw->d.shape[0], cs.hi - cs.lo);
        CHECK_EQ(fw->d.shard, RAD_SHARD_ROW);
        CHECK(fw->span_set);
        CHECK_EQ(fw->span_lo, cs.lo);
        CHECK_EQ(fw->span_hi, cs.hi);
        CHECK(fs->span_set);   /* the scale plane's span is in 128-row blocks */
        CHECK_EQ(fs->span_lo, cs.lo / 128);
        CHECK_EQ(fs->span_hi, cs.hi / 128);
        /* the window covers exactly this rank's share */
        CHECK(cs.lo <= cs.rank * cs.share && (cs.rank + 1) * cs.share <= cs.hi);
        CHECK_EQ(split_gemms, 1);
        CHECK_EQ(fc_gathers, 1);
    }

    /* An MXFP4 drafter: fc whole on every rank. */
    {
        RadBuilder b;
        g431df2_encs(b, true);
        for (auto& e : b.encs)
            if (e.first == "dflash.fc." || e.first == "dflash.blk.")
                e.second = rad_enc_affine(RAD_FP4E2M1, RAD_E8M0, 1, 32);
        RadBuildCtx ctx = build_ctx(1, 4);
        ctx.max_tok = 2048;
        ctx.max_spec = 7;
        REQUIRE_EQ(gemma4_bf16::declare(&b, &meta, &ctx), RAD_OK);
        const RecWeight* fw = find_w(b, "dflash.fc.weight");
        REQUIRE(fw != nullptr);
        CHECK_EQ(fw->d.shape[0], E);
        CHECK_EQ(fw->d.shard, RAD_SHARD_NONE);
        CHECK(find_w(b, "dflash.fc_tail.weight") == nullptr);
        for (const RecOp& o : b.ops) CHECK(pint(&o, "split_n") != E);
    }
}

/* Where the container holds q, k and v as one linear (a recipe naming blk.*.attn_qkv.weight), the
 * 31B declares one projection a layer -- q | k | v on a sliding layer, q | k on a global one, each
 * rank its slice of every part -- and none of the three apart, and the junction writes that
 * linear's int8 pair. The step: four GEMMs a layer instead of six (five on a global layer). A
 * global layer's attention reads q in the row (attn_paged_qrow); a sliding layer's reads it there
 * at one row and from attn_qs, copied out, at sixteen. */
TEST(gemma4_31b_takes_q_k_and_v_as_one_linear_where_the_container_holds_them_so) {
    G431Df f;
    const RadModelMeta meta = f.meta();
    const int64_t E = 5376, L = 12;
    for (int world : { 1, 4 }) {
        RadBuilder b;
        g431df_encs(b, false, true, true);
        RadBuildCtx ctx = build_ctx(0, world);
        ctx.max_tok = 2048;
        ctx.max_spec = 15;
        REQUIRE_EQ(gemma4_bf16::declare(&b, &meta, &ctx), RAD_OK);

        for (int64_t l = 0; l < L; ++l) {
            const bool global = (l + 1) % 6 == 0;
            const std::string pre = "blk." + std::to_string(l) + ".";
            const RecWeight* qkv = nullptr;
            for (const RecWeight& w : b.weights) {
                if (w.name == pre + "attn_qkv.weight") qkv = &w;
                for (const char* sep : { "attn_q.weight", "attn_k.weight", "attn_v.weight" })
                    CHECK(w.name != pre + sep);
            }
            REQUIRE(qkv);
            CHECK_EQ(qkv->d.shape[0], (global ? 32 * 512 + 4 * 512 : 32 * 256 + 2 * 16 * 256) / world);
            CHECK_EQ(qkv->d.shape[1], E);
            CHECK_EQ((int)qkv->d.n_row_parts, global ? 2 : 3);
        }

        for (const int q : { 1, 16, 40 }) {
            const auto k = kit(b, { q }, {});
            const auto v = run_passes(b, gemma4_bf16::step, { k.get() }, 0, world);
            CHECK_PASSES(b, v);
            const std::vector<std::string> ops = issued_ops(b, *v[0]);
            CHECK_EQ(count_issued(ops, "gemm_nt_q"), (int)(4 * L));
            /* the sliding layers read the row up to 32 rows a sequence (gqa 2), copy q out above */
            const bool dec = q <= 32;
            CHECK_EQ(count_issued(ops, "attn_paged_qrow"), dec ? 12 : 2);
            CHECK_EQ(count_issued(ops, "attn_paged"), dec ? 0 : 10);
            CHECK_EQ(count_issued(ops, "quant_act_i8"), (int)L);   /* o_proj's input only */
            CHECK_EQ(count_writes_to(b, *v[0], buf_named(b, "attn_qs")), dec ? 0 : 10);
            /* the GEMM, then qkv_norm_rope in place */
            CHECK_EQ(count_writes_to(b, *v[0], buf_named(b, "attn_qkvs")), 2 * 10);
            CHECK_EQ(count_writes_to(b, *v[0], buf_named(b, "attn_qkvg")), 2 * 2);
        }

        /* Where attn_paged_qrow is not served: attn_paged everywhere, q in the row at one row and
         * copied out above it. */
        RadBuilder r;
        g431df_encs(r, false, true, true);
        r.refuse.insert("attn_paged_qrow");
        REQUIRE_EQ(gemma4_bf16::declare(&r, &meta, &ctx), RAD_OK);
        for (const int q : { 1, 16 }) {
            const auto k = kit(r, { q }, {});
            const auto v = run_passes(r, gemma4_bf16::step, { k.get() }, 0, world);
            CHECK_PASSES(r, v);
            const std::vector<std::string> ops = issued_ops(r, *v[0]);
            CHECK_EQ(count_issued(ops, "attn_paged_qrow"), 0);
            CHECK_EQ(count_issued(ops, "attn_paged"), 12);
            CHECK_EQ(count_writes_to(r, *v[0], buf_named(r, "attn_qs")), q == 1 ? 0 : 10);
            CHECK_EQ(count_writes_to(r, *v[0], buf_named(r, "attn_qg")), q == 1 ? 0 : 2);
        }
    }
}

/* ==================================================================== the step lint, checked */

namespace {

/* A hand-built program for the lint's own checks: two transients of one arena, A and X, and four
 * ops declared in the order write A, read A, write X, read X, so A lives over ops 1..2 and X over
 * 3..4 and the plan may give them the same bytes. A KV group binds layer 0 only. */
struct LintProgram {
    RadBuilder b;
    rad_buf    A = 0, X = 0;
    rad_op     wA = 0, rA = 0, wX = 0, rX = 0;
    rad_kvgroup kv = 0;
    LintProgram() {
        RadBufDecl d{};
        d.dtype = RAD_BF16; d.rank = 2; d.shape[0] = 8; d.shape[1] = 16;
        A = rad_decl_buffer(&b, "A", &d);
        X = rad_decl_buffer(&b, "X", &d);
        wA = rw(b, "fill", {}, { A });
        rA = rw(b, "copy", { A }, {});
        wX = rw(b, "fill", {}, { X });
        rX = rw(b, "copy", { X }, {});
        RadKVGroupDecl g{};
        g.kind = RAD_KV_FULL; g.dtype = RAD_BF16; g.n_head_kv = 1; g.head_dim = 16;
        kv = rad_decl_kv_group(&b, "kv", &g);
        rad_bind_layer_kv(&b, 0, kv);
    }
    static rad_op rw(RadBuilder& b, const char* name, std::initializer_list<rad_buf> r,
                     std::initializer_list<rad_buf> w) {
        const rad_op h = rad_decl_op(&b, name, nullptr, 0, nullptr, 0);
        rad_op_reads(&b, h, r.begin(), (int)r.size());
        rad_op_writes(&b, h, w.begin(), (int)w.size());
        return h;
    }
    std::vector<std::string> lint(std::initializer_list<std::pair<rad_op, RadOperand>> issues) {
        RadCtx c{ .b = &b };
        for (const auto& [op, o] : issues) rad_issue(&c, op, &o, 1, RAD_N_BATCH);
        return lint_step(b, { &c });
    }
};

bool any_has(const std::vector<std::string>& v, const char* s) {
    for (const auto& x : v) if (has(x, s)) return true;
    return false;
}

}  /* namespace */

/* The lint's rules, each on a program built to break exactly one of them. A lint that cannot
 * fire would let every plugin test below pass vacuously. */
TEST(the_step_lint_reports_each_rule_it_checks) {
    {   /* Issued in declaration order: nothing to report. */
        LintProgram p;
        const auto f = p.lint({ { p.wA, RAD_B(p.A) }, { p.rA, RAD_B(p.A) },
                                { p.wX, RAD_B(p.X) }, { p.rX, RAD_B(p.X) } });
        CHECK_EQ(report_lint(f), (size_t)0);
    }
    {   /* X written between A's write and its read, with disjoint planned ranges. */
        LintProgram p;
        const auto f = p.lint({ { p.wA, RAD_B(p.A) }, { p.wX, RAD_B(p.X) },
                                { p.rA, RAD_B(p.A) }, { p.rX, RAD_B(p.X) } });
        REQUIRE_EQ(f.size(), (size_t)1);
        CHECK(has(f[0], "reads 'A' (ops 1..2) after a write of 'X' (ops 3..4)"));
    }
    {   /* The same order is safe when A stays live through X's ops: the plan keeps them apart. */
        LintProgram p;
        rad_op_reads(&p.b, p.rX, &p.A, 1);
        const auto f = p.lint({ { p.wA, RAD_B(p.A) }, { p.wX, RAD_B(p.X) },
                                { p.rA, RAD_B(p.A) }, { p.rX, RAD_B(p.X) } });
        CHECK_EQ(report_lint(f), (size_t)0);
    }
    {   /* An op issued with a buffer outside the buffer's planned ops. */
        LintProgram p;
        const auto f = p.lint({ { p.wA, RAD_B(p.A) }, { p.wX, RAD_B(p.A) } });
        CHECK(any_has(f, "undeclared use of 'A' (planned ops 1..2)"));
    }
    {   /* Rows past the declared extent, and an offset that runs a slice off the end. */
        LintProgram p;
        CHECK(any_has(p.lint({ { p.wA, RAD_B_N(p.A, 0, 9) } }), "span past 'A'"));
        CHECK(any_has(p.lint({ { p.wA, RAD_B_N(p.A, 16 * 7 + 1, 1) } }), "span past 'A'"));
        CHECK_EQ(report_lint(p.lint({ { p.wA, RAD_B_N(p.A, 16 * 7, 1) } })), (size_t)0);
        /* A column slice keeps the declared pitch: 8 rows of the last 4 columns fit. */
        RadOperand col = RAD_B_COL(p.A, 12, 4);
        col.rows = 8;
        CHECK_EQ(report_lint(p.lint({ { p.wA, col } })), (size_t)0);
        col.offset = 13;
        CHECK(any_has(p.lint({ { p.wA, col } }), "span past 'A'"));
    }
    {   /* A fused op that did not resolve, issued anyway. */
        LintProgram p;
        CHECK(any_has(p.lint({ { RAD_NULL_HANDLE, RAD_B(p.A) } }), "null op issued"));
    }
    {   /* A transient read before anything in the step wrote it. */
        LintProgram p;
        CHECK(any_has(p.lint({ { p.rA, RAD_B(p.A) } }),
                      "reads 'A' before any issue of this step wrote it"));
    }
    {   /* A cache operand naming a layer no binding gave the group. */
        LintProgram p;
        CHECK_EQ(report_lint(p.lint({ { p.wA, RAD_KV(p.kv, 0) } })), (size_t)0);
        CHECK(any_has(p.lint({ { p.wA, RAD_KV(p.kv, 1) } }), "layer 1 is not bound"));
    }
    {   /* A GEMM fed a column slice narrower than its buffer; the whole width is fine. */
        LintProgram p;
        const rad_op mm = LintProgram::rw(p.b, "gemm_nt", { p.A }, { p.X });
        const RadOperand half = RAD_B_COL(p.A, 0, 8), whole = RAD_B_COL(p.A, 0, 16);
        CHECK(any_has(p.lint({ { p.wA, RAD_B(p.A) }, { mm, half } }), "not contiguous"));
        CHECK_EQ(report_lint(p.lint({ { p.wA, RAD_B(p.A) }, { mm, whole } })), (size_t)0);
    }
    {   /* A raw pointer into a buffer counts as that buffer. */
        LintProgram p;
        RadCtx c{ .b = &p.b };
        const RadOperand o = RAD_P_T((char*)rad_buf_ptr(&c, p.A) + 32, RAD_BF16);
        CHECK(any_has(p.lint({ { p.wX, o } }), "undeclared use of 'A' through a raw pointer"));
    }
}

/* ====================================================== qwen35_fp8 and qwen35moe_fp8 */

namespace {

/* Qwen3.8-27B-FP8's shape cut to the eight-layer fixture, its MTP head declared. */
MetaKV q35fp8_meta() {
    MetaKV k(qwen35_meta());
    k.m.quant = "fp8_e4m3";
    k.m.name  = "test-qwen35-27b-fp8";
    k.set("qwen35.nextn_predict_layers", "1");
    return k;
}

/* The 35B-A3B's routed feed-forward on the same trunk: 16 experts of 512, 4 a token, and a shared
 * expert of 512 (cut from 256 / 8 at 512). `n_ff` is the expert width, as rad-convert writes it. */
MetaKV q35moe_meta() {
    MetaKV k = q35fp8_meta();
    k.m.name = "test-qwen35-35b-a3b";
    k.m.n_ff = 512;
    k.m.n_expert = 16;
    k.m.n_expert_used = 4;
    k.set("shared_expert_intermediate_size", "512");
    return k;
}

/* The 35B-A3B-VL: the routed trunk with the Qwen3.5 vision tower beside it, as Sage-A1.5 and
 * Ornith-1.5 carry it. The fixture's trunk is q35fp8_meta's (5120 wide), so the tower emits
 * that width; the shipped checkpoints' tower is 2048, the real trunk's width. */
MetaKV q35moe_vl_meta() {
    MetaKV k = q35moe_meta();
    k.set("vision_config.depth", "2")
     .set("vision_config.hidden_size", "1152")
     .set("vision_config.num_heads", "16")
     .set("vision_config.intermediate_size", "4304")
     .set("vision_config.patch_size", "16")
     .set("vision_config.temporal_patch_size", "2")
     .set("vision_config.in_channels", "3")
     .set("vision_config.spatial_merge_size", "2")
     .set("vision_config.out_hidden_size", "5120")
     .set("vision_config.num_position_embeddings", "2304")
     .set("vision_config.deepstack_visual_indexes", "")
     .set("vision_config.hidden_act", "gelu_pytorch_tanh");
    return k;
}

/* A DFlash2 drafter merged under `draft.`: two layers reading trunk layers 1, 3 and 5, a block
 * of 8 (seven drafts), the selector of rank 64 over 8 candidates. */
MetaKV with_dflash2(MetaKV k) {
    k.set("draft.architectures", "DFlash2DraftModel")
     .set("draft.num_hidden_layers", "2")
     .set("draft.head_dim", "128")
     .set("draft.num_attention_heads", "32")
     .set("draft.num_key_value_heads", "8")
     .set("draft.intermediate_size", "8192")
     .set("draft.rms_norm_eps", "1e-06")
     .set("draft.rope_theta", "10000000")
     .set("draft.vocab_size", "248320")
     .set("draft.dflash_config.target_layer_ids", "1 3 5")
     .set("draft.dflash_config.block_size", "8")
     .set("draft.dflash_config.mask_token_id", "248070")
     .set("draft.dflash_config.selector_rank", "64")
     .set("draft.dflash_config.selector_top_k", "8")
     .set("draft.dflash_config.conv_kernel_size", "2")
     .set("draft.dflash_config.conv_group_size", "16");
    return k;
}

/* Every gemm_nt handle a pass issues is issued once: the bf16 GEMMs take a whole pass in one
 * launch (libr4d's bf16 row serves M to 65536), so a slice loop would be a stale band. */
bool each_gemm_nt_once(const RadBuilder& b, const RadCtx& c) {
    std::map<rad_op, int> n;
    for (const auto& i : c.issues) {
        const RecOp* o = b.op_of(i.op);
        if (o && o->op == "gemm_nt") ++n[i.op];
    }
    for (const auto& [op, k] : n)
        if (k != 1) {
            fprintf(stderr, "    gemm_nt op %u issued %d times in one pass\n", (unsigned)op, k);
            return false;
        }
    return true;
}

/* The engine steps a serial-drafter or block-drafter model runs, each linted whole: decode,
 * prefill, a mixed step, and a verify followed by the drafter's passes. */
template <class Fn>
void lint_qwen35_fp8_family(Fn declare, StepFn step, const RadModelMeta* meta, int max_spec,
                            bool block_drafter, int64_t block) {
    for (int world : { 1, 2 })
        for (int rank = 0; rank < world; ++rank) {
            RadBuilder b;
            RadBuildCtx ctx = spec_ctx(rank, world, max_spec);
            REQUIRE_EQ(declare(&b, meta, &ctx), RAD_OK);
            const auto dec = kit(b, { 1, 1, 1, 1 }, {});
            const auto pre = kit(b, {}, { 32, 32 });
            const auto mix = kit(b, { 1, 1 + max_spec }, { 6 });
            const auto ver = kit(b, std::vector<int>(4, 1 + max_spec), {});
            for (const Kit* k : { dec.get(), pre.get(), mix.get() }) {
                const auto v = run_passes(b, step, { k }, rank, world);
                CHECK_PASSES(b, v);
            }
            std::vector<std::unique_ptr<Kit>> passes;
            if (block_drafter) {
                passes.push_back(context_pass(b, *ver));
                passes.push_back(query_pass(b, 4, block, block - 1));
            } else {
                passes.push_back(history_pass(b, *ver));
                for (int r = 2; r <= max_spec; ++r) passes.push_back(round_pass(b, 4, r));
            }
            std::vector<const Kit*> all = { ver.get() };
            for (const auto& p : passes) all.push_back(p.get());
            const auto v = run_passes(b, step, all, rank, world);
            CHECK_PASSES(b, v);
            for (size_t i = 1; i < v.size(); ++i) CHECK(each_gemm_nt_once(b, *v[i]));
            if (!block_drafter || block <= 4) continue;
            /* The short block (rad_drafter_short_block): a query pass staged at 4 rows a sequence
             * runs the short ops, its selector proposing 3; a block with no ops fails the step. */
            CHECK_EQ(b.drafter_short, 4);
            const auto ctx2 = context_pass(b, *ver);
            const auto qs = query_pass(b, 4, b.drafter_short, b.drafter_short - 1);
            const auto vs = run_passes(b, step, { ver.get(), ctx2.get(), qs.get() }, rank, world);
            CHECK_PASSES(b, vs);
            CHECK(vs[2]->step_fail.empty());
            int64_t sel_steps = -1, sel_stride = -1;
            for (const RecIssue& i : vs[2]->issues)
                if (const RecOp* o = b.op_of(i.op); o && o->op == "dflash_select") {
                    sel_steps = pint(o, "steps");
                    sel_stride = pint(o, "anchor_stride");
                }
            CHECK_EQ(sel_steps, 3);
            CHECK_EQ(sel_stride, 4);
            const auto qbad = query_pass(b, 4, 6, 5);
            const auto vb = run_passes(b, step, { qbad.get() }, rank, world);
            CHECK(!vb[0]->step_fail.empty());
        }
}

}  /* namespace */

/* The GDN state cache's width is a deployment's choice: f32 by default, f16 under
 * RadBuildCtx::state_dtype (--state-cache-dtype f16), which the probe says the plugin serves. */
TEST(qwen35_fp8_gdn_state_is_f32_unless_the_deployment_asks_f16) {
    MetaKV mk = q35fp8_meta();
    RadArchProbe pb{};
    CHECK_OK(qwen35_fp8::probe(mk.meta(), &pb));
    CHECK_EQ(pb.state_f16_ok, 1);
    for (uint32_t want : { (uint32_t)0, (uint32_t)RAD_F16 }) {
        RadBuilder b;
        RadBuildCtx ctx = build_ctx();
        ctx.state_dtype = want;
        const int rc = stderr_of_rc([&] { return qwen35_fp8::declare(&b, mk.meta(), &ctx); });
        REQUIRE_EQ(rc, RAD_OK);
        int n = 0;
        for (const RecKV& g : b.kv_groups)
            if (g.name == "kv_gdn_state") {
                ++n;
                CHECK_EQ(g.d.dtype, want == RAD_F16 ? RAD_F16 : RAD_F32);
            }
        CHECK_EQ(n, 1);
        CHECK_EQ(noted(b, "GDN state cache f16"), want == RAD_F16);
    }
}

/* The fp8 sibling of qwen35_bf16: the same layers with every large linear a block-fp8 gemm_nt_q
 * read at fp8a8, one quantiser per activation, and the attention's output gate, multiply and
 * quantiser fused into gate_quant_fp8 (the sigmoid/mul pair is the bf16-linear form only). The
 * delta net's a|b projection stays bf16: its 48 rows are not a whole 128-row scale block. */
TEST(qwen35_fp8_declares_fp8_linears_and_the_fused_output_gate) {
    MetaKV mk = q35fp8_meta();
    RadBuilder b;
    RadBuildCtx ctx = build_ctx();
    REQUIRE_EQ(qwen35_fp8::declare(&b, mk.meta(), &ctx), RAD_OK);
    int q = 0;
    for (const auto& o : b.ops) {
        if (o.op != "gemm_nt_q") continue;
        ++q;
        CHECK_EQ(pstr(&o, "dtype"), std::string("fp8a8"));
        CHECK_EQ(pint(&o, "group"), 128);
    }
    /* q|gate, k, v, o for 2 attention layers; qkv|z and out for 6 delta-net layers; gate_up and
     * down for 8 feed-forwards. */
    CHECK_EQ(q, 2 * 4 + 6 * 2 + 8 * 2);
    CHECK_EQ(count_op(b, "gate_quant_fp8"), 2);
    CHECK_EQ(count_op(b, "sigmoid"), 0);
    CHECK_EQ(count_op(b, "mul"), 0);
    CHECK_EQ(count_op(b, "gemm_nt"), 6);
    for (const auto& o : b.ops)
        if (o.op == "gemm_nt") CHECK(in(o.writes, (rad_buf)buf_named(b, "gdn_ab")));
    for (const auto& o : b.ops)
        if (o.resolved) CHECK(o.uses_declared);
    for (const auto& w : b.weights)
        if (!w.d.source) CHECK(find_map(b, w.name) != nullptr);
    /* The lfm2-only rows are that model's own declarations: nothing here names one, so every op
     * resolves to the row it always did (gemm_nt keeps its band, rmsnorm and rope their launches). */
    for (const auto& o : b.ops) {
        CHECK(o.op != "gemm_nt_q_short");
        CHECK(o.op != "gemm_nt_q_gated_wide");
        CHECK(o.op != "rmsnorm_rows");
        CHECK(o.op != "rope_rows");
    }
    /* No speculation: no head, no drafter. */
    CHECK_EQ((int)b.drafter.kind, (int)RAD_DRAFT_NONE);
    CHECK(find_b(b, "mtp_x") == nullptr);
}

/* On an MXFP4 trunk the feed-forward's gated fold (gate_up, silu_mul and down's quantiser in one
 * launch) is declared over 1..16 rows, libr4d's gated_gemv (1..8) and part of gated_gemv_wide's
 * (9..64) band: a verify step of one or two sequences at speculation 7 (8 or 16 rows) issues it
 * once a layer at the step's height and no gated_quant_fp8; a taller one (24..64 rows) the unfused
 * gate_up and gated_quant_fp8. */
TEST(qwen35_fp8_mxfp4_feed_forward_folds_verify_steps_up_to_16_rows) {
    MetaKV mk = with_dflash2(q35fp8_meta());
    const RadEncoding mx = rad_enc_affine(RAD_FP4E2M1, RAD_E8M0, 1, rad::arch::RAD_MX_GROUP);
    const int L = 8;
    for (int rank = 0; rank < 2; ++rank) {
        RadBuilder b;
        b.encs = { { "blk.", mx } };
        RadBuildCtx ctx = spec_ctx(rank, 2, 7);
        ctx.max_tok = 2048;
        REQUIRE_EQ(stderr_of_rc([&] { return qwen35_fp8::declare(&b, mk.meta(), &ctx); }), RAD_OK);
        int folds = 0;
        for (const auto& o : b.ops)
            if (o.op == "gemm_nt_q_gated_mx" && !o.w.empty() &&
                b.weights[o.w[0] - 1].name.rfind("blk.", 0) == 0) {
                ++folds;
                CHECK_EQ(pstr(&o, "act"), std::string("silu"));
                CHECK_EQ(param(&o, "M")->ihi, 16);
            }
        CHECK_EQ(folds, L);
        for (int n = 1; n <= 8; ++n) {
            const auto k = kit(b, std::vector<int>((size_t)n, 8), {});
            const auto v = run_passes(b, qwen35_fp8::step, { k.get() }, rank, 2);
            CHECK_PASSES(b, v);
            const std::vector<std::string> ops = issued_ops(b, *v[0]);
            const bool fold = 8 * n <= 16;
            int gated = 0;
            for (size_t i = 0; i < ops.size(); ++i)
                if (ops[i] == "gemm_nt_q_gated_mx") {
                    ++gated;
                    CHECK_EQ(v[0]->issues[i].n, 8 * n);
                }
            CHECK_EQ(gated, fold ? L : 0);
            CHECK_EQ(count_issued(ops, "gated_quant_fp8"), fold ? 0 : L);
        }
    }
}

/* At two ranks each delta-net layer reads its out-projection into the on-die cache beside the decode
 * recurrent update (GdnFP8::op_pf_out): a `prefetch` of the whole projection, issued right before
 * the update on steps of up to four decode sequences and 32 rows, none on a step of five or more
 * sequences, on a prompt's rows or at one rank. */
TEST(qwen35_fp8_reads_the_delta_net_out_projection_beside_its_decode_update) {
    MetaKV mk = with_dflash2(q35fp8_meta());
    const RadEncoding mx = rad_enc_affine(RAD_FP4E2M1, RAD_E8M0, 1, rad::arch::RAD_MX_GROUP);
    const int n_gdn = 6;
    for (int world : { 1, 2 }) {
        RadBuilder b;
        b.encs = { { "blk.", mx } };
        RadBuildCtx ctx = spec_ctx(0, world, 7);
        ctx.max_tok = 2048;
        REQUIRE_EQ(stderr_of_rc([&] { return qwen35_fp8::declare(&b, mk.meta(), &ctx); }), RAD_OK);
        int declared = 0;
        for (const auto& o : b.ops)
            if (o.op == "prefetch" && o.w.size() == 1 &&
                b.weights[o.w[0] - 1].name.find("ssm_out") != std::string::npos) {
                ++declared;
                CHECK_EQ(pint(&o, "bytes"), (int64_t)8 << 20);
            }
        CHECK_EQ(declared, world > 1 ? n_gdn : 0);

        /* (decode sequences, rows each, prompt rows) -> whether the reads go */
        struct Case { int seqs, rows, prompt; bool reads; };
        for (const Case& cs : { Case{ 1, 8, 0, true }, Case{ 2, 8, 0, true }, Case{ 4, 8, 0, true },
                                Case{ 4, 1, 0, true }, Case{ 5, 4, 0, false }, Case{ 8, 4, 0, false },
                                Case{ 0, 0, 64, false }, Case{ 2, 8, 64, false } }) {
            const auto k = kit(b, std::vector<int>((size_t)cs.seqs, cs.rows),
                               cs.prompt ? std::vector<int>{ cs.prompt } : std::vector<int>{});
            const auto v = run_passes(b, qwen35_fp8::step, { k.get() }, 0, world);
            CHECK_PASSES(b, v);
            const std::vector<std::string> ops = issued_ops(b, *v[0]);
            int updates = 0, beside = 0;
            for (size_t i = 0; i < ops.size(); ++i)
                if (ops[i] == "gdn_conv_recurrent_update" || ops[i] == "gdn_recurrent_update") {
                    ++updates;
                    if (i > 0 && ops[i - 1] == "prefetch") ++beside;
                }
            CHECK_EQ(updates, cs.seqs ? n_gdn : 0);
            CHECK_EQ(beside, cs.reads && world > 1 ? n_gdn : 0);
        }
    }
}

/* Every engine step the dense fp8 model runs lints clean at one and two ranks, the MTP head's
 * history pass and rounds included. */
TEST(qwen35_fp8_steps_lint_clean_with_its_mtp_head) {
    MetaKV mk = q35fp8_meta();
    lint_qwen35_fp8_family(qwen35_fp8::declare, qwen35_fp8::step, mk.meta(), 3, false, 0);
}

/* A mixed step's dense attention is issued once per band (AttnGatedFP8::step): the decode
 * sequences as a prefix at their own band, then the prefill chunks at the op's top band with
 * their per-sequence arrays past the decode sequences and q, out and cu at absolute rows. A pure
 * step issues one attention a layer. */
TEST(qwen35_fp8_issues_a_mixed_steps_attention_once_per_band) {
    MetaKV mk = q35fp8_meta();
    RadBuilder b;
    RadBuildCtx ctx = build_ctx();
    REQUIRE_EQ(qwen35_fp8::declare(&b, mk.meta(), &ctx), RAD_OK);
    /* A verify of 4 and a plain decode beside a 6-row chunk over 20 tokens of history. */
    const auto mixed = kit(b, { 4, 1 }, { 6 }, 20);
    const auto dec   = kit(b, { 4, 1 }, {});
    const auto pre   = kit(b, {}, { 6 }, 20);
    auto attn = [&](const Kit& k) {
        const auto v = run_passes(b, qwen35_fp8::step, { &k });
        CHECK(steps_ok(v));
        CHECK_LINT(b, v[0].get());
        std::vector<RecIssue> out;
        for (const auto& i : v[0]->issues) {
            const RecOp* o = b.op_of(i.op);
            if (o && o->op == "attn_paged") out.push_back(i);
        }
        return out;
    };
    /* two attention layers in the fixture */
    CHECK_EQ(attn(*dec).size(), (size_t)2);
    CHECK_EQ(attn(*pre).size(), (size_t)2);
    const auto m = attn(*mixed);
    REQUIRE_EQ(m.size(), (size_t)4);
    const int32_t* table = mixed->table.data();
    const int32_t* used  = mixed->used.data();
    const int32_t* cu    = mixed->cu.data();
    for (size_t l = 0; l < 2; ++l) {
        const RecIssue& d = m[2 * l];
        const RecIssue& p = m[2 * l + 1];
        REQUIRE(d.opd.size() == 8 && p.opd.size() == 8);
        CHECK_EQ(d.n, (int64_t)4);                       /* the decode band: the verify's 4 */
        CHECK_EQ(d.opd[0].rows, (int64_t)5);             /* q: the 5 decode rows */
        CHECK(d.opd[2].raw == (void*)table);  CHECK_EQ(d.opd[2].rows, (int64_t)2);
        CHECK(d.opd[3].raw == (void*)used);   CHECK_EQ(d.opd[3].rows, (int64_t)2);
        CHECK(d.opd[6].raw == (void*)cu);     CHECK_EQ(d.opd[6].rows, (int64_t)3);
        CHECK_EQ(d.opd[7].rows, (int64_t)5);
        CHECK_EQ(p.n, (int64_t)256);                     /* the top band, whatever the chunk */
        CHECK_EQ(p.opd[0].rows, (int64_t)11);            /* q and out whole: cu is absolute */
        CHECK(p.opd[2].raw == (void*)(table + 2 * 16));  CHECK_EQ(p.opd[2].rows, (int64_t)1);
        CHECK(p.opd[3].raw == (void*)(used + 2));        CHECK_EQ(p.opd[3].rows, (int64_t)1);
        CHECK(p.opd[6].raw == (void*)(cu + 2));          CHECK_EQ(p.opd[6].rows, (int64_t)2);
        CHECK_EQ(p.opd[7].rows, (int64_t)11);
        CHECK_EQ(d.opd[1].handle, p.opd[1].handle);      /* the same layer's cache */
        CHECK_EQ(d.opd[1].offset, p.opd[1].offset);
    }
    /* A chunk within the decode row's band still goes to the top band (the decode row's scratch
     * is sized for its own band); a chunk no longer than the verify blocks beside it keeps one
     * launch at their band (r4d_selftest attn_mixed_step checks both halves' scratch). */
    const auto shortc = kit(b, { 3, 2 }, { 4 }, 20);
    const auto m2 = attn(*shortc);
    REQUIRE_EQ(m2.size(), (size_t)4);
    for (size_t l = 0; l < 2; ++l) {
        CHECK_EQ(m2[2 * l].n, (int64_t)3);
        CHECK_EQ(m2[2 * l + 1].n, (int64_t)256);
        CHECK_EQ(m2[2 * l + 1].opd[0].rows, (int64_t)9);
    }
    const auto tiny = kit(b, { 4, 3 }, { 2 }, 20);
    const auto m3 = attn(*tiny);
    REQUIRE_EQ(m3.size(), (size_t)2);
    for (const RecIssue& i : m3) {
        CHECK_EQ(i.n, (int64_t)4);
        CHECK_EQ(i.opd[0].rows, (int64_t)9);
        CHECK_EQ(i.opd[6].rows, (int64_t)4);
    }
}

namespace {

/* Every trunk and MTP linear of a qwen35 container in the 4-bit form an int4 W4A16 release
 * imports to: u4 codes, an f16 scale and a u4 zero point per 128 of K. */
std::vector<std::pair<std::string, RadEncoding>> int4_linears() {
    RadEncoding w4 = rad_enc_affine(RAD_U4, RAD_F16, 1, 128);
    rad_enc_add_plane(&w4, "zero", RAD_U4, 1, 128);
    std::vector<std::pair<std::string, RadEncoding>> e;
    for (const char* k : { "attn_qg.weight", "attn_k.weight", "attn_v.weight",
                           "attn_output.weight", "ssm_inz.weight", "ssm_out.weight",
                           "ffn_gate_up.weight", "ffn_down.weight" })
        e.emplace_back(k, w4);
    return e;
}

int qwen35_fp8_int4_declare(RadBuilder* b, const RadModelMeta* m, const RadBuildCtx* c) {
    b->encs = int4_linears();
    return qwen35_fp8::declare(b, m, c);
}

}  /* namespace */

/* An int4 container's linears are read by the 4-bit GEMMs over their input's bf16 plane: at or
 * below 64 rows w4a16_asym narrows that plane on load, above that quant_act_i8g's int8 codes and
 * w4a8i8_asym, both over the codes and the joined (scale, zero) view. No linear keeps an fp8a8
 * GEMM, and the gated fold (an fp8a8 tile) is not declared over a 4-bit gate_up. */
TEST(qwen35_fp8_reads_an_int4_container_with_the_4bit_gemms) {
    MetaKV mk = q35fp8_meta();
    RadBuilder b;
    RadBuildCtx ctx = build_ctx();
    REQUIRE_EQ(qwen35_fp8_int4_declare(&b, mk.meta(), &ctx), RAD_OK);
    int f16 = 0, i8 = 0, other = 0;
    for (const auto& o : b.ops) {
        if (o.op != "gemm_nt_q") continue;
        const std::string dt = pstr(&o, "dtype");
        const RecParam* m = param(&o, "M");
        REQUIRE(m != nullptr);
        if (dt == "w4a16_asym") {
            ++f16;
            CHECK_EQ(m->ival, 1LL);
            CHECK_EQ(m->ihi, 64LL);
        } else if (dt == "w4a8i8_asym") {
            ++i8;
            CHECK_EQ(m->ival, 65LL);
            CHECK_EQ(m->ihi, 256LL);
        } else {
            ++other;
        }
        CHECK_EQ(pint(&o, "group"), 128);
    }
    /* q|gate, k, v, o for 2 attention layers; qkv|z and out for 6 delta-net layers; gate_up and
     * down for 8 feed-forwards: 36 linears, each with both GEMMs and a quantiser. The decode GEMM
     * consumes bf16 directly. */
    CHECK_EQ(f16, 36);
    CHECK_EQ(i8, 36);
    CHECK_EQ(other, 0);
    for (const auto& o : b.ops)
        CHECK(o.op != "cast" || pstr(&o, "to") != "f16");
    CHECK_EQ(count_op(b, "quant_act_i8g"), 36);
    CHECK_EQ(count_op(b, "gemm_nt_q_gated"), 0);
    int joined = 0;
    for (const RecWeight& w : b.weights)
        if (w.d.planes && std::string(w.d.planes) == "scale,zero") {
            ++joined;
            CHECK_EQ(w.d.dtype, (uint32_t)RAD_F16);
        }
    CHECK_EQ(joined, 36);
}

/* Every engine step an int4 container runs lints clean at one and two ranks, the MTP head's
 * history pass and rounds included: the 4-bit linears' row parts and shards are cut like the
 * block-fp8 ones. */
TEST(qwen35_fp8_int4_steps_lint_clean_with_its_mtp_head) {
    MetaKV mk = q35fp8_meta();
    lint_qwen35_fp8_family(qwen35_fp8_int4_declare, qwen35_fp8::step, mk.meta(), 3, false, 0);
}

/* The head is a serial drafter at the deployment's depth, declared after the trunk's lm_head:
 * the planner reads declaration order as liveness, and the head's passes run after the trunk. */
TEST(qwen35_fp8_declares_its_mtp_head_after_the_trunk) {
    MetaKV mk = q35fp8_meta();
    RadBuilder b;
    RadBuildCtx ctx = spec_ctx(0, 1, 3);
    REQUIRE_EQ(qwen35_fp8::declare(&b, mk.meta(), &ctx), RAD_OK);
    CHECK_EQ((int)b.drafter.kind, (int)RAD_DRAFT_SERIAL);
    CHECK_EQ(b.drafter.depth, 3);
    CHECK_EQ(b.drafter_name, std::string("mtp"));
    size_t logits = 0, first_head = 0;
    for (size_t i = 0; i < b.ops.size() && !logits; ++i)
        if (b.ops[i].op == "logits_gemm") logits = i + 1;
    const rad_buf hx = (rad_buf)buf_named(b, "mtp_x");
    for (size_t i = 0; i < b.ops.size() && !first_head; ++i)
        if (in(b.ops[i].reads, hx) || in(b.ops[i].writes, hx)) first_head = i + 1;
    REQUIRE(logits > 0 && first_head > 0);
    CHECK(first_head > logits);
    /* The head binds one more layer of the trunk's attention group, at index n_layers. */
    bool bound = false;
    for (const auto& [layer, g] : b.binds) bound |= layer == 8 && g == (rad_kvgroup)1;
    CHECK(bound);
    /* A draft round-1 pass is refused: the history pass carries it. */
    const auto one = round_pass(b, 4, 1);
    const auto v = run_passes(b, qwen35_fp8::step, { one.get() });
    CHECK(!v[0]->step_fail.empty());
}

/* DFlash2 replaces the MTP head when the container carries one: a block drafter whose block is
 * one longer than the depth, a power of two (its convolution masks positions with block - 1),
 * reading trunk taps copied out after layers 1, 3 and 5. */
TEST(qwen35_fp8_dflash2_drafter_takes_a_power_of_two_block) {
    MetaKV mk = with_dflash2(q35fp8_meta());
    {
        RadBuilder b;
        RadBuildCtx ctx = spec_ctx(0, 1, 7);
        REQUIRE_EQ(qwen35_fp8::declare(&b, mk.meta(), &ctx), RAD_OK);
        CHECK_EQ((int)b.drafter.kind, (int)RAD_DRAFT_BLOCK);
        CHECK_EQ(b.drafter_name, std::string("dflash2"));
        CHECK_EQ(b.drafter.depth, 7);
        CHECK_EQ(b.drafter.block, 8);
        CHECK_EQ(b.drafter.mask_token, 248070);
        CHECK(find_b(b, "mtp_x") == nullptr);           /* no MTP head beside it */
        CHECK(noted(b, "the DFlash2 drafter replaces the 1-layer MTP head"));
        const RecBuf* src = find_b(b, "dflash_src");
        REQUIRE(src != nullptr);
        CHECK_EQ(src->d.shape[1], 3 * 5120);
        /* The drafter's layers follow the trunk's in its own group. */
        std::set<int> drafted;
        for (const auto& [layer, g] : b.binds)
            if (g == (rad_kvgroup)b.kv_groups.size()) drafted.insert(layer);
        CHECK(drafted == (std::set<int>{ 8, 9 }));
    }
    {   /* Six drafts make a block of seven, which the convolution cannot mask. */
        RadBuilder b;
        RadBuildCtx ctx = spec_ctx(0, 1, 6);
        CHECK_EQ(stderr_of_rc([&] { return qwen35_fp8::declare(&b, mk.meta(), &ctx); }),
                 RAD_E_UNSUPPORTED);
    }
    {   /* Another power of two runs, with a note that it was trained at 8. */
        RadBuilder b;
        RadBuildCtx ctx = spec_ctx(0, 1, 15);
        REQUIRE_EQ(qwen35_fp8::declare(&b, mk.meta(), &ctx), RAD_OK);
        CHECK_EQ(b.drafter.block, 16);
        CHECK(noted(b, "DFlash2 was trained at block_size 8"));
    }
    {   /* The probe fixes the depth at the trained block, so the engine asks for 7. */
        RadArchProbe p{};
        CHECK_OK(qwen35_fp8::probe(mk.meta(), &p));
        CHECK_EQ(p.draft_depth, 7);
        CHECK_EQ(p.draft_depth_fixed, 1);
        CHECK_EQ(p.chain_pays, 0);   /* chained launches measured even here */
    }
}

/* The block drafter's engine step (verify, context pass, query pass) lints clean at one and two
 * ranks, and its bf16 GEMMs run once a pass. */
TEST(qwen35_fp8_steps_lint_clean_with_a_dflash2_drafter) {
    MetaKV mk = with_dflash2(q35fp8_meta());
    lint_qwen35_fp8_family(qwen35_fp8::declare, qwen35_fp8::step, mk.meta(), 7, true, 8);
}

/* Qwen3.8's DFlash2 drafter has head_dim 128, outside every qkv_norm_rope_kv_store a library serves
 * (libr4d's: 256 to 512), and an op declared for a shape that resolves to no device kernel refuses
 * startup whether or not it is issued. So the block declares no prologue fold for it, and each pass
 * keeps its norm, rope and kv_store chain; the residual adds, which add_rmsnorm serves at n_embd,
 * still fold, two a layer. */
TEST(qwen35_fp8_dflash2_head_128_drafter_declares_no_prologue_fold) {
    MetaKV mk = with_dflash2(q35fp8_meta());
    RadBuilder b;
    RadBuildCtx ctx = spec_ctx(0, 1, 7);
    REQUIRE_EQ(qwen35_fp8::declare(&b, mk.meta(), &ctx), RAD_OK);
    int folds_128 = 0;
    for (const auto& o : b.ops)
        if (o.op == "qkv_norm_rope_kv_store" && pint(&o, "head_dim") == 128) ++folds_128;
    CHECK_EQ(folds_128, 0);
    CHECK_EQ(count_op(b, "add_rmsnorm"), 2 * 2);
}

/* =============================== gemma3: TranslateGemma 27B's trunk =========================== */

namespace {

/* TranslateGemma 27B's text geometry cut to twelve layers, two global (5 and 11) over ten sliding
 * ones by the legacy (l + 1) % 6 rule. One head geometry for both classes (head_dim 128, 32 / 16),
 * scores scaled by query_pre_attn_scalar^-0.5, linear rotary scaling on the global class only. */
MetaKV gemma3_meta() {
    RadModelMeta m{};
    m.arch_id     = "gemma3";
    m.name        = "test-translategemma-27b";
    m.quant       = "";
    m.n_layers    = 12;
    m.n_embd      = 5376;
    m.n_head      = 32;
    m.n_head_kv   = 16;
    m.head_dim    = 128;
    m.n_ff        = 21504;
    m.n_vocab     = 262208;
    m.n_ctx_train = 131072;
    m.rms_eps     = 1e-6f;
    m.rope_theta  = 1e6f;
    m.rope_scale  = 1.0f;
    MetaKV k(m);
    k.set("sliding_window", "1024")
     .set("_sliding_window_pattern", "6")
     .set("rope_local_base_freq", "10000")
     .set("rope_theta", "1000000")
     .set("query_pre_attn_scalar", "168")
     .set("rope_scaling.rope_type", "linear")
     .set("rope_scaling.factor", "8");
    return k;
}

MetaKV gemma3_dflash2_meta() {
    MetaKV k = gemma3_meta();
    k.set("draft.architectures", "DFlash2DraftModel")
     .set("draft.num_hidden_layers", "2")
     .set("draft.head_dim", "128")
     .set("draft.num_attention_heads", "32")
     .set("draft.num_key_value_heads", "8")
     .set("draft.hidden_size", "5376")
     .set("draft.intermediate_size", "8192")
     .set("draft.rms_norm_eps", "1e-06")
     .set("draft.rope_theta", "1000000")
     .set("draft.vocab_size", "262208")
     .set("draft.use_sliding_window", "1")
     .set("draft.sliding_window", "2048")
     .set("draft.dflash_config.input_embedding_scale", "73.5")
     .set("draft.dflash_config.target_layer_ids", "1 5 10")
     .set("draft.dflash_config.block_size", "8")
     .set("draft.dflash_config.mask_token_id", "6")
     .set("draft.dflash_config.selector_rank", "64")
     .set("draft.dflash_config.selector_top_k", "8")
     .set("draft.dflash_config.conv_kernel_size", "2")
     .set("draft.dflash_config.conv_group_size", "16");
    return k;
}

}  /* namespace */

/* Sliding layers in a window group declared first, the global ones in a full group, both at the
 * one head geometry; layers bound by the (l + 1) % 6 rule. */
TEST(gemma3_declares_two_kv_groups_and_binds_the_schedule) {
    MetaKV mk = gemma3_meta();
    RadBuilder b;
    RadBuildCtx ctx = build_ctx();
    REQUIRE_EQ(gemma3::declare(&b, mk.meta(), &ctx), RAD_OK);
    REQUIRE_EQ((int)b.kv_groups.size(), 2);
    CHECK_EQ(b.kv_groups[0].name, std::string("kv_sliding"));
    CHECK_EQ((int)b.kv_groups[0].d.kind, RAD_KV_WINDOW);
    CHECK_EQ(b.kv_groups[0].d.window, 1024);
    CHECK_EQ(b.kv_groups[0].d.n_head_kv, 16);
    CHECK_EQ(b.kv_groups[0].d.head_dim, 128);
    CHECK_EQ(b.kv_groups[1].name, std::string("kv_global"));
    CHECK_EQ((int)b.kv_groups[1].d.kind, RAD_KV_FULL);
    CHECK_EQ(b.kv_groups[1].d.window, 0);
    CHECK_EQ(b.kv_groups[1].d.head_dim, 128);
    CHECK_EQ((int)b.binds.size(), 12);
    for (int l = 0; l < 12; ++l) {
        CHECK_EQ((int)b.binds[(size_t)l].first, l);
        CHECK_EQ((int)b.binds[(size_t)l].second, (l + 1) % 6 == 0 ? 2 : 1);
    }
}

/* layer_types, where the config has it, names the schedule instead of the legacy pattern, and a
 * count that is not the model's is refused. */
TEST(gemma3_layer_types_name_the_global_layers) {
    MetaKV mk = gemma3_meta();
    mk.set("layer_types", "[\"full_attention\", \"sliding_attention\", \"sliding_attention\", "
                          "\"sliding_attention\", \"sliding_attention\", \"sliding_attention\", "
                          "\"sliding_attention\", \"sliding_attention\", \"sliding_attention\", "
                          "\"sliding_attention\", \"sliding_attention\", \"full_attention\"]");
    RadBuilder b;
    RadBuildCtx ctx = build_ctx();
    REQUIRE_EQ(gemma3::declare(&b, mk.meta(), &ctx), RAD_OK);
    for (int l = 0; l < 12; ++l)
        CHECK_EQ((int)b.binds[(size_t)l].second, (l == 0 || l == 11) ? 2 : 1);

    mk.set("layer_types", "[\"full_attention\", \"sliding_attention\"]");
    RadBuilder c;
    CHECK(stderr_of_rc([&] { return gemma3::declare(&c, mk.meta(), &ctx); }) != RAD_OK);
}

/* Both classes attend at 1/sqrt(query_pre_attn_scalar), not 1/sqrt(head_dim); the sliding class
 * is windowed and rotates at rope_local_base_freq unscaled, the global class at rope_theta with
 * the linear factor; every norm is GemmaRMSNorm (wadd 1). */
TEST(gemma3_attention_scale_rope_and_norms_per_class) {
    MetaKV mk = gemma3_meta();
    RadBuilder b;
    RadBuildCtx ctx = build_ctx();
    REQUIRE_EQ(gemma3::declare(&b, mk.meta(), &ctx), RAD_OK);
    std::vector<const RecOp*> at;
    for (const auto& o : b.ops) if (o.op == "attn_paged") at.push_back(&o);
    REQUIRE(!at.empty());
    bool windowed = false, full = false;
    for (const RecOp* o : at) {
        CHECK_EQ(pint(o, "head_dim"), 128);
        CHECK_EQ(pint(o, "gqa"), 2);
        CHECK(std::fabs(pflt(o, "scale") - 1.0 / std::sqrt(168.0)) < 1e-9);
        if (pint(o, "window") == 1024) windowed = true;
        if (pint(o, "window") == 0) full = true;
    }
    CHECK(windowed && full);
    std::set<std::pair<double, double>> rot;   /* (theta, scale) of every rotary op */
    for (const auto& o : b.ops)
        if (param(&o, "theta")) rot.insert({ pflt(&o, "theta"), pflt(&o, "scale") });
    CHECK(rot.count({ 10000.0, 1.0 }) == 1);
    CHECK(rot.count({ 1000000.0, 0.125 }) == 1 || rot.count({ 1000000.0, 8.0 }) == 1);
    for (const auto& o : b.ops)
        if (param(&o, "wadd")) CHECK_EQ(pflt(&o, "wadd"), 1.0);
}

/* Gemma 2's soft-capping and a YaRN scaling are refused rather than served without them. */
TEST(gemma3_refuses_softcapping_and_yarn) {
    RadBuildCtx ctx = build_ctx();
    {
        MetaKV mk = gemma3_meta();
        mk.set("final_logit_softcapping", "30");
        RadBuilder b;
        CHECK_EQ(stderr_of_rc([&] { return gemma3::declare(&b, mk.meta(), &ctx); }), RAD_E_UNSUPPORTED);
    }
    {
        MetaKV mk = gemma3_meta();
        mk.set("rope_scaling.rope_type", "yarn").set("rope_scaling.original_max_position_embeddings", "8192");
        RadBuilder b;
        CHECK(stderr_of_rc([&] { return gemma3::declare(&b, mk.meta(), &ctx); }) != RAD_OK);
    }
}

TEST(gemma3_every_op_declares_its_buffers_and_every_weight_has_a_name_map) {
    MetaKV mk = gemma3_meta();
    RadBuilder b;
    RadBuildCtx ctx = build_ctx();
    REQUIRE_EQ(gemma3::declare(&b, mk.meta(), &ctx), RAD_OK);
    for (const auto& o : b.ops)
        if (o.resolved) CHECK(o.uses_declared);
    for (const auto& w : b.weights)
        if (!w.d.source) CHECK(find_map(b, w.name) != nullptr);
}

/* A decode step and a prefill step lint clean at one and two ranks. */
TEST(gemma3_steps_lint_clean_at_one_and_two_ranks) {
    MetaKV mk = gemma3_meta();
    for (int world : { 1, 2 })
        for (int rank = 0; rank < world; ++rank) {
            RadBuilder b;
            RadBuildCtx ctx = build_ctx(rank, world);
            REQUIRE_EQ(gemma3::declare(&b, mk.meta(), &ctx), RAD_OK);
            RadBatch batch = decode_batch();
            RadCtx c{ .b = &b, .batch = &batch };
            gemma3::step(&c, &batch);
            CHECK_LINT(b, &c);
            CHECK(c.step_fail.empty());
            CHECK_EQ(count_op(b, "all_reduce") + count_op(b, "ar_rmsnorm_quant_fp8") +
                     count_op(b, "ar_rmsnorm_post_quant_fp8") > 0, world == 2);
        }
}

/* The pipelined prefill on the MXFP4 trunk at two ranks: a 2048-row step of one sequence runs in two
 * pieces of 1024; every collective is on the second lane, the layers' all-reduces a piece at a time
 * at `overlap` 1 (two blocks a layer, two pieces a block) and the embedding's whole; the attention and
 * the DFlash2 taps run a piece at a time; q|k|v and gate|up read one shared input pair. A prompt's
 * first chunk and a later one alike. */
TEST(gemma3_a_wide_prefill_runs_in_two_pieces_with_its_boundaries_on_the_second_lane) {
    MetaKV mk = gemma3_dflash2_meta();
    const RadEncoding mx = rad_enc_affine(RAD_FP4E2M1, RAD_E8M0, 1, rad::arch::RAD_MX_GROUP);
    for (int rank = 0; rank < 2; ++rank)
        for (int32_t pctx : { 0, 4096 }) {
            RadBuilder b;
            b.encs = { { "blk.", mx } };
            RadBuildCtx ctx = spec_ctx(rank, 2, 7);
            ctx.max_tok = 2048;
            const int rc = stderr_of_rc([&] { return gemma3::declare(&b, mk.meta(), &ctx); });
            REQUIRE_EQ(rc, RAD_OK);
            const gemma3::Model& m = gemma3::g_model[rank];
            CHECK(m.fuse_mx);
            CHECK(m.pipe_on);
            CHECK(m.n_taps > 0);
            const auto pf = kit(b, {}, { 2048 }, pctx);
            const auto v = run_passes(b, gemma3::step, { pf.get() }, rank, 2);
            CHECK_PASSES(b, v);
            const RadCtx& c = *v[0];
            CHECK(c.step_fail.empty());
            const int64_t E = m.g.n_embd, L = (int64_t)m.layers.size();
            int ar = 0, ar_lane0 = 0, ar_piece = 0, ar_overlap = 0;
            int attn = 0, wide_attn = 0, taps = 0, wide_taps = 0;
            for (const RecIssue& i : c.issues) {
                const RecOp* o = b.op_of(i.op);
                if (!o) continue;
                if (o->op == "all_reduce") {
                    ++ar;
                    ar_lane0 += i.lane == 0;
                    ar_piece += i.n == 1024 * E;
                    ar_overlap += pint(o, "overlap") == 1;
                }
                if (o->op == "attn_paged") { ++attn; wide_attn += i.n > 1024; }
                if (o->op == "cast") { ++taps; wide_taps += i.n > 1024; }
            }
            CHECK_EQ(ar_lane0, 0);
            CHECK_EQ(ar, 4 * (int)L + 1);
            CHECK_EQ(ar_piece, 4 * (int)L);
            CHECK_EQ(ar_overlap, 4 * (int)L);
            CHECK_EQ(attn, 2 * (int)L);
            CHECK_EQ(wide_attn, 0);
            CHECK_EQ(taps, 2 * m.n_taps);
            CHECK_EQ(wide_taps, 0);
            CHECK(!c.joins.empty());
            for (const gemma3::Layer& l : m.layers) {
                CHECK(l.attn.ln_q.q8 == m.pipe_in.q8 && !l.attn.ln_q.shared_in && l.attn.ln_q.op_q);
                CHECK(l.mlp.ln_gu.q8 == m.pipe_in.q8 && !l.mlp.ln_gu.shared_in && l.mlp.ln_gu.op_q);
            }
        }
}

/* Where the fused fp8 junctions do not resolve, a pipelined deployment falls back to the unfused
 * step with every linear quantising its own input -- into the shared pair, which it therefore still
 * fills: each q|k|v and gate|up GEMM is issued behind a quantiser writing its pair. */
TEST(gemma3_without_fused_junctions_every_linear_quantises_into_what_it_reads) {
    MetaKV mk = gemma3_meta();
    const RadEncoding mx = rad_enc_affine(RAD_FP4E2M1, RAD_E8M0, 1, rad::arch::RAD_MX_GROUP);
    RadBuilder b;
    b.encs = { { "blk.", mx } };
    b.refuse = { "rmsnorm_quant_fp8" };
    RadBuildCtx ctx = build_ctx(0, 2);
    ctx.max_tok = 2048;
    REQUIRE_EQ(stderr_of_rc([&] { return gemma3::declare(&b, mk.meta(), &ctx); }), RAD_OK);
    const gemma3::Model& m = gemma3::g_model[0];
    CHECK(!m.fuse_mx);
    CHECK(!m.pipe_on);
    const auto pf = kit(b, {}, { 64 });
    const auto v = run_passes(b, gemma3::step, { pf.get() }, 0, 2);
    CHECK_PASSES(b, v);
    for (const gemma3::Layer& l : m.layers) {
        CHECK(l.attn.ln_q.q8 == m.pipe_in.q8 && l.attn.ln_q.op_q && !l.attn.ln_q.shared_in);
        CHECK(l.mlp.ln_gu.q8 == m.pipe_in.q8 && l.mlp.ln_gu.op_q && !l.mlp.ln_gu.shared_in);
    }
    int quant = 0;
    for (const RecIssue& i : v[0]->issues)
        if (const RecOp* o = b.op_of(i.op); o && o->op == "quant_act_fp8") ++quant;
    CHECK(quant >= 2 * (int)m.layers.size());
}

/* Under a lossy --tp-wire a decode step's few rows, whose message goes out exact, fold every
 * junction's all-reduce in. On the MXFP4 trunk a lossy step up to kAr6MaxRows (24) does too,
 * through the fp8 junction's lossy twin (ar_rmsnorm_post_quant_fp8 at wire 6; TranslateGemma's
 * 5376-wide row is whole 64-element groups, its last 512-element chunk padded); a taller one, like a
 * prefill chunk, keeps the lossy all-reduce, unfused. A w4a8 trunk's int8 junction sends the exact
 * wire only. Both families: the MXFP4 trunk's fp8 junction and a w4a8 trunk's int8 one. */
TEST(gemma3_under_a_lossy_wire_small_steps_keep_the_fused_junction) {
    MetaKV mk = gemma3_meta();
    const RadEncoding mx = rad_enc_affine(RAD_FP4E2M1, RAD_E8M0, 1, rad::arch::RAD_MX_GROUP);
    const RadEncoding w4 = rad_enc_affine(RAD_I4, RAD_F16, 1, 128);
    for (bool is_mx : { true, false })
        for (int rank = 0; rank < 2; ++rank) {
            RadBuilder b;
            const RadEncoding& e = is_mx ? mx : w4;
            b.encs = { { "attn_", e }, { "ffn_", e } };
            RadBuildCtx ctx = build_ctx(rank, 2);
            ctx.tp_wire_lossy = 1;
            ctx.tp_wire_min_bytes = 128 * 1024;
            REQUIRE_EQ(gemma3::declare(&b, mk.meta(), &ctx), RAD_OK);
            const gemma3::Model& m = gemma3::g_model[rank];
            if (is_mx) CHECK(m.fuse_mx && m.fuse_mx_ar && m.fuse_mx_ar6);
            else       CHECK(!m.fuse_mx && m.fuse && m.fuse_ar);
            auto issued = [&](const RadCtx& c, std::initializer_list<const char*> names) {
                int n = 0;
                for (const RecIssue& i : c.issues)
                    if (const RecOp* o = b.op_of(i.op))
                        for (const char* nm : names) n += o->op == nm;
                return n;
            };
            const auto dec = kit(b, { 1 }, {});
            const auto pre = kit(b, {}, { 64 });           /* 64 x 5376 x 2 bytes, above the floor */
            const auto v = run_passes(b, gemma3::step, { dec.get(), pre.get() }, rank, 2);
            CHECK_PASSES(b, v);
            const int fused_dec = issued(*v[0], { "ar_rmsnorm_quant_i8", "ar_rmsnorm_post_quant_fp8" });
            const int fused_pre = issued(*v[1], { "ar_rmsnorm_quant_i8", "ar_rmsnorm_post_quant_fp8" });
            CHECK(fused_dec > 0);
            CHECK_EQ(fused_pre, 0);
            /* Every junction the decode step fused is an all-reduce the prefill step issues alone. */
            CHECK_EQ(issued(*v[1], { "all_reduce" }), issued(*v[0], { "all_reduce" }) + fused_dec);
            /* 24 rows (24 x 5376 x 2 bytes, above the floor): the MXFP4 trunk fuses the same junctions
             * through the lossy twin, other op instances than the decode step's; the int8 one cannot. */
            const auto mid = kit(b, {}, { 24 });
            const auto vm = run_passes(b, gemma3::step, { mid.get() }, rank, 2);
            CHECK_PASSES(b, vm);
            const int fused_mid = issued(*vm[0], { "ar_rmsnorm_quant_i8", "ar_rmsnorm_post_quant_fp8" });
            if (is_mx) {
                CHECK_EQ(fused_mid, fused_dec);
                CHECK_EQ(issued(*vm[0], { "all_reduce" }), issued(*v[0], { "all_reduce" }));
                std::vector<int> dec_ids;
                for (const RecIssue& i : v[0]->issues)
                    if (const RecOp* o = b.op_of(i.op); o && o->op == "ar_rmsnorm_post_quant_fp8")
                        dec_ids.push_back((int)i.op);
                int shared = 0;
                for (const RecIssue& i : vm[0]->issues)
                    if (const RecOp* o = b.op_of(i.op); o && o->op == "ar_rmsnorm_post_quant_fp8")
                        shared += std::find(dec_ids.begin(), dec_ids.end(), (int)i.op) != dec_ids.end();
                CHECK_EQ(shared, 0);
            } else {
                CHECK_EQ(fused_mid, 0);
            }
        }
}

/* The DFlash2 drafter: a block of 8 (depth 7, fixed), taps copied out after the named layers into
 * one column-sliced buffer, the mask token from the config, and the drafter's own KV group after
 * the trunk's two. Its input_embedding_scale must be the trunk's sqrt(hidden) held in bf16
 * (73.5 on the 27B), which the embedding lookup applies. */
TEST(gemma3_dflash2_drafter_taps_and_block) {
    MetaKV mk = gemma3_dflash2_meta();
    RadBuilder b;
    RadBuildCtx ctx = spec_ctx(0, 1, 7);
    REQUIRE_EQ(gemma3::declare(&b, mk.meta(), &ctx), RAD_OK);
    CHECK_EQ((int)b.drafter.kind, (int)RAD_DRAFT_BLOCK);
    CHECK_EQ(b.drafter.depth, 7);
    CHECK_EQ(b.drafter.block, 8);
    CHECK_EQ(b.drafter.mask_token, 6);
    const RecBuf* src = find_b(b, "dflash_src");
    REQUIRE(src != nullptr);
    CHECK_EQ(src->d.shape[1], 3 * 5376);
    CHECK_EQ((int)b.kv_groups.size(), 3);
    CHECK(!noted(b, "input_embedding_scale"));
    {   /* A drafter trained at another embedding scale still serves, with a note. */
        MetaKV other = gemma3_dflash2_meta();
        other.set("draft.dflash_config.input_embedding_scale", "64");
        RadBuilder o;
        REQUIRE_EQ(gemma3::declare(&o, other.meta(), &ctx), RAD_OK);
        CHECK(noted(o, "input_embedding_scale"));
    }

    RadArchProbe p{};
    CHECK_OK(gemma3::probe(mk.meta(), &p));
    CHECK_EQ(p.draft_depth, 7);
    CHECK_EQ(p.draft_depth_fixed, 1);
    CHECK_EQ(p.chain_pays, 0);   /* a block drafter, but chained launches never measured */
    MetaKV plain = gemma3_meta();
    RadArchProbe q{};
    CHECK_OK(gemma3::probe(plain.meta(), &q));
    CHECK_EQ(q.draft_depth, 0);
}

/* ---- TranslateGemma as served: the MXFP4 trunk with DFlash2 at speculation 7 over two ranks, a lossy
 * wire whose fused junction takes the steps of up to 12 rows, eight sequences (verify steps of 8..64
 * rows). */
namespace {

struct G3Served {
    MetaKV     mk = gemma3_dflash2_meta();
    RadBuilder b;
    int        rank = 0;
    int        rc = RAD_E_INVAL;
    explicit G3Served(int rk) : rank(rk) {
        const RadEncoding mx = rad_enc_affine(RAD_FP4E2M1, RAD_E8M0, 1, rad::arch::RAD_MX_GROUP);
        b.encs = { { "blk.", mx } };
        RadBuildCtx ctx = spec_ctx(rank, 2, 7);
        ctx.max_tok = 2048;
        ctx.tp_wire_lossy = 1;
        ctx.tp_wire_min_bytes = 128 * 1024;
        rc = stderr_of_rc([&] { return gemma3::declare(&b, mk.meta(), &ctx); });
    }
    std::vector<std::unique_ptr<Kit>> kits;   /* a step's context points into its kit */
    /* A verify step of `n_seq` sequences, 8 rows each. */
    std::vector<std::unique_ptr<RadCtx>> verify(int n_seq) {
        kits.push_back(kit(b, std::vector<int>((size_t)n_seq, 8), {}));
        return run_passes(b, gemma3::step, { kits.back().get() }, rank, 2);
    }
};

}  /* namespace */

/* The gated fold (gate_up, the GeGLU and down's quantiser in one launch) is declared up to 64 rows at
 * TranslateGemma's K (5376, past the wide fold's 2688): every verify height of eight sequences issues
 * the fold once a layer and neither gelu_mul nor down's own quantiser; only o's quantiser is left. */
TEST(gemma3_folds_the_gated_gemm_up_to_64_rows) {
    const int L = 12;
    G3Served s(0);
    REQUIRE_EQ(s.rc, RAD_OK);
    int folds = 0;
    for (const auto& o : s.b.ops)
        if (o.op == "gemm_nt_q_gated_mx" && !o.w.empty() &&
            s.b.weights[o.w[0] - 1].name.rfind("blk.", 0) == 0) {
            ++folds;
            CHECK_EQ(pstr(&o, "act"), std::string("gelu_tanh"));
            CHECK_EQ(param(&o, "M")->ihi, (int64_t)64);
            CHECK_EQ(pint(&o, "N"), 21504);   /* gate|up, this rank's half of 2 x 21504 */
        }
    CHECK_EQ(folds, L);
    for (int n = 1; n <= 8; ++n) {
        const auto v = s.verify(n);
        CHECK_PASSES(s.b, v);
        const std::vector<std::string> ops = issued_ops(s.b, *v[0]);
        int gated = 0;
        for (size_t i = 0; i < ops.size(); ++i)
            if (ops[i] == "gemm_nt_q_gated_mx") {
                ++gated;
                CHECK_EQ(v[0]->issues[i].n, 8 * n);
            }
        CHECK_EQ(gated, L);
        CHECK_EQ(count_issued(ops, "gelu_mul"), 0);
        CHECK_EQ(count_issued(ops, "quant_act_fp8"), L);
    }
}

/* --kv-cache-dtype fp8_v4: the trunk's attention cache is E4M3 K (256 bytes), int4 V (128) and
 * eight f16 scales, 400 bytes a token and head, declared as 25 * 256 / 32 = 200 E4M3 columns so the
 * core sizes its pages; every trunk op on it bands on kv_dtype fp8_v4. The DFlash2 drafter's own
 * group stays E4M3 at its head_dim. Without kv_quant the same build is plain fp8. */
TEST(qwen35_fp8_fp8_v4_cache_is_400_bytes_a_token_and_head) {
    MetaKV mk = with_dflash2(q35fp8_meta());
    auto count = [](const RadBuilder& b, const char* kd) {
        int n = 0;
        for (const auto& o : b.ops) if (pstr(&o, "kv_dtype") == kd) ++n;
        return n;
    };
    RadBuilder f8;
    RadBuildCtx c8 = spec_ctx(0, 1, 7);
    c8.kv_dtype = RAD_F8E4M3;
    REQUIRE_EQ(qwen35_fp8::declare(&f8, mk.meta(), &c8), RAD_OK);
    CHECK_EQ(f8.kv_groups[0].d.head_dim, 256);
    CHECK_EQ(count(f8, "fp8_v4"), 0);
    const int n8 = count(f8, "fp8_e4m3");

    RadBuilder b;
    RadBuildCtx ctx = c8;
    ctx.kv_quant = RAD_KVQ_V4;
    REQUIRE_EQ(qwen35_fp8::declare(&b, mk.meta(), &ctx), RAD_OK);
    CHECK_EQ(b.kv_groups[0].name, std::string("kv_attn"));
    const RadKVGroupDecl& f = b.kv_groups[0].d;
    CHECK_EQ(f.kind, RAD_KV_FULL);
    CHECK_EQ(f.dtype, (uint32_t)RAD_F8E4M3);
    CHECK_EQ(f.n_head_kv, 4);
    CHECK_EQ(f.head_dim, 200);
    const RadKVGroupDecl& d = b.kv_groups.back().d;
    CHECK_EQ(d.dtype, (uint32_t)RAD_F8E4M3);
    CHECK_EQ(d.head_dim, 128);
    const int v4 = count(b, "fp8_v4"), e4 = count(b, "fp8_e4m3");
    CHECK(v4 > 0);
    CHECK(e4 > 0);                       /* the drafter's attention */
    /* The packed build declares no streamed store or fold (libr4d has no row for the layout), so it
     * has exactly those two ops fewer than the plain build. */
    const int streamed = count_op(f8, "kv_store_streamed") +
                         count_op(f8, "qk_norm_rope_gate_kv_store_streamed");
    CHECK(streamed > 0);
    CHECK_EQ(v4 + e4, n8 - streamed);
    CHECK(noted(b, "kv cache fp8_v4"));

    RadArchProbe p{};
    CHECK_OK(qwen35_fp8::probe(mk.meta(), &p));
    CHECK_EQ(p.control_vector_ok, 0);
    CHECK_EQ(p.kv_quant_ok, (1 << RAD_KVQ_V4) | (1 << RAD_KVQ_K6V4));
}

/* --kv-cache-dtype k6_v4: int6 K and int4 V, each in groups of 32 with an f16 scale, 352 bytes a
 * token and head, declared as 176 E4M3 columns; the trunk's ops band on kv_dtype k6_v4 and the
 * drafter's group stays E4M3. */
TEST(qwen35_fp8_k6_v4_cache_is_352_bytes_a_token_and_head) {
    MetaKV mk = with_dflash2(q35fp8_meta());
    RadBuilder b;
    RadBuildCtx ctx = spec_ctx(0, 1, 7);
    ctx.kv_dtype = RAD_F8E4M3;
    ctx.kv_quant = RAD_KVQ_K6V4;
    REQUIRE_EQ(qwen35_fp8::declare(&b, mk.meta(), &ctx), RAD_OK);
    const RadKVGroupDecl& f = b.kv_groups[0].d;
    CHECK_EQ(f.dtype, (uint32_t)RAD_F8E4M3);
    CHECK_EQ(f.head_dim, 176);
    CHECK_EQ(b.kv_groups.back().d.head_dim, 128);
    int k6 = 0, v4 = 0, e4 = 0;
    for (const auto& o : b.ops) {
        const std::string kd = pstr(&o, "kv_dtype");
        k6 += kd == "k6_v4"; v4 += kd == "fp8_v4"; e4 += kd == "fp8_e4m3";
    }
    CHECK(k6 > 0);
    CHECK(e4 > 0);
    CHECK_EQ(v4, 0);
    CHECK(noted(b, "kv cache k6_v4"));
}

/* A packed KV cache declares no streamed store and no fold. libr4d's streamed rows are the E4M3 and
 * bf16 ones only (libr4d/r4d_rows.cpp), and both streamed ops are weightless, so a declaration with
 * no row for the layout is a device band that resolved to nothing -- a hole, which refuses startup
 * with or without --kv-resident and never names the flag. The group's core dtype is plain E4M3 at
 * head_dim 25/32 or 22/32 of the model's, so nothing downstream of declare can tell a packed cache
 * from fp8: the gate has to be here. Everything else the build declares is unchanged -- the
 * layout-blind resolve included, where the model has an indexer -- because a packed group is
 * unstreamable for want of a writer, not because its attention cannot address a ring. */
TEST(a_packed_kv_cache_declares_no_streamed_store_and_no_fold) {
    using DeclareFn = int (*)(RadBuilder*, const RadModelMeta*, const RadBuildCtx*);
    RadModelMeta m4 = qwen4exp_meta();
    MetaKV m35 = q35fp8_meta();
    struct Plugin { const char* name; DeclareFn declare; const RadModelMeta* meta; };
    const Plugin plugins[] = { { "qwen4exp", qwen4exp_fp8::declare, &m4 },
                               { "qwen35", qwen35_fp8::declare, m35.meta() } };
    for (const Plugin& pl : plugins) {
        /* The same build at plain fp8: the two streamed ops are declared, so the zeros below are
         * the layout gate and not an architecture that never streams. */
        RadBuildCtx plain = build_ctx();
        plain.kv_dtype = RAD_F8E4M3;
        plain.max_ctx = 200000;
        RadBuilder p;
        REQUIRE_EQ(pl.declare(&p, pl.meta, &plain), RAD_OK);
        CHECK(count_op(p, "kv_store_streamed") > 0);
        REQUIRE(count_op(p, "qk_norm_rope_gate_kv_store_streamed") > 0);

        for (int q : { (int)RAD_KVQ_V4, (int)RAD_KVQ_K6V4 }) {
            RadBuildCtx ctx = plain;
            ctx.kv_quant = q;
            RadBuilder b;
            REQUIRE_EQ(pl.declare(&b, pl.meta, &ctx), RAD_OK);
            const RadKVGroupDecl& f = b.kv_groups[0].d;
            CHECK_EQ(f.kind, RAD_KV_FULL);
            CHECK_EQ(f.dtype, (uint32_t)RAD_F8E4M3);   /* the core sees E4M3, not the layout */
            CHECK_EQ(f.head_dim, q == RAD_KVQ_V4 ? (int64_t)200 : (int64_t)176);
            CHECK(count_op(b, "kv_store") > 0);        /* the base store still serves the group */
            CHECK_EQ(count_op(b, "kv_resolve"), count_op(p, "kv_resolve"));
            CHECK_EQ(count_op(b, "kv_store_streamed"), 0);
            CHECK_EQ(count_op(b, "qk_norm_rope_gate_kv_store_streamed"), 0);
        }
    }
}

/* --attn-prefill-fp8: the trunk's attn_paged ops state `prefill_fp8` with the context's bits and
 * the DFlash2 drafter's do not. At 0 no op names the parameter, so the exact declare is the one
 * without the field: the same ops with the same parameters. */
TEST(the_trunk_attention_states_prefill_fp8_only_when_the_context_asks) {
    MetaKV mk = with_dflash2(q35fp8_meta());
    RadBuildCtx ctx = spec_ctx(0, 1, 7);
    ctx.kv_dtype = RAD_F8E4M3;
    RadBuilder exact, lossy;
    REQUIRE_EQ(qwen35_fp8::declare(&exact, mk.meta(), &ctx), RAD_OK);
    ctx.attn_prefill_fp8 = RAD_ATTN_FP8_QK | RAD_ATTN_FP8_PV;
    REQUIRE_EQ(qwen35_fp8::declare(&lossy, mk.meta(), &ctx), RAD_OK);

    for (const auto& o : exact.ops) CHECK(param(&o, "prefill_fp8") == nullptr);
    REQUIRE_EQ(exact.ops.size(), lossy.ops.size());
    int stated = 0, drafter = 0;
    for (size_t i = 0; i < lossy.ops.size(); ++i) {
        const RecOp& a = exact.ops[i];
        const RecOp& o = lossy.ops[i];
        CHECK_EQ(a.op, o.op);
        const RecParam* p = param(&o, "prefill_fp8");
        if (!p) {
            CHECK_EQ(a.p.size(), o.p.size());
            if (o.op == "attn_paged") ++drafter;
            continue;
        }
        CHECK_EQ(o.op, std::string("attn_paged"));
        CHECK_EQ(p->ival, (long long)(RAD_ATTN_FP8_QK | RAD_ATTN_FP8_PV));
        CHECK_EQ(a.p.size() + 1, o.p.size());
        ++stated;
    }
    CHECK(stated > 0);
    CHECK(drafter > 0);

    /* The bf16 family's block passes it on the same way. */
    RadBuilder bf;
    RadModelMeta meta = qwen35_meta();
    RadBuildCtx c1 = build_ctx(0, 1);
    c1.attn_prefill_fp8 = RAD_ATTN_FP8_QK;
    CHECK_OK(qwen35_bf16::declare(&bf, &meta, &c1));
    CHECK_EQ(pint(find_op(bf, "attn_paged"), "prefill_fp8"), (long long)RAD_ATTN_FP8_QK);

    /* Over the fp8_v4 and k6_v4 layouts the trunk's attention states it beside the layout's
     * kv_dtype, which is what libr4d's legs for those caches match. */
    for (int kvq : { (int)RAD_KVQ_V4, (int)RAD_KVQ_K6V4 }) {
        RadBuilder q;
        RadBuildCtx cq = spec_ctx(0, 1, 7);
        cq.kv_dtype = RAD_F8E4M3;
        cq.kv_quant = kvq;
        cq.attn_prefill_fp8 = RAD_ATTN_FP8_PV;
        REQUIRE_EQ(qwen35_fp8::declare(&q, mk.meta(), &cq), RAD_OK);
        const std::string want = kvq == RAD_KVQ_V4 ? "fp8_v4" : "k6_v4";
        int legs = 0;
        for (const auto& o : q.ops) {
            const RecParam* p = param(&o, "prefill_fp8");
            if (!p) continue;
            CHECK_EQ(pstr(&o, "kv_dtype"), want);
            CHECK_EQ(p->ival, (long long)RAD_ATTN_FP8_PV);
            ++legs;
        }
        CHECK(legs > 0);
    }
}

/* libr4d's fp8_v4 and k6_v4 rows are h256/gqa6 only: the probe answers no for another geometry, so the
 * engine refuses the flag at startup, and declare refuses it too if asked anyway. */
TEST(qwen35_fp8_quantised_kv_is_refused_outside_h256_gqa6) {
    MetaKV mk = q35fp8_meta();
    mk.m.n_head_kv = 2;                  /* gqa 12 */
    RadArchProbe p{};
    CHECK_OK(qwen35_fp8::probe(mk.meta(), &p));
    CHECK_EQ(p.kv_quant_ok, 0);
    for (int q : { (int)RAD_KVQ_V4, (int)RAD_KVQ_K6V4 }) {
        RadBuilder b;
        RadBuildCtx ctx = build_ctx();
        ctx.kv_dtype = RAD_F8E4M3;
        ctx.kv_quant = q;
        CHECK_EQ(stderr_of_rc([&] { return qwen35_fp8::declare(&b, mk.meta(), &ctx); }),
                 RAD_E_UNSUPPORTED);
    }
}

/* The 35B-A3B: a replicated router over every expert, a normalised top-k (norm_topk_prob
 * defaults on in this family; without it the weights sum to about 0.4), fp8a8 grouped GEMMs over
 * the expert planes, and the shared expert folded into the gather behind a sigmoid gate. */
TEST(qwen35moe_fp8_routes_every_expert_and_folds_the_shared_arm) {
    MetaKV mk = q35moe_meta();
    for (int world : { 1, 2 }) {
        RadBuilder b;
        RadBuildCtx ctx = build_ctx(0, world);
        REQUIRE_EQ(qwen35moe_fp8::declare(&b, mk.meta(), &ctx), RAD_OK);
        CHECK_EQ(count_op(b, "router_topk"), 8);
        for (const auto& o : b.ops) {
            if (o.op == "router_topk") {
                CHECK_EQ(pint(&o, "n_expert"), 16);
                CHECK_EQ(pint(&o, "top_k"), 4);
                CHECK_EQ(pint(&o, "norm"), 1);
            }
            if (o.op == "moe_gemm_q") {
                CHECK_EQ(pstr(&o, "dtype"), std::string("fp8a8"));
                CHECK_EQ(pint(&o, "n_expert"), 16);
                const long long N = pint(&o, "N"), K = pint(&o, "K");
                CHECK((N == 2 * 512 / world && K == 5120) || (N == 5120 && K == 512 / world));
            }
            if (o.op == "moe_gather") CHECK_EQ(pstr(&o, "act"), std::string("sigmoid"));
        }
        CHECK_EQ(count_op(b, "moe_gather"), 8);
        CHECK(count_op(b, "moe_gemm_q") >= 16);
        /* The shared arm's buffers sit on the concurrent list, out of the linear packing. */
        CHECK(std::count(b.concurrent.begin(), b.concurrent.end(),
                         (rad_buf)buf_named(b, "shexp_gate_up")) > 0);
    }
    /* Without experts this is the dense plugin's checkpoint, and the reverse. */
    {
        MetaKV dense = q35fp8_meta();
        RadBuilder b;
        RadBuildCtx ctx = build_ctx();
        CHECK_EQ(qwen35moe_fp8::declare(&b, dense.meta(), &ctx), RAD_E_UNSUPPORTED);
        RadBuilder b2;
        CHECK_EQ(qwen35_fp8::declare(&b2, mk.meta(), &ctx), RAD_E_UNSUPPORTED);
    }
}

/* The experts are served in the format the container stores, read from layer 0's first expert:
 * rotated four-bit experts take the w4a8h grouped GEMM, whose gate_up reads a rotated copy of the
 * block input (`moe_hr`), at one rank and two. Plain bf16 experts are refused, since this plugin
 * has no bf16 expert path. */
TEST(qwen35moe_fp8_serves_the_experts_in_their_stored_format) {
    MetaKV mk = q35moe_meta();
    RadEncoding w4 = rad_enc_affine(RAD_I4, RAD_BF16, 1, 128);
    rad_enc_copy_str(w4.transform, "fwht128");
    REQUIRE(rad_enc_valid(&w4));
    for (int world : { 1, 2 }) {
        RadBuilder b;
        b.encs = { { "ffn_gate_up_exps", w4 }, { "ffn_down_exps", w4 } };
        RadBuildCtx ctx = build_ctx(0, world);
        REQUIRE_EQ(qwen35moe_fp8::declare(&b, mk.meta(), &ctx), RAD_OK);
        const rad_buf hrq = (rad_buf)buf_named(b, "moe_hr.q");
        REQUIRE(hrq != 0);
        int rotated = 0, fp8 = 0, reads_hr = 0;
        for (const auto& o : b.ops) {
            if (o.op.rfind("moe_gemm", 0) != 0) continue;
            rotated += pstr(&o, "dtype") == "w4a8h";
            fp8 += pstr(&o, "dtype") == "fp8a8";
            reads_hr += in(o.reads, hrq);
        }
        CHECK_EQ(rotated, 2 * 8);
        CHECK_EQ(fp8, 0);
        CHECK_EQ(reads_hr, 8);
    }
    {
        const RadEncoding plain = rad_enc_plain(RAD_BF16);
        RadBuilder b;
        b.encs = { { "ffn_gate_up_exps", plain }, { "ffn_down_exps", plain } };
        RadBuildCtx ctx = build_ctx();
        CHECK_EQ(stderr_of_rc([&] { return qwen35moe_fp8::declare(&b, mk.meta(), &ctx); }),
                 RAD_E_UNSUPPORTED);
    }
}

/* ---- IQR experts (format 11; r4d_iqr.h) and the fused gate_up + gated quantiser (digest 17.12.
 * items 5 + 7). The container's plain forms -- affine codes with a scalar table, a 4-vector grid
 * or a zero plane, a bf16 scale a (row, 128), /fwht128 -- and the stored lane form are declared
 * as format 11 with the pair `moe_gemm_iqr`; the fused `moe_gemm_iqr_gq` is declared beside them
 * for the plain forms only, with N the weight table's rows (2 x the gated width), the same N as
 * the pair's gate_up op, so the layout hook reads the one stored weight from either op. */
static RadEncoding iqr_plain_enc(int kind, int B, int V = 0) {
    static const uint32_t kU[] = { 0, RAD_U1, RAD_U2, RAD_U3, RAD_U4, RAD_U5, RAD_U6, RAD_U7, RAD_U8,
                                   RAD_U9, RAD_U10, RAD_U11, RAD_U12 };
    RadEncoding e = rad_enc_affine(kU[B], RAD_BF16, 1, 128);
    if (kind == 4) {                       /* vector grid: V values a code */
        e.plane[0].block[1] = V;
        rad_enc_add_table(&e, "grid", RAD_I8, (int64_t)1 << B, V);
    } else if (kind == 3) {                /* scalar table */
        rad_enc_add_table(&e, "table", RAD_I8, 1, (int64_t)1 << B);
    } else {                               /* zero */
        rad_enc_add_plane(&e, "zero", kU[B], 1, 128);
    }
    rad_enc_copy_str(e.transform, "fwht128");
    return e;
}

/* A computed trellis as a container holds it (kTrellisMad, u4, L 16 on the tcq_rb=32 grid). */
static RadEncoding iqr_trellis_enc() {
    RadEncoding e{};
    rad_enc_clear(&e);
    rad_enc_copy_str(e.scheme, "trellis");
    rad_enc_add_plane(&e, "codes", RAD_U4, 1, 1);
    rad_enc_add_plane(&e, "scale", RAD_F32, 1, 0);
    const int ti = rad_enc_add_table(&e, "trellis", RAD_I8, (int64_t)1 << 16, 1);
    e.plane[ti].block[0] = 256;
    e.plane[ti].block[1] = 1;
    rad_enc_add_table(&e, "trellis.mad", RAD_U32, 2, 1);
    rad_enc_add_plane(&e, "scale.col", RAD_F32, 0, 128);
    rad_enc_copy_str(e.transform, "fwht128");
    return e;
}

/* The stored lane form (iqr-permute): the lane-ordered weight and scale tables and the form word. */
static RadEncoding iqr_stored_enc(uint32_t word, int64_t K) {
    RadEncoding e{};
    rad_enc_clear(&e);
    rad_enc_copy_str(e.scheme, "stored");
    rad_enc_copy_str(e.transform, "fwht128");
    rad_enc_add_plane(&e, "codes", RAD_U8, 1, K);
    rad_enc_add_table(&e, "lane", RAD_U8, 1, 1024);
    rad_enc_add_table(&e, "scale", RAD_U8, 1, 256);
    const int fi = rad_enc_add_table(&e, "form", RAD_U32, 1, 1);
    e.plane[fi].block[0] = word;
    return e;
}

TEST(qwen35moe_fp8_declares_the_fused_gate_up_for_plain_iqr_experts) {
    MetaKV mk = q35moe_meta();
    const long long ne = 16, n2 = 2 * 512, K = 5120, nkb = K / 128;
    for (int kind : { 3, 4, 2 }) {                 /* table u4, grid u8 V=4, zero u6 */
        const int B = kind == 3 ? 4 : kind == 4 ? 8 : 6, V = kind == 4 ? 4 : 0;
        const RadEncoding enc = iqr_plain_enc(kind, B, V);
        REQUIRE(rad_enc_valid(&enc));
        RadBuilder b;
        b.encs = { { "ffn_gate_up_exps", enc }, { "ffn_down_exps", enc } };
        RadBuildCtx ctx = build_ctx();
        REQUIRE_EQ(qwen35moe_fp8::declare(&b, mk.meta(), &ctx), RAD_OK);
        CHECK_EQ(count_op(b, "moe_gemm_iqr"), 2 * 8);
        CHECK_EQ(count_op(b, "moe_gemm_iqr_gq"), 8);
        CHECK_EQ(count_op(b, "gated_had_quant_i8g"), 8);
        /* One fused op a layer; N is the weight table's rows, as on the pair's gate_up op. */
        for (const auto& o : b.ops) {
            if (o.op != "moe_gemm_iqr_gq") continue;
            CHECK_EQ(pint(&o, "N"), n2);
            CHECK_EQ(pint(&o, "K"), K);
            CHECK_EQ(pint(&o, "n_expert"), ne);
            CHECK_EQ(pstr(&o, "a_order"), std::string("token"));
            CHECK_EQ(pstr(&o, "dtype"), std::string("i8a8h"));
        }
        int gu_token = 0;
        for (const auto& o : b.ops)
            if (o.op == "moe_gemm_iqr" && pstr(&o, "a_order") == "token") {
                CHECK_EQ(pint(&o, "N"), n2);
                CHECK_EQ(pint(&o, "K"), K);
                ++gu_token;
            }
        CHECK_EQ(gu_token, 8);
        /* The codes view selects the codes with the form's aux plane; the scale view is the one
         * bf16 plane at its own extents [rows, K/128]. */
        const RecWeight* w = find_w(b, "blk.0.ffn_gate_up_exps.0.weight");
        const RecWeight* s = find_w(b, "blk.0.ffn_gate_up_exps.0.scale");
        const RecWeight* wd = find_w(b, "blk.0.ffn_down_exps.0.weight");
        const RecWeight* sd = find_w(b, "blk.0.ffn_down_exps.0.scale");
        REQUIRE(w != nullptr); REQUIRE(s != nullptr); REQUIRE(wd != nullptr); REQUIRE(sd != nullptr);
        const char* want_planes = kind == 3 ? "codes,table" : kind == 4 ? "codes,grid" : "codes,zero";
        CHECK_EQ(w->d.dtype, (uint32_t)enc.plane[0].dtype);
        CHECK_EQ(std::string(w->d.planes), std::string(want_planes));
        CHECK_EQ(w->d.rank, 2u);
        CHECK_EQ(w->d.shape[0], n2);
        CHECK_EQ(w->d.shape[1], K);
        CHECK_EQ(s->d.dtype, (uint32_t)RAD_BF16);
        CHECK_EQ(std::string(s->d.planes), std::string("scale"));
        CHECK_EQ(s->d.rank, 2u);
        CHECK_EQ(s->d.shape[0], n2);
        CHECK_EQ(s->d.shape[1], nkb);
        CHECK_EQ(wd->d.dtype, (uint32_t)enc.plane[0].dtype);
        CHECK_EQ(std::string(wd->d.planes), std::string(want_planes));
        CHECK_EQ(wd->d.shape[0], K);
        CHECK_EQ(wd->d.shape[1], 512);
        CHECK_EQ(sd->d.dtype, (uint32_t)RAD_BF16);
        CHECK_EQ(std::string(sd->d.planes), std::string("scale"));
        CHECK_EQ(sd->d.shape[0], K);
        CHECK_EQ(sd->d.shape[1], 512 / 128);
    }
}

TEST(qwen35moe_fp8_keeps_the_pair_for_trellis_iqr_experts) {
    MetaKV mk = q35moe_meta();
    const RadEncoding trel = iqr_trellis_enc();
    REQUIRE(rad_enc_valid(&trel));
    /* kTrellisMad u4 L16 tcq_rb32 E4M3 under kE4m3Tensor: a computed trellis form word. */
    const RadEncoding stored_trel = iqr_stored_enc(0x1B0046u, 5120);
    REQUIRE(rad_enc_valid(&stored_trel));
    for (const RadEncoding* enc : { &trel, &stored_trel }) {
        RadBuilder b;
        b.encs = { { "ffn_gate_up_exps", *enc }, { "ffn_down_exps", *enc } };
        RadBuildCtx ctx = build_ctx();
        REQUIRE_EQ(qwen35moe_fp8::declare(&b, mk.meta(), &ctx), RAD_OK);
        CHECK_EQ(count_op(b, "moe_gemm_iqr"), 2 * 8);
        CHECK_EQ(count_op(b, "moe_gemm_iqr_gq"), 0);
        const RecWeight* w = find_w(b, "blk.0.ffn_gate_up_exps.0.weight");
        const RecWeight* s = find_w(b, "blk.0.ffn_gate_up_exps.0.scale");
        REQUIRE(w != nullptr); REQUIRE(s != nullptr);
        const bool stored = rad_enc_is(enc, "stored");
        CHECK_EQ(std::string(w->d.planes), std::string(stored ? "lane,codes" : "codes,trellis,trellis.mad"));
        CHECK_EQ(w->d.dtype, (uint32_t)(stored ? RAD_U8 : RAD_U4));
        CHECK_EQ(std::string(s->d.planes), std::string(stored ? "scale,codes" : "scale,scale.col"));
        CHECK_EQ(s->d.dtype, (uint32_t)(stored ? RAD_U8 : RAD_F32));
        CHECK_EQ(s->d.shape[0], 2 * 512);
        CHECK_EQ(s->d.shape[1], 5120);
    }
}

/* A stored container whose form word is a plain one declares the fused op at the same dims; without
 * the op in the loaded library the pair stands alone (the CPU backend's fallback). */
TEST(qwen35moe_fp8_declares_a_stored_plain_iqr_table_and_falls_back_without_the_fused_op) {
    MetaKV mk = q35moe_meta();
    /* kTable u4 on the bf16 scale: 3 | 4 << 4. */
    const RadEncoding stored_plain = iqr_stored_enc(0x43u, 5120);
    REQUIRE(rad_enc_valid(&stored_plain));
    for (bool have_gq : { true, false }) {
        RadBuilder b;
        if (!have_gq) b.undeclared.insert("moe_gemm_iqr_gq");
        b.encs = { { "ffn_gate_up_exps", stored_plain }, { "ffn_down_exps", stored_plain } };
        RadBuildCtx ctx = build_ctx();
        REQUIRE_EQ(qwen35moe_fp8::declare(&b, mk.meta(), &ctx), RAD_OK);
        CHECK_EQ(count_op(b, "moe_gemm_iqr"), 2 * 8);
        CHECK_EQ(count_op(b, "moe_gemm_iqr_gq"), have_gq ? 8 : 0);
        if (have_gq) {
            const RecOp* gq = find_op(b, "moe_gemm_iqr_gq");
            REQUIRE(gq != nullptr);
            CHECK_EQ(pint(gq, "N"), 2 * 512);
            CHECK_EQ(pint(gq, "K"), 5120);
        }
        const RecWeight* w = find_w(b, "blk.0.ffn_gate_up_exps.0.weight");
        const RecWeight* s = find_w(b, "blk.0.ffn_gate_up_exps.0.scale");
        REQUIRE(w != nullptr); REQUIRE(s != nullptr);
        CHECK_EQ(w->d.dtype, (uint32_t)RAD_U8);
        CHECK_EQ(std::string(w->d.planes), std::string("lane,codes"));
        CHECK_EQ(w->d.shape[0], 2 * 512);
        CHECK_EQ(w->d.shape[1], 5120);
        CHECK_EQ(s->d.dtype, (uint32_t)RAD_U8);
        CHECK_EQ(std::string(s->d.planes), std::string("scale,codes"));
        CHECK_EQ(s->d.shape[0], 2 * 512);
        CHECK_EQ(s->d.shape[1], 5120);
    }
}

/* The routed model's engine steps, its routed MTP head included, lint clean at one and two
 * ranks. */
TEST(qwen35moe_fp8_steps_lint_clean_with_its_routed_mtp_head) {
    MetaKV mk = q35moe_meta();
    lint_qwen35_fp8_family(qwen35moe_fp8::declare, qwen35moe_fp8::step, mk.meta(), 3, false, 0);
}

/* The 35B-A3B-VL (Sage-A1.5's shape): the routed trunk and the vision tower declare together,
 * the tower once and not a copy a rank, and the routed MTP head beside them. */
TEST(qwen35moe_fp8_declares_the_vision_tower_beside_the_routed_trunk) {
    MetaKV mk = q35moe_vl_meta();
    /* With no encoder budget the tower is not declared, whatever the container carries. */
    {
        RadBuilder b;
        RadBuildCtx ctx = vl_ctx(0);
        REQUIRE_EQ(qwen35moe_fp8::declare(&b, mk.meta(), &ctx), RAD_OK);
        CHECK(b.encoder_name.empty());
        CHECK(find_w(b, "v.patch.weight") == nullptr);
        CHECK_EQ(count_op(b, "router_topk"), 8);
    }
    RadBuilder b;
    RadBuildCtx ctx = vl_ctx(1024);
    ctx.max_spec = 3;
    REQUIRE_EQ(qwen35moe_fp8::declare(&b, mk.meta(), &ctx), RAD_OK);

    CHECK_EQ(b.encoder_name, std::string("vision"));
    CHECK_EQ(b.encoder.modalities, (uint32_t)(RAD_MM_IMAGE | RAD_MM_VIDEO));
    CHECK_EQ(b.encoder.max_patches, 1024);
    CHECK_EQ(b.encoder.n_embd, 5120);
    CHECK_EQ(b.encoder.merge, 4);

    /* The trunk is still the routed one (eight blocks, plus the MTP layer's own router under
     * --max-spec 3), and the shared expert is still folded in. */
    CHECK_EQ(count_op(b, "router_topk"), 9);
    CHECK(count_op(b, "moe_gemm_q") >= 16);

    /* 3 stem + 12 a block + 6 merger, each mapped from the checkpoint's model.visual.*. */
    int nv = 0;
    for (const auto& w : b.weights)
        if (w.name.rfind("v.", 0) == 0) {
            ++nv;
            CHECK(find_map(b, w.name) != nullptr);
        }
    CHECK_EQ(nv, 3 + 12 * 2 + 6);
}

/* A DFlash2 drafter merged into the routed VL trunk (data/recipes/sage-a1.5-fp8-df2.recipe)
 * replaces the routed MTP head: the block drafter is declared at the trained block, the MTP
 * layer and its router are not, and the vision tower still is, at one rank and two. The probe
 * fixes the depth at the block. */
TEST(qwen35moe_fp8_dflash2_drafter_replaces_the_routed_mtp_head) {
    MetaKV mk = with_dflash2(q35moe_vl_meta());
    for (int world : { 1, 2 })
        for (int rank = 0; rank < world; ++rank) {
            RadBuilder b;
            RadBuildCtx ctx = spec_ctx(rank, world, 7);
            ctx.max_enc_patches = 1024;
            REQUIRE_EQ(qwen35moe_fp8::declare(&b, mk.meta(), &ctx), RAD_OK);
            CHECK_EQ((int)b.drafter.kind, (int)RAD_DRAFT_BLOCK);
            CHECK_EQ(b.drafter_name, std::string("dflash2"));
            CHECK_EQ(b.drafter.depth, 7);
            CHECK_EQ(b.drafter.block, 8);
            CHECK(find_b(b, "mtp_x") == nullptr);
            CHECK(noted(b, "the DFlash2 drafter replaces the 1-layer MTP head"));
            /* Eight routed blocks and no router for the MTP layer. */
            CHECK_EQ(count_op(b, "router_topk"), 8);
            for (const auto& w : b.weights) CHECK(w.name.rfind("blk.8.", 0) != 0);
            const RecBuf* src = find_b(b, "dflash_src");
            REQUIRE(src != nullptr);
            CHECK_EQ(src->d.shape[1], 3 * 5120);
            CHECK_EQ(b.encoder_name, std::string("vision"));
        }
    RadArchProbe p{};
    CHECK_OK(qwen35moe_fp8::probe(mk.meta(), &p));
    CHECK_EQ(p.draft_depth, 7);
    CHECK_EQ(p.draft_depth_fixed, 1);
    /* The same container under --num-speculative-tokens 0 declares neither drafter. */
    RadBuilder b;
    RadBuildCtx ctx = build_ctx();
    REQUIRE_EQ(qwen35moe_fp8::declare(&b, mk.meta(), &ctx), RAD_OK);
    CHECK_EQ((int)b.drafter.kind, (int)RAD_DRAFT_NONE);
    CHECK(find_b(b, "dflash_src") == nullptr);
    CHECK(find_b(b, "mtp_x") == nullptr);
}

/* The routed trunk's engine steps with the DFlash2 drafter (verify, context pass, query pass)
 * lint clean at one and two ranks. */
TEST(qwen35moe_fp8_steps_lint_clean_with_a_dflash2_drafter) {
    MetaKV mk = with_dflash2(q35moe_meta());
    lint_qwen35_fp8_family(qwen35moe_fp8::declare, qwen35moe_fp8::step, mk.meta(), 7, true, 8);
}

/* data/recipes/sage-a1.5-mxfp4-df2.recipe's encodings: every trunk linear, the routed and shared
 * experts and the drafter's linears OCP-MXFP4, the lm_head block fp8, the draft head 2-bit. The
 * drafter's keys come first (its names contain the trunk's), the lm_head's last (`output.weight`
 * is in `attn_output.weight`). Every routed GEMM and every trunk linear reads mxfp4a8, at one
 * rank and two. */
TEST(qwen35moe_fp8_serves_the_mxfp4_trunk_experts_and_drafter) {
    MetaKV mk = with_dflash2(q35moe_meta());
    const RadEncoding mx = rad_enc_affine(RAD_FP4E2M1, RAD_E8M0, 1, 32);
    RadEncoding u2 = rad_enc_affine(RAD_U2, RAD_F16, 1, 128);
    rad_enc_add_plane(&u2, "zero", RAD_U8, 1, 128);
    for (int world : { 1, 2 })
        for (int rank = 0; rank < world; ++rank) {
            RadBuilder b;
            b.encs = { { "dflash.draft_head", u2 }, { "dflash.", mx } };
            for (const char* t : { "attn_qg.weight", "attn_k.weight", "attn_v.weight",
                                   "attn_output.weight", "ssm_inz.weight", "ssm_out.weight",
                                   "ffn_gate_up_exps", "ffn_down_exps", "ffn_gate_up_shexp",
                                   "ffn_down_shexp" })
                b.encs.push_back({ t, mx });
            b.encs.push_back({ "output.weight", rad_enc_affine(RAD_F8E4M3, RAD_BF16, 128, 128) });
            RadBuildCtx ctx = spec_ctx(rank, world, 7);
            REQUIRE_EQ(qwen35moe_fp8::declare(&b, mk.meta(), &ctx), RAD_OK);
            int moe = 0, trunk = 0, drafter = 0;
            for (const auto& o : b.ops) {
                if (o.op == "moe_gemm_q") {
                    ++moe;
                    CHECK_EQ(pstr(&o, "dtype"), std::string("mxfp4a8"));
                }
                if (o.op != "gemm_nt_q" || o.w.empty()) continue;
                const std::string& wn = b.weights[o.w[0] - 1].name;
                if (wn.rfind("blk.", 0) == 0) {
                    ++trunk;
                    CHECK_EQ(pstr(&o, "dtype"), std::string("mxfp4a8"));
                } else if (wn.rfind("dflash.blk.", 0) == 0) {
                    ++drafter;
                    CHECK_EQ(pstr(&o, "dtype"), std::string("mxfp4a8"));
                }
            }
            CHECK(moe >= 16);
            /* q|gate, k, v, o for 2 attention layers; qkv|z and out for 6 delta-net layers */
            CHECK(trunk >= 2 * 4 + 6 * 2);
            CHECK(drafter > 0);
        }
}

/* `layer_types` is checked against the interval rule, not ignored: a model built with the wrong
 * layers linear still generates fluent text. A disagreeing, short or unknown schedule is refused
 * by every plugin of the family; an agreeing one declares. */
TEST(the_qwen35_family_refuses_a_layer_schedule_that_contradicts_its_interval) {
    const char* agree = "linear_attention linear_attention linear_attention full_attention "
                        "linear_attention linear_attention linear_attention full_attention";
    const char* wrong = "linear_attention linear_attention full_attention linear_attention "
                        "linear_attention linear_attention linear_attention full_attention";
    const char* shrt  = "linear_attention linear_attention linear_attention full_attention";
    const char* odd   = "linear_attention linear_attention linear_attention sliding_attention "
                        "linear_attention linear_attention linear_attention full_attention";
    for (const char* s : { agree, wrong, shrt, odd }) {
        const int want = s == agree ? RAD_OK : RAD_E_UNSUPPORTED;
        MetaKV b16(qwen35_meta());
        b16.set("layer_types", s);
        MetaKV f8 = q35fp8_meta();
        f8.set("layer_types", s);
        RadBuildCtx ctx = build_ctx();
        RadBuilder x, y;
        CHECK_EQ(stderr_of_rc([&] { return qwen35_bf16::declare(&x, b16.meta(), &ctx); }), want);
        CHECK_EQ(stderr_of_rc([&] { return qwen35_fp8::declare(&y, f8.meta(), &ctx); }), want);
    }
    /* Flash-Next reads the same key under its own spelling. */
    MetaKV q4(qwen4exp_meta());
    q4.set("layer_types", wrong);
    RadBuildCtx c4 = build_ctx(0, 1);
    c4.max_tok = 2048; c4.max_seqs = 8; c4.max_spec = 3; c4.max_ctx = 200000;
    RadBuilder z;
    CHECK_EQ(stderr_of_rc([&] { return qwen4exp_fp8::declare(&z, q4.meta(), &c4); }),
             RAD_E_UNSUPPORTED);
}

/* ==================================================================== qwen35_w8a8 */

namespace {

/* The dense fixture as data/recipes/q38-27b-w8a8-df2.recipe states it: w8a8 / fwht128. */
MetaKV q35w8a8_meta() {
    MetaKV k = q35fp8_meta();
    k.m.quant = "w8a8_fwht128";
    k.m.name  = "test-qwen35-27b-w8a8";
    k.set("quantization_config.quant_method", "w8a8").set("quantization_config.fmt", "fwht128");
    return k;
}

/* The recipe's encodings by declared name: the eight trunk linears int8 (`/fwht128` unless
 * `rotated` is false, which the plugin refuses), an int8 lm_head, and the DFlash2 drafter's MXFP4
 * linears with its 2-bit head. The drafter's keys come first because its names contain the
 * trunk's (dflash.blk.0.attn_k.weight), and the head's last because `output.weight` is in
 * `attn_output.weight`. */
void w8a8_encs(RadBuilder* b, bool rotated = true) {
    RadEncoding i8 = rad_enc_affine(RAD_I8, RAD_BF16, 1, 128);
    if (rotated) rad_enc_copy_str(i8.transform, "fwht128");
    RadEncoding u2 = rad_enc_affine(RAD_U2, RAD_F16, 1, 128);
    rad_enc_add_plane(&u2, "zero", RAD_U8, 1, 128);
    b->encs = { { "dflash.draft_head", u2 },
                { "dflash.", rad_enc_affine(RAD_FP4E2M1, RAD_E8M0, 1, 32) } };
    for (const char* t : { "attn_qg.weight", "attn_k.weight", "attn_v.weight",
                           "attn_output.weight", "ssm_inz.weight", "ssm_out.weight",
                           "ffn_gate_up.weight", "ffn_down.weight" })
        b->encs.push_back({ t, i8 });
    b->encs.push_back({ "output.weight", rad_enc_affine(RAD_I8, RAD_BF16, 1, 128) });
}

/* qwen35_w8a8::declare with the recipe's encodings, in lint_qwen35_fp8_family's shape. */
int w8a8_declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    w8a8_encs(b);
    return qwen35_w8a8::declare(b, meta, ctx);
}

}  /* namespace */

/* The `_had_quant_i8g` producers and the ops that write those codes in their epilogue (the
 * attention gate's, the delta net's decode conv fold's), which libr4d serves and libref does not. */
const char* const kW8a8Fused[] = { "rmsnorm_had_quant_i8g", "ar_rmsnorm_had_quant_i8g",
                                   "gated_had_quant_i8g", "gate_had_quant_i8g",
                                   "gdn_conv_recurrent_update_had" };

/* Where the `_had_quant_i8g` producers are not served, every trunk linear of a rotated int8
 * container is an i8a8h GEMM right behind its own had_quant_act_i8g, at one rank and two: 2
 * attention layers of four linears, 6 delta-net layers of two and 8 feed-forwards of two. None is
 * left at fp8, which is what a linear that missed the encoding falls back to, and the MLP declares
 * no gated fold (an fp8a8 tile over E4M3 codes). The four trunk activations carry an int8 pair;
 * the delta net's `gdn_in` feeds no int8 linear. */
TEST(qwen35_w8a8_serves_every_trunk_linear_rotated_int8) {
    MetaKV mk = q35w8a8_meta();
    for (int world : { 1, 2 }) {
        RadBuilder b;
        for (const char* op : kW8a8Fused) b.undeclared.insert(op);
        w8a8_encs(&b);
        RadBuildCtx ctx = build_ctx(0, world);
        REQUIRE_EQ(qwen35_w8a8::declare(&b, mk.meta(), &ctx), RAD_OK);
        int rot = 0, paired = 0;
        for (size_t i = 0; i < b.ops.size(); ++i) {
            const RecOp& o = b.ops[i];
            if (o.op != "gemm_nt_q") continue;
            CHECK_EQ(pstr(&o, "dtype"), std::string("i8a8h"));
            if (pstr(&o, "dtype") != "i8a8h") continue;
            ++rot;
            paired += i > 0 && b.ops[i - 1].op == "had_quant_act_i8g";
        }
        CHECK_EQ(rot, 2 * 4 + 6 * 2 + 8 * 2);
        CHECK_EQ(paired, rot);
        CHECK_EQ(count_op(b, "quant_act_i8g"), 0);
        CHECK_EQ(count_op(b, "gemm_nt_q_gated"), 0);
        for (const char* a : { "h.q8", "attn_out.q8", "gdn_o.q8", "ffn.q8" })
            CHECK(find_b(b, a) != nullptr);
        CHECK(find_b(b, "gdn_in.q8") == nullptr);
    }
}

/* Where they are served, the norms, the gated product, the attention gate and the delta net's
 * decode conv fold write had_quant_act_i8g's codes into the int8 pair, and the projections reading
 * them declare no quantiser: had_quant_act_i8g is left only as the delta net's quantiser of the
 * rows its decode fold does not serve (6), every norm is the rotated twin (at two ranks with its
 * fused all-reduce form beside it), every feed-forward's product is gated_had_quant_i8g and every
 * attention gate gate_had_quant_i8g. No E4M3 norm or gated quantiser is left, and the 36 GEMMs are
 * unchanged. */
TEST(qwen35_w8a8_feeds_its_rotated_codes_from_the_producers_where_libr4d_serves_them) {
    MetaKV mk = q35w8a8_meta();
    for (int world : { 1, 2 }) {
        RadBuilder b;
        w8a8_encs(&b);
        RadBuildCtx ctx = build_ctx(0, world);
        REQUIRE_EQ(qwen35_w8a8::declare(&b, mk.meta(), &ctx), RAD_OK);
        int rot = 0;
        for (const RecOp& o : b.ops) rot += o.op == "gemm_nt_q" && pstr(&o, "dtype") == "i8a8h";
        CHECK_EQ(rot, 2 * 4 + 6 * 2 + 8 * 2);
        CHECK_EQ(count_op(b, "had_quant_act_i8g"), 6);
        CHECK_EQ(count_op(b, "rmsnorm_had_quant_i8g"), 8 + 8);
        CHECK_EQ(count_op(b, "gated_had_quant_i8g"), 8);
        CHECK_EQ(count_op(b, "gate_had_quant_i8g"), 2);
        CHECK_EQ(count_op(b, "gdn_conv_recurrent_update_had"), 6);
        for (const char* op : { "rmsnorm_quant_fp8", "ar_rmsnorm_quant_fp8", "gated_quant_fp8",
                                "quant_act_i8g" })
            CHECK_EQ(count_op(b, op), 0);
        CHECK_EQ(count_op(b, "ar_rmsnorm_had_quant_i8g") > 0, world == 2);
    }
}

/* What the int8 build refuses: a trunk that is not int8 (no stated encoding, which a block-fp8
 * plugin reads as fp8), a plain int8 trunk (the descriptor names the rotation, and a plain weight
 * served behind the rotated quantiser would be wrong), and a container stated for another format
 * or without the rotation's `fmt`. */
TEST(qwen35_w8a8_refuses_what_is_not_a_rotated_int8_trunk) {
    RadBuildCtx ctx = build_ctx();
    {
        MetaKV mk = q35w8a8_meta();
        RadBuilder b;
        CHECK_EQ(stderr_of_rc([&] { return qwen35_w8a8::declare(&b, mk.meta(), &ctx); }),
                 RAD_E_DTYPE);
    }
    {
        MetaKV mk = q35w8a8_meta();
        RadBuilder b;
        w8a8_encs(&b, false);
        CHECK_EQ(stderr_of_rc([&] { return qwen35_w8a8::declare(&b, mk.meta(), &ctx); }),
                 RAD_E_DTYPE);
    }
    {
        MetaKV mk = q35w8a8_meta();
        mk.set("quantization_config.quant_method", "fp8").set("quantization_config.fmt", "e4m3");
        RadBuilder b;
        w8a8_encs(&b);
        CHECK_EQ(stderr_of_rc([&] { return qwen35_w8a8::declare(&b, mk.meta(), &ctx); }),
                 RAD_E_UNSUPPORTED);
    }
    {
        MetaKV mk = q35w8a8_meta();
        mk.drop("quantization_config.fmt");
        RadBuilder b;
        w8a8_encs(&b);
        CHECK_EQ(stderr_of_rc([&] { return qwen35_w8a8::declare(&b, mk.meta(), &ctx); }),
                 RAD_E_UNSUPPORTED);
    }
}

/* Every engine step lints clean at one and two ranks, with the MTP head's passes and with the
 * DFlash2 drafter's, whose depth the probe fixes at its trained block as qwen35_fp8's does. */
TEST(qwen35_w8a8_steps_lint_clean_with_its_mtp_head_and_a_dflash2_drafter) {
    MetaKV mtp = q35w8a8_meta();
    lint_qwen35_fp8_family(w8a8_declare, qwen35_w8a8::step, mtp.meta(), 3, false, 0);
    MetaKV df = with_dflash2(q35w8a8_meta());
    lint_qwen35_fp8_family(w8a8_declare, qwen35_w8a8::step, df.meta(), 7, true, 8);
    RadArchProbe p{};
    CHECK_OK(qwen35_w8a8::probe(df.meta(), &p));
    CHECK_EQ(p.draft_depth, 7);
}

/* ==================================================================== llama_fp8 and DSpark */

namespace {

/* MiniCPM5-2B's graph cut to four layers at a quarter of its width, with the DSpark drafter
 * MiniCPM5-2B-DSpark ships merged under `draft.`: two layers reading trunk layers 0, 2 and 3, a
 * block of seven, the rank-64 bigram head. */
MetaKV llama_meta(const char* quant = "fp8_e4m3") {
    RadModelMeta m{};
    m.arch_id = "llama"; m.name = "test-minicpm5"; m.quant = quant;
    m.n_layers = 4; m.n_embd = 1024; m.n_head = 8; m.n_head_kv = 2; m.head_dim = 128;
    m.n_ff = 2048; m.n_vocab = 32000; m.n_ctx_train = 32768;
    m.rms_eps = 1e-5f; m.rope_theta = 5e6f; m.rope_scale = 1.0f;
    return MetaKV(m);
}

MetaKV with_dspark(MetaKV k) {
    k.set("draft.architectures", "DSparkDraftModel")
     .set("draft.num_hidden_layers", "2")
     .set("draft.head_dim", "128")
     .set("draft.num_attention_heads", "8")
     .set("draft.num_key_value_heads", "2")
     .set("draft.intermediate_size", "2048")
     .set("draft.rms_norm_eps", "1e-06")
     .set("draft.rope_theta", "1000000")
     .set("draft.vocab_size", "32000")
     .set("draft.target_layer_ids", "0 2 3")
     .set("draft.block_size", "7")
     .set("draft.mask_token_id", "31999")
     .set("draft.markov_rank", "64")
     .set("draft.markov_head_type", "vanilla");
    return k;
}

RadBuildCtx dspark_ctx(int rank, int world) {
    RadBuildCtx c = spec_ctx(rank, world, 7);
    c.max_seqs = 16;     /* room for a query pass past 64 rows */
    return c;
}

/* Moves the declarations of `moved`, in their order, to just before `before`, as a plugin that
 * declared them there would have, and renumbers the recorded issues to match. */
void redeclare_before(RadBuilder& b, const std::vector<std::unique_ptr<RadCtx>>& ctxs,
                      const std::vector<rad_op>& moved, rad_op before) {
    std::set<rad_op> mv(moved.begin(), moved.end());
    std::vector<rad_op> order;
    for (rad_op h = 1; h <= (rad_op)b.ops.size(); ++h) {
        if (mv.count(h)) continue;
        if (h == before) order.insert(order.end(), moved.begin(), moved.end());
        order.push_back(h);
    }
    std::vector<rad_op> to(b.ops.size() + 1, 0);
    std::vector<RecOp> ops;
    for (size_t i = 0; i < order.size(); ++i) {
        to[order[i]] = (rad_op)(i + 1);
        ops.push_back(b.ops[order[i] - 1]);
    }
    b.ops = ops;
    for (const auto& c : ctxs)
        for (RecIssue& is : c->issues) is.op = to[is.op];
}

}  /* namespace */

/* The plain LLaMA graph's engine steps lint clean at one and two ranks, with the DSpark drafter's
 * context and query passes behind a verify. Ten sequences at a block of seven is 70 query rows,
 * past the 64 the fused gate_up GEMM serves, so the unfused feed-forward path runs too. */
TEST(llama_fp8_steps_lint_clean_with_a_dspark_drafter) {
    MetaKV mk = with_dspark(llama_meta());
    for (int world : { 1, 2 })
        for (int rank = 0; rank < world; ++rank) {
            RadBuilder b;
            RadBuildCtx ctx = dspark_ctx(rank, world);
            REQUIRE_EQ(llama_fp8::declare(&b, mk.meta(), &ctx), RAD_OK);
            CHECK_EQ((int)b.drafter.kind, (int)RAD_DRAFT_BLOCK);
            CHECK_EQ(b.drafter.depth, 7);
            CHECK_EQ(b.drafter.block, 7);       /* every row predicts, the anchor included */
            CHECK_EQ(b.drafter.mask_token, 31999);
            const int64_t gated = llama_fp8::g_model[rank].ds.gated_rows;
            for (const auto& k : { kit(b, { 1, 1, 1 }, {}), kit(b, {}, { 40 }),
                                   kit(b, { 8, 1 }, { 5 }) }) {
                const auto v = run_passes(b, llama_fp8::step, { k.get() }, rank, world);
                CHECK_PASSES(b, v);
            }
            for (int64_t n_seq : { 4, 10 }) {
                const auto ver = kit(b, std::vector<int>((size_t)n_seq, 8), {});
                const auto ctxp = context_pass(b, *ver);
                const auto qry = query_pass(b, n_seq, 7, 7);
                const auto v = run_passes(b, llama_fp8::step, { ver.get(), ctxp.get(), qry.get() },
                                          rank, world);
                CHECK_PASSES(b, v);
                /* The feed-forward of the query pass takes the fold up to its band, the pair past
                 * it. */
                const bool fold = gated > 0 && n_seq * 7 <= gated;
                const auto ops = issued_ops(b, *v[2]);
                CHECK_EQ(count_issued(ops, "silu_mul") > 0, !fold);
            }
        }
}

/* Declaration order is liveness, and DSpark's norms are declared where its step issues them. Moved
 * back to where they once were, all ahead of the layers, the residual stream's planned life ends
 * before the first layer's temporaries begin; past the fused GEMM's 64 rows the unfused
 * feed-forward writes those temporaries, and the lint reports the stream being read after them. */
TEST(the_step_lint_catches_dspark_norms_declared_ahead_of_their_layers) {
    MetaKV mk = with_dspark(llama_meta());
    for (int64_t n_seq : { 4, 10 }) {
        RadBuilder b;
        RadBuildCtx ctx = dspark_ctx(0, 1);
        REQUIRE_EQ(llama_fp8::declare(&b, mk.meta(), &ctx), RAD_OK);
        const rad::arch::Dspark& ds = llama_fp8::g_model[0].ds;
        const auto ver = kit(b, std::vector<int>((size_t)n_seq, 8), {});
        const auto ctxp = context_pass(b, *ver);
        const auto qry = query_pass(b, n_seq, 7, 7);
        const auto v = run_passes(b, llama_fp8::step, { ver.get(), ctxp.get(), qry.get() });
        CHECK_PASSES(b, v);

        std::vector<rad_op> norms;
        for (int64_t l = 0; l < ds.g.n_layer; ++l) {
            norms.push_back(ds.op_anorm[l]);
            norms.push_back(ds.op_fnorm[l]);
        }
        norms.push_back(ds.op_outnorm);
        redeclare_before(b, v, norms, ds.op_qat);
        const auto f = lint_step(b, view(v));
        bool stream = false;
        for (const auto& s : f)
            stream |= has(s, "reads 'ds_x'") && (has(s, "'ds_gate_up'") || has(s, "'ds_ffn'"));
        if (n_seq * 7 > ds.gated_rows) CHECK(stream);
        else                           CHECK(!stream);
    }
}

/* A drafter's taps name trunk layers. Out-of-range ids are dropped, not clamped (the drafter
 * belongs to another target), parsing stops at the first non-number, and a drafter naming no
 * layer of this model is refused. So are a trained block other than the serve's depth, a Markov
 * rank the walk cannot apply, and a head type other than the bigram. */
TEST(llama_reads_its_drafters_taps_and_refuses_what_dspark_does_not_implement) {
    {
        MetaKV mk = with_dspark(llama_meta());
        mk.set("draft.target_layer_ids", "[1, 99, 3, -2]");
        RadBuilder b;
        RadBuildCtx ctx = dspark_ctx(0, 1);
        REQUIRE_EQ(llama_fp8::declare(&b, mk.meta(), &ctx), RAD_OK);
        CHECK_EQ(llama_fp8::g_model[0].n_taps, 2);
        CHECK_EQ(llama_fp8::g_model[0].tap_layer[0], 1);
        CHECK_EQ(llama_fp8::g_model[0].tap_layer[1], 3);
        CHECK_EQ(find_b(b, "draft_src")->d.shape[1], 2 * 1024);
    }
    auto refused = [](MetaKV mk, int max_spec = 7) {
        RadBuilder b;
        RadBuildCtx ctx = dspark_ctx(0, 1);
        ctx.max_spec = max_spec;
        return stderr_of_rc([&] { return llama_fp8::declare(&b, mk.meta(), &ctx); });
    };
    CHECK_EQ(refused(with_dspark(llama_meta()).set("draft.target_layer_ids", "7 9")),
             RAD_E_UNSUPPORTED);
    CHECK_EQ(refused(with_dspark(llama_meta()), 6), RAD_E_UNSUPPORTED);
    CHECK_EQ(refused(with_dspark(llama_meta()).set("draft.markov_rank", "48")), RAD_E_UNSUPPORTED);
    CHECK_EQ(refused(with_dspark(llama_meta()).set("draft.markov_head_type", "mlp")),
             RAD_E_UNSUPPORTED);
    CHECK_EQ(refused(with_dspark(llama_meta()).drop("draft.block_size")), RAD_E_FORMAT);
    CHECK_EQ(refused(with_dspark(llama_meta()).drop("draft.mask_token_id")), RAD_E_FORMAT);
    /* Without speculation the drafter is ignored and the trunk declares alone. */
    RadBuilder b;
    MetaKV mk = with_dspark(llama_meta());
    RadBuildCtx ctx = build_ctx();
    REQUIRE_EQ(llama_fp8::declare(&b, mk.meta(), &ctx), RAD_OK);
    CHECK_EQ((int)b.drafter.kind, (int)RAD_DRAFT_NONE);
    CHECK(find_b(b, "draft_src") == nullptr);
    /* The probe reports the trained block, fixed. */
    RadArchProbe p{};
    CHECK_OK(llama_fp8::probe(mk.meta(), &p));
    CHECK_EQ(p.draft_depth, 7);
    CHECK_EQ(p.draft_depth_fixed, 1);
    CHECK_EQ(p.chain_pays, 0);
}

/* One graph, two descriptors: llama_dense_fp8 serves the dense checkpoint a recipe quantises
 * (descriptor ""), llama_fp8 the fp8 one, each refusing the other's, and both declare the same
 * ops and weights. */
TEST(llama_dense_fp8_declares_the_fp8_graph_for_the_dense_descriptor) {
    MetaKV fp8 = with_dspark(llama_meta());
    MetaKV dense = with_dspark(llama_meta(""));
    RadBuildCtx ctx = dspark_ctx(0, 1);
    RadBuilder a, d;
    REQUIRE_EQ(llama_fp8::declare(&a, fp8.meta(), &ctx), RAD_OK);
    REQUIRE_EQ(llama_dense_fp8::declare(&d, dense.meta(), &ctx), RAD_OK);
    CHECK_EQ(join(op_names(a)), join(op_names(d)));
    REQUIRE_EQ(a.weights.size(), d.weights.size());
    for (size_t i = 0; i < a.weights.size(); ++i) {
        CHECK_EQ(a.weights[i].name, d.weights[i].name);
        CHECK_EQ(a.weights[i].d.dtype, d.weights[i].d.dtype);
    }
    RadBuilder x, y;
    CHECK_EQ(stderr_of_rc([&] { return llama_fp8::declare(&x, dense.meta(), &ctx); }),
             RAD_E_UNSUPPORTED);
    CHECK_EQ(stderr_of_rc([&] { return llama_dense_fp8::declare(&y, fp8.meta(), &ctx); }),
             RAD_E_UNSUPPORTED);
    /* Its steps are llama_fp8's. A plugin keeps one model per rank, so declare again after the
     * refusal above replaced it. */
    d = RadBuilder{};
    REQUIRE_EQ(llama_dense_fp8::declare(&d, dense.meta(), &ctx), RAD_OK);
    const auto ver = kit(d, std::vector<int>(4, 8), {});
    const auto ctxp = context_pass(d, *ver);
    const auto qry = query_pass(d, 4, 7, 7);
    const auto v = run_passes(d, llama_dense_fp8::step, { ver.get(), ctxp.get(), qry.get() });
    CHECK_PASSES(d, v);
}

/* ==================================================================== qwen4exp_fp8 stepped */

namespace {

RadBuildCtx q4_ctx(int rank, int world, int64_t max_seqs = 8) {
    RadBuildCtx c = build_ctx(rank, world);
    c.max_tok = 2048; c.max_seqs = max_seqs; c.max_spec = 3; c.max_ctx = 200000;
    return c;
}

/* The 2-bit draft head's encoding (u2 codes, an f16 scale and a u8 zero per 128), as the recipe
 * writes `mtp.draft_head.weight`. */
RadEncoding u2_head() {
    RadEncoding u2 = rad_enc_affine(RAD_U2, RAD_F16, 1, 128);
    rad_enc_add_plane(&u2, "zero", RAD_U8, 1, 128);
    return u2;
}

/* The Flash-Next fixture with 32 experts instead of 512: the step and its lint do not depend on
 * the expert count, and declaring 512 experts on every rank is most of a test's time. */
MetaKV q4_small() {
    MetaKV k(qwen4exp_meta());
    k.set("num_experts", "32");
    return k;
}

/* The issues of op `name` in a pass. */
std::vector<const RecIssue*> issues_of(const RadBuilder& b, const RadCtx& c, const char* name) {
    std::vector<const RecIssue*> v;
    for (const auto& i : c.issues)
        if (const RecOp* o = b.op_of(i.op); o && o->op == name) v.push_back(&i);
    return v;
}

}  /* namespace */

/* Flash-Next's engine steps lint clean at one, two and four ranks: decode, a prefill chunk after
 * a long history (the sparse attention), a mixed step, and a verify followed by the MTP head's
 * history pass and rounds, the 2-bit draft head and its vocab-parallel gather included. */
TEST(flashnext_steps_lint_clean_at_one_two_and_four_ranks) {
    MetaKV mk = q4_small();
    const RadModelMeta& meta = *mk.meta();
    for (int world : { 1, 2, 4 })
        for (int rank = 0; rank < world; ++rank) {
            RadBuilder b;
            b.encs = { { "draft_head", u2_head() } };
            RadBuildCtx ctx = q4_ctx(rank, world);
            REQUIRE_EQ(qwen4exp_fp8::declare(&b, &meta, &ctx), RAD_OK);
            REQUIRE_EQ((int)b.drafter.kind, (int)RAD_DRAFT_SERIAL);
            for (const auto& k : { kit(b, { 1, 1, 1, 1 }, {}), kit(b, {}, { 64, 64 }, 9000),
                                   kit(b, { 1, 4 }, { 6 }, 300) }) {
                const auto v = run_passes(b, qwen4exp_fp8::step, { k.get() }, rank, world);
                CHECK_PASSES(b, v);
            }
            const auto ver = kit(b, std::vector<int>(4, 4), {});
            const auto his = history_pass(b, *ver);
            const auto r2 = round_pass(b, 4, 2), r3 = round_pass(b, 4, 3);
            const auto v = run_passes(b, qwen4exp_fp8::step,
                                      { ver.get(), his.get(), r2.get(), r3.get() }, rank, world);
            CHECK_PASSES(b, v);
        }
}

/* Sparse attention issues one row per query, chunked by the split-KV scratch it declared, never
 * by `max_seqs`: with four sequences allowed, a 1024-token chunk after a long history is one
 * launch of the gated form, or four of 256 rows where only the plain form resolves. Rows of four
 * would be 256 launches a layer. */
TEST(flashnext_sparse_attention_chunks_by_its_scratch_not_by_max_seqs) {
    MetaKV mk = q4_small();
    const RadModelMeta& meta = *mk.meta();
    for (int gated = 0; gated < 2; ++gated) {
        RadBuilder b;
        if (!gated) b.refuse.insert("attn_paged_gate_quant");
        RadBuildCtx ctx = q4_ctx(0, 1, 4);
        REQUIRE_EQ(qwen4exp_fp8::declare(&b, &meta, &ctx), RAD_OK);
        const auto k = kit(b, {}, { 1024 }, 9000);
        const auto v = run_passes(b, qwen4exp_fp8::step, { k.get() });
        CHECK_PASSES(b, v);
        const auto at = issues_of(b, *v[0], gated ? "attn_paged_gate_quant" : "attn_paged");
        /* Two full-attention layers. */
        REQUIRE_EQ(at.size(), (size_t)(gated ? 2 : 2 * 4));
        for (const RecIssue* i : at) {
            CHECK_EQ(i->n, 1);                               /* q_len 1: a row is a query */
            CHECK_EQ(i->opd[0].rows, gated ? 1024 : 256);    /* queries in this launch */
            CHECK_EQ(i->opd[2].rows, i->opd[0].rows);        /* one selection row a query */
        }
    }
}

/* The indexer's unfinished block is state, not scratch: each QSA layer stores it in the linear
 * `kv_qsa_tail` group at its own layer, so two layers never share one tail and a slot survives
 * across steps. */
TEST(flashnext_qsa_tail_is_per_layer_state) {
    MetaKV mk = q4_small();
    const RadModelMeta& meta = *mk.meta();
    RadBuilder b;
    RadBuildCtx ctx = q4_ctx(0, 1);
    REQUIRE_EQ(qwen4exp_fp8::declare(&b, &meta, &ctx), RAD_OK);
    rad_kvgroup tail = 0;
    for (size_t g = 0; g < b.kv_groups.size(); ++g)
        if (b.kv_groups[g].name == "kv_qsa_tail") tail = (rad_kvgroup)(g + 1);
    REQUIRE(tail != 0);
    CHECK_EQ((int)b.kv_groups[tail - 1].d.kind, (int)RAD_KV_LINEAR);
    const auto k = kit(b, { 1, 1 }, {});
    const auto v = run_passes(b, qwen4exp_fp8::step, { k.get() });
    CHECK_PASSES(b, v);
    std::set<int64_t> layers;
    for (const RecIssue* i : issues_of(b, *v[0], "qsa_tail_store"))
        for (const RadOperand& o : i->opd)
            if (o.kind == RAD_OPK_KV) {
                CHECK_EQ(o.handle, tail);
                layers.insert(o.offset);
            }
    CHECK(layers == (std::set<int64_t>{ 3, 7 }));
}

/* The rope table has a row for every position a step can name: a verify and the draft rounds run
 * up to max_spec past max_ctx, so a table ending at max_ctx would rotate them by unwritten rows.
 * Every draft pass fills its own rows before anything reads them, since a round's positions are
 * ones the trunk step never wrote. */
TEST(flashnext_rope_table_reaches_past_the_context_and_draft_passes_fill_it_first) {
    MetaKV mk = q4_small();
    const RadModelMeta& meta = *mk.meta();
    RadBuilder b;
    RadBuildCtx ctx = q4_ctx(0, 1);
    REQUIRE_EQ(qwen4exp_fp8::declare(&b, &meta, &ctx), RAD_OK);
    const RecBuf* cs = find_b(b, "rope_cs");
    REQUIRE(cs != nullptr);
    CHECK(cs->d.shape[0] >= ctx.max_ctx + ctx.max_spec);
    const rad_buf h = (rad_buf)buf_named(b, "rope_cs");
    const auto ver = kit(b, std::vector<int>(4, 4), {});
    const auto his = history_pass(b, *ver);
    const auto r2 = round_pass(b, 4, 2), r3 = round_pass(b, 4, 3);
    const auto v = run_passes(b, qwen4exp_fp8::step, { ver.get(), his.get(), r2.get(), r3.get() });
    CHECK_PASSES(b, v);
    for (size_t p = 1; p < v.size(); ++p) {
        int first_write = -1, first_read = -1;
        for (size_t i = 0; i < v[p]->issues.size(); ++i) {
            const RecIssue& is = v[p]->issues[i];
            const RecOp* o = b.op_of(is.op);
            bool names = false;
            for (const RadOperand& od : is.opd) names |= od.kind == RAD_OPK_BUF && od.handle == h;
            if (!names) continue;
            if (in(o->writes, h) && first_write < 0) first_write = (int)i;
            if (in(o->reads, h) && first_read < 0) first_read = (int)i;
        }
        CHECK(first_write >= 0);
        CHECK(first_read < 0 || first_write < first_read);
        CHECK_EQ(b.op_of(v[p]->issues[0].op)->op, std::string("rope_table"));
    }
}

/* A draft pass refills the rope table before the head's first op, while the carry `mtp_hin` holds
 * the rows the previous pass left, so the table's planned life must reach the carry's or the
 * planner may give the two one set of bytes. Without qk_norm_rope_gate (the fused attention
 * prologue and the indexer's) no head op reads the table, so only the head's own declaration of
 * the refill carries its life there. At one rank and two, with the fused prologue and without, the
 * table is live at the carry's first op and a verify, the history pass and two rounds lint clean. */
TEST(flashnext_draft_passes_refill_the_rope_table_where_the_carry_is_live) {
    MetaKV mk = q4_small();
    const RadModelMeta& meta = *mk.meta();
    for (int fused = 0; fused < 2; ++fused)
        for (int world : { 1, 2 }) {
            RadBuilder b;
            if (!fused) b.undeclared.insert("qk_norm_rope_gate");
            RadBuildCtx ctx = q4_ctx(0, world);
            REQUIRE_EQ(qwen4exp_fp8::declare(&b, &meta, &ctx), RAD_OK);
            CHECK_EQ(count_op(b, "qk_norm_rope_gate") > 0, fused == 1);
            const std::vector<Live> L = liveness(b);
            const rad_buf cs = (rad_buf)buf_named(b, "rope_cs");
            const rad_buf hin = (rad_buf)buf_named(b, "mtp_hin");
            REQUIRE(cs && hin);
            CHECK(L[cs].planned && L[hin].planned);
            CHECK(L[cs].lo <= L[hin].lo && L[hin].lo <= L[cs].hi);
            const auto ver = kit(b, std::vector<int>(4, 4), {});
            const auto his = history_pass(b, *ver);
            const auto r2 = round_pass(b, 4, 2), r3 = round_pass(b, 4, 3);
            const auto v = run_passes(b, qwen4exp_fp8::step,
                                      { ver.get(), his.get(), r2.get(), r3.get() }, 0, world);
            CHECK_PASSES(b, v);
        }
}

/* ============================================================ lever SD on the Qwen line
 *
 * fn4 draft_sample, the comparison the 17.12. digest asks for on Qwen 4: the coupled round draws
 * x ~ Q from the head's own final reranked top eight instead of keeping its argmax, and the verify
 * couples the target's own draw to it. Nothing exercises it on the Qwen line yet, and two host
 * facts decide whether a card comparison can run at all:
 *
 *   - the declaration: with --draft-coupling on and the checkpoint's 2-bit draft head (the recipe's
 *     `mtp.draft_head.weight rtn codes=u2`), the head declares the two planes the engine finds by
 *     name and checks at bringup, and one `mtp_couple_propose` op a round, over the whole
 *     vocabulary and the final reranked shortlist, issued once in that round's draft pass;
 *   - a form whose recipe leaves the draft head bf16 declares no such plane, and --draft-coupling
 *     on then dies at bringup on the engine's own line ("declared no coupled MTP planes"): the
 *     comparison needs the served recipe, and a bf16-head form cannot start coupled by accident.
 *
 * The temperature-0 control (rule B) is not here, because it holds before any card: at T = 0 the
 * scheduler stages mode 0 draws whatever the switch says (sched/mtp_couple_plan.h,
 * mtp_couple_plan_test.cpp), and a mode-0 draw leaves the proposal and the verify as today's. */
TEST(flashnext_draft_sample_declares_the_coupled_rounds_the_engine_reads) {
    MetaKV mk = q4_small();
    const RadModelMeta& meta = *mk.meta();
    RadBuilder b;
    b.encs = { { "draft_head", u2_head() } };
    RadBuildCtx ctx = q4_ctx(0, 1, 4);
    ctx.draft_coupling = true;
    REQUIRE_EQ(qwen4exp_fp8::declare(&b, &meta, &ctx), RAD_OK);
    REQUIRE_EQ((int)b.drafter.kind, (int)RAD_DRAFT_SERIAL);
    CHECK_EQ(b.drafter.depth, 3);

    /* The engine's contract with the head (engine_draft.cpp): the draws plane is one row a card
     * slot, the states a [rounds, rows, words] plane, both persistent so a staged draw survives the
     * cycle. */
    const RecBuf* draws = find_b(b, "mtp_couple_draws");
    const RecBuf* state = find_b(b, "mtp_couple_state");
    REQUIRE(draws != nullptr && state != nullptr);
    CHECK_EQ(draws->d.shape[0], ctx.max_seqs);
    CHECK_EQ(draws->d.shape[1], (int64_t)RAD_MTP_COUPLE_DRAW_WORDS);
    CHECK_EQ((int)draws->d.kind, (int)RAD_BUF_PERSIST);
    CHECK_EQ((int)state->d.rank, 3);
    CHECK_EQ(state->d.shape[0], ctx.max_spec);
    CHECK_EQ(state->d.shape[1], ctx.max_seqs);
    CHECK_EQ(state->d.shape[2], (int64_t)RAD_MTP_COUPLE_STATE_WORDS);
    CHECK_EQ((int)state->d.kind, (int)RAD_BUF_PERSIST);

    /* One propose op a round: the whole vocabulary (the shortlist's ids are global, the merge
     * keeps them), the final reranked shortlist in, column 0 rewritten in place, and the round's
     * state written for the engine's readback. */
    CHECK_EQ(count_op(b, "mtp_couple_propose"), 3);
    const rad_buf didx = (rad_buf)buf_named(b, "mtp_didx");
    const rad_buf dval = (rad_buf)buf_named(b, "mtp_dval");
    const rad_buf cdr = (rad_buf)buf_named(b, "mtp_couple_draws");
    const rad_buf cst = (rad_buf)buf_named(b, "mtp_couple_state");
    REQUIRE(didx && dval && cdr && cst);
    int round = 0;
    for (const auto& o : b.ops) {
        if (o.op != "mtp_couple_propose") continue;
        ++round;
        CHECK_EQ(pint(&o, "round"), round);
        CHECK_EQ(pint(&o, "max_rounds"), 3);
        CHECK_EQ(pint(&o, "n_vocab"), meta.n_vocab);
        CHECK(in(o.reads, didx) && in(o.reads, dval) && in(o.reads, cdr));
        CHECK_EQ(o.writes.size(), (size_t)2);
        CHECK(in(o.writes, didx) && in(o.writes, cst));
    }
    CHECK_EQ(round, 3);

    /* A draft pass issues its own round's op once, over the pass's drafting rows, and last: the
     * shortlist it rewrites is what the advance takes, so nothing after it may read the argmax.
     * Round 1 runs in the history pass (the head refuses a draft_pass 1: "that round is carried by
     * the history pass"), rounds 2 and 3 in their own one-row-a-sequence passes. */
    auto check_round = [&](const RadCtx& c, int r) {
        const auto pro = issues_of(b, c, "mtp_couple_propose");
        REQUIRE_EQ(pro.size(), (size_t)1);
        CHECK_EQ(pro[0]->n, 4);
        CHECK_EQ(pint(b.op_of(pro[0]->op), "round"), r);
        CHECK_EQ(pro[0]->op, c.issues.back().op);
        /* Its draws are the pass's rows of the plane, and its states the round's whole plane (the
         * round is the op's param; the kernel indexes the plane by it). */
        bool got_draws = false, got_state = false;
        for (const RadOperand& od : pro[0]->opd) {
            if (od.kind != RAD_OPK_BUF) continue;
            if (od.handle == cdr) { got_draws = true; CHECK_EQ(od.rows, 4); CHECK_EQ(od.offset, (int64_t)0); }
            if (od.handle == cst) { got_state = true; CHECK_EQ(od.offset, (int64_t)0); }
        }
        CHECK(got_draws && got_state);
    };
    const auto ver = kit(b, std::vector<int>(4, 4), {});
    const auto his = history_pass(b, *ver);
    const auto r2 = round_pass(b, 4, 2), r3 = round_pass(b, 4, 3);
    const auto v = run_passes(b, qwen4exp_fp8::step,
                              { ver.get(), his.get(), r2.get(), r3.get() });
    CHECK_PASSES(b, v);
    check_round(*v[1], 1);
    check_round(*v[2], 2);
    check_round(*v[3], 3);
}

/* The same start without the checkpoint's 2-bit draft head: the rounds read the bf16 head, there is
 * no candidate shortlist to draw Q over, and no coupled plane is declared -- so the engine's
 * bringup line refuses --draft-coupling on rather than the head pretending to couple. And a depth
 * past the state plane's rounds is refused at declare. */
TEST(flashnext_draft_coupling_needs_the_two_bit_draft_head_and_a_round_in_range) {
    MetaKV mk = q4_small();
    const RadModelMeta& meta = *mk.meta();
    {
        RadBuilder b;   /* no "draft_head" encoding: the head stays bf16 */
        RadBuildCtx ctx = q4_ctx(0, 1, 4);
        ctx.draft_coupling = true;
        REQUIRE_EQ(qwen4exp_fp8::declare(&b, &meta, &ctx), RAD_OK);
        CHECK(find_b(b, "mtp_couple_draws") == nullptr);
        CHECK(find_b(b, "mtp_couple_state") == nullptr);
        CHECK_EQ(count_op(b, "mtp_couple_propose"), 0);
        /* The control: the head runs through the ordinary logits path instead (no candidate plane,
         * so nothing to propose from, and the drafter keeps no proposal buffer of its own). */
        CHECK(find_b(b, "mtp_didx") == nullptr);
        CHECK(!b.drafter.proposal);
        const auto ver = kit(b, std::vector<int>(2, 4), {});
        const auto his = history_pass(b, *ver);
        const auto v = run_passes(b, qwen4exp_fp8::step, { ver.get(), his.get() });
        CHECK_PASSES(b, v);
        CHECK_EQ(issues_of(b, *v[1], "mtp_couple_propose").size(), (size_t)0);
        CHECK_EQ(issues_of(b, *v[1], "logits_gemm").size() > 0, true);
    }
    {
        RadBuilder b;
        b.encs = { { "draft_head", u2_head() } };
        RadBuildCtx ctx = q4_ctx(0, 1, 4);
        ctx.draft_coupling = true;
        ctx.max_spec = (int64_t)RAD_MTP_COUPLE_MAX_ROUNDS + 1;
        CHECK_EQ(stderr_of_rc([&] { return qwen4exp_fp8::declare(&b, &meta, &ctx); }),
                 RAD_E_UNSUPPORTED);
    }
}

/* The vocab-parallel draft head gathers each rank's top-R as (id, value) pairs: a row is 2R
 * floats, whole 16-byte words, and the gather moves every draft row's. A row of one pair (8 bytes)
 * is what the two-rank gather cannot take. */
TEST(flashnext_draft_head_gathers_whole_candidate_rows_at_two_ranks) {
    MetaKV mk = q4_small();
    const RadModelMeta& meta = *mk.meta();
    RadBuilder b;
    b.encs = { { "draft_head", u2_head() } };
    RadBuildCtx ctx = q4_ctx(0, 2);
    REQUIRE_EQ(qwen4exp_fp8::declare(&b, &meta, &ctx), RAD_OK);
    const RecOp* topk = nullptr;
    for (const auto& o : b.ops)
        if (o.op == "row_topk" && param(&o, "vocab_off")) topk = &o;
    const RecOp* ag = find_op(b, "all_gather");
    REQUIRE(topk != nullptr && ag != nullptr);
    const long long R = pint(topk, "R");
    CHECK(R >= 2);
    CHECK_EQ(pint(ag, "row"), 2 * R);
    CHECK_EQ(pint(ag, "row") * 4 % 16, 0);
    CHECK_EQ(pint(ag, "world_size"), 2);
    const long long rows = ctx.max_seqs * (1 + ctx.max_spec);
    CHECK_EQ(pint(ag, "numel"), rows * 2 * R);
    const RecBuf* pair = find_b(b, "mtp_dpair");
    const RecBuf* gath = find_b(b, "mtp_dgath");
    REQUIRE(pair != nullptr && gath != nullptr);
    CHECK_EQ(pair->d.shape[1] * pair->d.shape[2], 2 * R);
    CHECK_EQ(gath->d.shape[1] * gath->d.shape[2], 2 * 2 * R);
}

/* ==================================================================== embgemma2 */

namespace {

/* EmbeddingGemma 2 cut to six layers (five sliding, one whole-input, its 5:1), with its vision
 * tower and audio encoder cut to two layers each. */
MetaKV eg2_meta() {
    RadModelMeta m{};
    m.arch_id = "embeddinggemma2"; m.name = "test-embgemma2"; m.quant = "";
    m.n_layers = 6; m.n_embd = 512; m.n_head = 4; m.n_head_kv = 2; m.head_dim = 256;
    m.n_ff = 2048; m.n_vocab = 262144; m.n_ctx_train = 2048;
    m.rms_eps = 1e-6f; m.rope_theta = 1e4f; m.rope_scale = 1.0f;
    MetaKV k(m);
    k.set("layer_types", "sliding_attention sliding_attention sliding_attention sliding_attention "
                         "sliding_attention full_attention")
     .set("rope_parameters.sliding_attention.rope_theta", "10000")
     .set("rope_parameters.full_attention.rope_theta", "1000000")
     .set("sliding_window", "512")
     .set("per_layer_config.05.head_dim", "512")
     .set("per_layer_config.05.num_key_value_heads", "1")
     .set("hidden_size_per_layer_input", "512")
     .set("embedding_dim", "768")
     .set("vision_config.model_type", "gemma4_vision")
     .set("vision_config.hidden_size", "768")
     .set("vision_config.num_attention_heads", "12")
     .set("vision_config.head_dim", "64")
     .set("vision_config.intermediate_size", "3072")
     .set("vision_config.pooling_kernel_size", "3")
     .set("vision_config.position_embedding_size", "10240")
     .set("vision_config.num_hidden_layers", "2")
     .set("vision_config.patch_size", "16")
     .set("vision_config.rope_parameters.rope_theta", "100")
     .set("vision_config.rope_parameters.rope_type", "default")
     .set("vision_config.hidden_activation", "gelu_pytorch_tanh")
     .set("audio_config.model_type", "gemma4_audio")
     .set("audio_config.hidden_size", "1024")
     .set("audio_config.num_attention_heads", "8")
     .set("audio_config.output_proj_dims", "1536")
     .set("audio_config.attention_chunk_size", "12")
     .set("audio_config.attention_context_left", "13")
     .set("audio_config.attention_context_right", "0")
     .set("audio_config.attention_logit_cap", "50")
     .set("audio_config.num_hidden_layers", "2")
     .set("audio_config.conv_kernel_size", "5")
     .set("audio_config.residual_weight", "0.5")
     .set("audio_config.hidden_act", "silu")
     .set("audio_config.subsampling_conv_channels", "128 32")
     .set("preprocessor.feature_size", "128");
    return k;
}

RadBuildCtx eg2_ctx() {
    RadBuildCtx c = build_ctx();
    c.max_enc_patches = 9 * 64;
    c.max_audio_frames = 400;
    return c;
}

/* An encoder pass of `n` patches in one segment, every coordinate plane filled. */
struct EncKit {
    std::vector<uint16_t> pix;
    std::vector<int32_t>  coord, cu;
    RadBatch b{};
};
std::unique_ptr<EncKit> enc_pass(int32_t mod, int64_t n, int64_t patch_dim) {
    auto k = std::make_unique<EncKit>();
    k->pix.assign((size_t)(n * patch_dim), 0);
    k->coord.assign((size_t)(4 * n), 1);
    k->cu = { 0, (int32_t)n };
    k->b.enc = mod;
    k->b.enc_n_patch = n;
    k->b.enc_pixels = k->pix.data();
    k->b.enc_coord = k->coord.data();
    k->b.enc_n_seg = 1;
    k->b.enc_cu = k->cu.data();
    k->b.enc_max_seg = (int32_t)n;
    return k;
}

}  /* namespace */

/* An embedding model: a pooled f32 output and no logits, attention bidirectional on every layer
 * (a window on the sliding ones, one more than the reference's radius since attn_dense's bound is
 * strict), each layer's residual gated by its slice of the per-layer inputs and scaled by its
 * learned scalar, and both media encoders declared. */
TEST(embgemma2_declares_a_pooled_encoder_with_both_media_towers) {
    MetaKV mk = eg2_meta();
    RadBuilder b;
    RadBuildCtx ctx = eg2_ctx();
    REQUIRE_EQ(embgemma2::declare(&b, mk.meta(), &ctx), RAD_OK);
    CHECK_EQ(b.logits, (rad_buf)0);
    REQUIRE(b.pooled != 0);
    const RadBufDecl& p = b.bufs[b.pooled - 1].d;
    CHECK_EQ(p.dtype, (uint32_t)RAD_F32);
    CHECK_EQ(p.shape[0], ctx.max_seqs);
    CHECK_EQ(p.shape[1], 768);
    CHECK_EQ(count_op(b, "logits_gemm"), 0);
    std::vector<long long> win;
    for (const auto& o : b.ops)
        if (o.op == "attn_dense" && pint(&o, "causal") == 0 && pint(&o, "head_dim") >= 256) {
            win.push_back(pint(&o, "window"));
            CHECK_NEAR(pflt(&o, "scale"), 1.0, 0.0);
        }
    CHECK(win == (std::vector<long long>{ 513, 513, 513, 513, 513, 0 }));
    CHECK_EQ(count_op(b, "mul_weight"), 6);       /* the layer scalars */
    CHECK_EQ(count_op(b, "seg_mean"), 1);
    CHECK_EQ(b.encoder_name, std::string("vision"));
    CHECK_EQ(b.audio_encoder_name, std::string("audio"));
    CHECK_EQ(b.audio_encoder.max_patches, 400);
    CHECK_EQ(b.audio_encoder.merge, 4);
    CHECK_EQ(count_op(b, "scatter_rows"), 1);
    for (const auto& o : b.ops)
        if (o.resolved) CHECK(o.uses_declared);
    for (const auto& w : b.weights) CHECK(find_map(b, w.name) != nullptr);
}

/* What it refuses: a second rank, a container without layer_types or with a kind it does not
 * know or a count that is not the model's, and an audio tower that is not the conformer it
 * implements. */
TEST(embgemma2_refuses_what_it_does_not_serve) {
    RadBuildCtx ctx = eg2_ctx();
    auto rc = [&](MetaKV mk, const RadBuildCtx& c) {
        RadBuilder b;
        return stderr_of_rc([&] { return embgemma2::declare(&b, mk.meta(), &c); });
    };
    CHECK_EQ(rc(eg2_meta(), build_ctx(0, 2)), RAD_E_UNSUPPORTED);
    CHECK_EQ(rc(eg2_meta().drop("layer_types"), ctx), RAD_E_INVAL);
    CHECK_EQ(rc(eg2_meta().set("layer_types", "sliding_attention sliding_attention "
                                              "sliding_attention sliding_attention "
                                              "sliding_attention chunked_attention"), ctx),
             RAD_E_UNSUPPORTED);
    CHECK_EQ(rc(eg2_meta().set("layer_types", "sliding_attention full_attention"), ctx),
             RAD_E_INVAL);
    CHECK_EQ(rc(eg2_meta().set("audio_config.residual_weight", "1.0"), ctx), RAD_E_UNSUPPORTED);
    CHECK_EQ(rc(eg2_meta().drop("embedding_dim"), ctx), RAD_E_INVAL);
}

/* The text pass over three whole inputs (one with an image's rows scattered in), the vision pass
 * and the audio pass each lint clean, and every GEMM reads whole rows: the audio encoder's clamp
 * copy feeding a GEMM is a buffer of its own width, not a slice of a wider one. */
TEST(embgemma2_text_and_media_passes_lint_clean_and_feed_gemms_whole_rows) {
    MetaKV mk = eg2_meta();
    RadBuilder b;
    RadBuildCtx ctx = eg2_ctx();
    REQUIRE_EQ(embgemma2::declare(&b, mk.meta(), &ctx), RAD_OK);
    const auto text = kit(b, {}, { 12, 7, 30 });
    static const int32_t rows[] = { 2, 3, 4 };
    static uint16_t embd[3 * 512];
    text->b.n_mm_rows = 3;
    text->b.mm_rows = rows;
    text->b.mm_embd = embd;
    const auto vis = enc_pass(RAD_MM_IMAGE, 9 * 16, 3 * 16 * 16);
    const auto aud = enc_pass(RAD_MM_AUDIO, 400, 128);
    std::vector<const RadBatch*> passes = { &text->b, &vis->b, &aud->b };
    for (const RadBatch* pb : passes) {
        RadCtx c{ .b = &b, .batch = pb };
        embgemma2::step(&c, pb);
        CHECK(c.step_fail.empty());
        CHECK(!c.issues.empty());
        CHECK_LINT(b, &c);
        if (pb == &text->b) {
            /* the pooled rows, one per input */
            const RecIssue& last = c.issues.back();
            CHECK_EQ(last.n, 3);
            CHECK_EQ(last.opd.back().handle, b.pooled);
        }
    }
    /* A pass past the declared audio frames, or not whole output rows, is refused. */
    for (int64_t n : { 404, 398 }) {
        const auto bad = enc_pass(RAD_MM_AUDIO, n, 128);
        RadCtx c{ .b = &b, .batch = &bad->b };
        embgemma2::step(&c, &bad->b);
        CHECK(!c.step_fail.empty());
        CHECK(c.issues.empty());
    }
}

/* Gemma 4 E4B with its audio encoder: the conformer EmbeddingGemma 2 declares
 * (rad_block_gemma4_audio.h), read under the conditional-generation checkpoint's `model.` prefix,
 * its mel bins from processor_config.json's feature_extractor. Its rows go through the same media
 * scatter as an image's, the pass lints clean, and the probe states 30 s of frames. */
TEST(gemma4_e4b_declares_its_audio_encoder) {
    std::vector<const char*> keys(std::begin(k_gem4e_keys), std::end(k_gem4e_keys));
    std::vector<const char*> vals(std::begin(k_gem4e_vals), std::end(k_gem4e_vals));
    const char* ak[] = { "audio_config.model_type", "audio_config.hidden_size",
                         "audio_config.num_attention_heads", "audio_config.output_proj_dims",
                         "audio_config.attention_chunk_size", "audio_config.attention_context_left",
                         "audio_config.attention_context_right", "audio_config.attention_logit_cap",
                         "audio_config.num_hidden_layers", "audio_config.conv_kernel_size",
                         "audio_config.residual_weight", "audio_config.hidden_act",
                         "audio_config.subsampling_conv_channels",
                         "processor.feature_extractor.feature_size" };
    const char* av[] = { "gemma4_audio", "1024", "8", "1536", "12", "13", "0", "50", "2", "5", "0.5",
                         "silu", "128 32", "128" };
    keys.insert(keys.end(), std::begin(ak), std::end(ak));
    vals.insert(vals.end(), std::begin(av), std::end(av));
    RadModelMeta meta = gemma4_e4b_meta();
    meta.n_kv = (int)keys.size(); meta.kv_key = keys.data(); meta.kv_val = vals.data();
    RadBuilder b;
    RadBuildCtx ctx = build_ctx();
    ctx.max_audio_frames = 400;
    REQUIRE_EQ(gemma4_bf16::declare(&b, &meta, &ctx), RAD_OK);
    CHECK_EQ(b.audio_encoder_name, std::string("audio"));
    CHECK_EQ(b.audio_encoder.max_patches, 400);
    CHECK_EQ(b.audio_encoder.merge, 4);
    CHECK_EQ(b.audio_encoder.n_embd, meta.n_embd);
    const RecMap* emb = find_map(b, "a.embed");
    REQUIRE(emb != nullptr);
    CHECK(emb->src == std::vector<std::string>{ "model.embed_audio.embedding_projection.weight" });
    const RecMap* c0 = find_map(b, "a.sscp.c0");
    REQUIRE(c0 != nullptr);
    CHECK(c0->src == std::vector<std::string>{
                         "model.audio_tower.subsample_conv_projection.layer0.conv.weight" });
    /* the media scatter, and the per-layer inputs' pad rows over the same positions */
    CHECK_EQ(count_op(b, "scatter_rows"), 2);

    const auto aud = enc_pass(RAD_MM_AUDIO, 400, 128);
    RadCtx c{ .b = &b, .batch = &aud->b };
    gemma4_bf16::step(&c, &aud->b);
    CHECK(c.step_fail.empty());
    CHECK(!c.issues.empty());
    CHECK_LINT(b, &c);

    RadArchProbe pr{};
    REQUIRE_EQ(gemma4_bf16::probe(&meta, &pr), RAD_OK);
    CHECK_EQ(pr.audio_frames, 3000);
}

/* ==================================================================== nomicbert */

namespace {

/* Nomic BERT cut to two layers: one dense and one routed at moe_every_n_layers 2, two heads of
 * 32, ffn 128, four experts top 2, vocab 128. Its config spells the dimensions n_* and reads
 * post-norm. */
MetaKV nb_meta() {
    RadModelMeta m{};
    m.arch_id = "nomicbert"; m.name = "test-nomicbert"; m.quant = "";
    m.n_layers = 2; m.n_embd = 64; m.n_head = 2; m.n_head_kv = 2; m.head_dim = 32;
    m.n_ff = 128; m.n_vocab = 128; m.n_ctx_train = 2048;
    m.rms_eps = 1e-5f; m.rope_theta = 1e4f; m.rope_scale = 1.0f;
    m.n_expert = 4; m.n_expert_used = 2;
    MetaKV k(m);
    k.set("model_type", "nomic_bert")
     .set("moe_every_n_layers", "2")
     .set("moe_normalize_expert_weights", "0")
     .set("num_shared_experts", "0")
     .set("prenorm", "0")
     .set("causal", "0")
     .set("activation_function", "gelu")
     .set("rotary_emb_interleaved", "0")
     .set("rotary_emb_fraction", "1.0")
     .set("type_vocab_size", "1");
    return k;
}

}  /* namespace */

/* A post-norm encoder: word and token-type embeddings, emb_ln, then two layers, one dense and one
 * with a top-2 router over four experts, each layer's attention bidirectional at 1/sqrt(64) over
 * NeoX rotary, and a mean pool cast into the f32 pooled buffer. No logits and no lm_head. */
TEST(nomicbert_declares_a_pooled_post_norm_encoder) {
    MetaKV mk = nb_meta();
    RadBuilder b;
    RadBuildCtx ctx = build_ctx();
    REQUIRE_EQ(nomicbert::declare(&b, mk.meta(), &ctx), RAD_OK);
    CHECK_EQ(b.logits, (rad_buf)0);
    REQUIRE(b.pooled != 0);
    const RadBufDecl& p = b.bufs[b.pooled - 1].d;
    CHECK_EQ(p.dtype, (uint32_t)RAD_F32);
    CHECK_EQ(p.shape[0], ctx.max_seqs);
    CHECK_EQ(p.shape[1], (int64_t)64);

    CHECK_EQ(count_op(b, "logits_gemm"), 0);
    CHECK_EQ(count_op(b, "embed_lookup"), 1);
    CHECK_EQ(count_op(b, "table_add"), 1);          /* the token-type table only */
    CHECK_EQ(count_op(b, "layernorm"), 5);          /* emb_ln and two norms on each of two layers */
    CHECK_EQ(count_op(b, "gemm_nt_bias"), 6);       /* qkv and out twice, fc1 and fc2 once */
    CHECK_EQ(count_op(b, "gemm_nt"), 1);            /* the router */
    CHECK_EQ(count_op(b, "rope"), 2);
    CHECK_EQ(count_op(b, "attn_dense"), 2);
    CHECK_EQ(count_op(b, "router_topk"), 1);
    CHECK_EQ(count_op(b, "moe_scatter"), 1);
    CHECK_EQ(count_op(b, "moe_gemm"), 2);
    CHECK_EQ(count_op(b, "gelu"), 1);
    CHECK_EQ(count_op(b, "moe_gather"), 1);
    CHECK_EQ(count_op(b, "add"), 1);                /* the routed residual */
    CHECK_EQ(count_op(b, "seg_mean"), 1);
    CHECK_EQ(count_op(b, "cast"), 1);

    std::vector<std::string> orders;
    for (const auto& o : b.ops) {
        if (o.op == "attn_dense") {
            CHECK_EQ(pint(&o, "head_dim"), 32);
            CHECK_EQ(pint(&o, "gqa"), 1);
            CHECK_EQ(pint(&o, "causal"), 0);
            CHECK_EQ(pint(&o, "max_seqlen"), (long long)ctx.max_tok);
            CHECK_NEAR(pflt(&o, "scale"), 0.125, 0.0);
        }
        if (o.op == "router_topk") {
            CHECK_EQ(pint(&o, "norm"), 0);
            CHECK_EQ(pint(&o, "n_expert"), 4);
            CHECK_EQ(pint(&o, "top_k"), 2);
        }
        if (o.op == "moe_gemm") {
            CHECK_EQ(pint(&o, "n_expert"), 4);
            CHECK_EQ(pint(&o, "top_k"), 2);
            orders.push_back(pstr(&o, "a_order"));
        }
        if (o.op == "table_add") {
            CHECK_EQ(pint(&o, "n"), 64);
            CHECK_EQ(pint(&o, "L"), 1);
            CHECK_EQ(pstr(&o, "dtype"), std::string("bf16"));
            REQUIRE_EQ(o.w.size(), (size_t)1);
            CHECK_EQ(b.weights[o.w[0] - 1].name, std::string("token_type.weight"));
            CHECK_EQ(b.weights[o.w[0] - 1].d.dtype, (uint32_t)RAD_BF16);
        }
    }
    CHECK(orders == (std::vector<std::string>{ "token", "sorted" }));

    /* Every declared weight has a name map, and each projection's expert handles are one
     * consecutive run with a slot per projection. */
    for (const auto& w : b.weights) CHECK(find_map(b, w.name) != nullptr);
    /* The dtypes the device rows require. table_add_bf16 reads a bf16 table, so the token-type
     * table is bf16; every linear and the token table are bf16. layernorm and gemm_nt_bias take
     * an f32 gain or bias, so norms and biases stay f32. */
    const RecWeight* tt = find_w(b, "token_type.weight");
    REQUIRE(tt != nullptr);
    CHECK_EQ(tt->d.dtype, (uint32_t)RAD_BF16);
    const RecWeight* tw = find_w(b, "token_embd.weight");
    REQUIRE(tw != nullptr);
    CHECK_EQ(tw->d.dtype, (uint32_t)RAD_BF16);
    for (const char* n : { "emb_ln.weight", "emb_ln.bias", "blk.0.attn_norm.weight",
                           "blk.0.attn_norm.bias", "blk.0.attn_qkv.bias",
                           "blk.0.attn_out.bias", "blk.0.ffn_norm.weight",
                           "blk.0.ffn_norm.bias", "blk.0.ffn_fc1.bias",
                           "blk.0.ffn_fc2.bias", "blk.1.ffn_norm.weight",
                           "blk.1.ffn_norm.bias" }) {
        const RecWeight* w = find_w(b, n);
        REQUIRE(w != nullptr);
        CHECK_EQ(w->d.dtype, (uint32_t)RAD_F32);
    }
    for (const char* n : { "blk.0.attn_qkv.weight", "blk.0.attn_out.weight",
                           "blk.0.ffn_fc1.weight", "blk.0.ffn_fc2.weight",
                           "blk.1.attn_qkv.weight", "blk.1.attn_out.weight",
                           "blk.1.ffn_router.weight", "blk.1.ffn_exp_w1.0.weight",
                           "blk.1.ffn_exp_w2.0.weight" }) {
        const RecWeight* w = find_w(b, n);
        REQUIRE(w != nullptr);
        CHECK_EQ(w->d.dtype, (uint32_t)RAD_BF16);
    }
    auto index_of = [&](const std::string& name) {
        for (size_t i = 0; i < b.weights.size(); ++i) if (b.weights[i].name == name) return (int)i;
        return -1;
    };
    const int w10 = index_of("blk.1.ffn_exp_w1.0.weight");
    REQUIRE(w10 >= 0);
    for (int e = 0; e < 4; ++e) {
        const std::string n1 = "blk.1.ffn_exp_w1." + std::to_string(e) + ".weight";
        const std::string n2 = "blk.1.ffn_exp_w2." + std::to_string(e) + ".weight";
        const RecWeight* a = find_w(b, n1);
        const RecWeight* c = find_w(b, n2);
        REQUIRE(a != nullptr && c != nullptr);
        CHECK_EQ(index_of(n1), w10 + e);
        CHECK_EQ(index_of(n2), w10 + 4 + e);
        CHECK_EQ(a->d.group.expert, e);
        CHECK_EQ(a->d.group.slot, 0);
        CHECK_EQ(c->d.group.expert, e);
        CHECK_EQ(c->d.group.slot, 1);
        CHECK_EQ(a->d.shape[0], (int64_t)128);
        CHECK_EQ(a->d.shape[1], (int64_t)64);
        CHECK_EQ(c->d.shape[0], (int64_t)64);
        CHECK_EQ(c->d.shape[1], (int64_t)128);
    }
}

/* The text pass over three whole inputs lints clean and its last issue writes the pooled rows. */
TEST(nomicbert_text_pass_lints_clean_and_ends_at_the_pooled_buffer) {
    MetaKV mk = nb_meta();
    RadBuilder b;
    RadBuildCtx ctx = build_ctx();
    REQUIRE_EQ(nomicbert::declare(&b, mk.meta(), &ctx), RAD_OK);
    const auto text = kit(b, {}, { 12, 7, 30 });
    RadCtx c{ .b = &b, .batch = &text->b };
    nomicbert::step(&c, &text->b);
    CHECK(c.step_fail.empty());
    CHECK(!c.issues.empty());
    CHECK_LINT(b, &c);
    const RecIssue& last = c.issues.back();
    CHECK_EQ(last.n, (int64_t)3);
    CHECK_EQ(last.opd.back().handle, b.pooled);
    for (const auto& op : issued_ops(b, c)) CHECK(op != std::string("logits_gemm"));
}

/* The probe accepts the config's model_type spelling and refuses another architecture. */
TEST(nomicbert_probe_reads_the_model_type) {
    MetaKV mk = nb_meta();
    RadArchProbe p{};
    CHECK_OK(nomicbert::probe(mk.meta(), &p));
    MetaKV other = nb_meta().set("model_type", "bert");
    CHECK_EQ(stderr_of_rc([&] { return nomicbert::probe(other.meta(), &p); }),
             RAD_E_UNSUPPORTED);
}

/* Gemma 4 12B's media embedders (rad_block_gemma4_unified.h) in place of the tower and the
 * conformer: a picture patch is a 48 x 48 window and an audio frame 640 samples, each one row. The
 * position table [npos, 2, width] is read as its taps 0 (column) and 1 (row) of dimension 1; a
 * vision pass is LayerNorm, the dense with its bias, LayerNorm, the two position rows (the column
 * from coordinate plane 1, the row from plane 0) added in, LayerNorm (eps 1e-5, no config states it),
 * the weightless RMS norm and the projection; an audio pass the norm and its projection. Every rank
 * runs both whole and both lint clean; the probe says one patch a row and 750 frames. */
TEST(the_gemma4_12b_embeds_images_and_audio_without_an_encoder) {
    std::vector<const char*> keys(std::begin(k_gem12_keys), std::end(k_gem12_keys));
    std::vector<const char*> vals(std::begin(k_gem12_vals), std::end(k_gem12_vals));
    const char* mk[] = { "vision_config.model_type", "vision_config.mm_embed_dim",
                         "vision_config.mm_posemb_size", "vision_config.model_patch_size",
                         "vision_config.output_proj_dims", "vision_config.rms_norm_eps",
                         "vision_config.patch_size", "vision_config.pooling_kernel_size",
                         "audio_config.model_type", "audio_config.audio_embed_dim",
                         "audio_config.rms_norm_eps", "processor.feature_extractor.sampling_rate",
                         "processor.feature_extractor.audio_samples_per_token",
                         "processor.audio_seq_length" };
    const char* mv[] = { "gemma4_unified_vision", "3840", "1120", "48", "3840", "1e-06", "16", "3",
                         "gemma4_unified_audio", "640", "1e-06", "16000", "640", "750" };
    keys.insert(keys.end(), std::begin(mk), std::end(mk));
    vals.insert(vals.end(), std::begin(mv), std::end(mv));
    RadModelMeta meta = gemma4_12b_meta();
    meta.n_kv = (int)keys.size(); meta.kv_key = keys.data(); meta.kv_val = vals.data();

    RadArchProbe pr{};
    REQUIRE_EQ(gemma4_bf16::probe(&meta, &pr), RAD_OK);
    CHECK_EQ(pr.enc_merge, 1);
    CHECK_EQ(pr.audio_frames, 750);

    for (int world : { 1, 2, 4 }) {
        for (int rank = 0; rank < world; ++rank) {
            RadBuilder b;
            RadBuildCtx ctx = build_ctx(rank, world);
            ctx.max_enc_patches = 1120;
            ctx.max_audio_frames = 750;
            REQUIRE_EQ(gemma4_bf16::declare(&b, &meta, &ctx), RAD_OK);
            CHECK_EQ(b.encoder_name, std::string("vision"));
            CHECK_EQ(b.encoder.patch_dim, 6912);
            CHECK_EQ(b.encoder.merge, 1);
            CHECK_EQ(b.encoder.max_patches, 1120);
            CHECK_EQ(b.encoder.n_embd, 3840);
            CHECK_EQ(b.audio_encoder_name, std::string("audio"));
            CHECK_EQ(b.audio_encoder.patch_dim, 640);
            CHECK_EQ(b.audio_encoder.merge, 1);
            CHECK_EQ(b.audio_encoder.max_patches, 750);
            CHECK_EQ(count_op(b, "scatter_rows"), 1);
            for (int t = 0; t < 2; ++t) {
                const RecMap* pos = find_map(b, t ? "v.pos_y.weight" : "v.pos_x.weight");
                REQUIRE(pos != nullptr);
                CHECK_EQ(pos->mode, (int)RAD_MAP_TAP);
                CHECK_EQ(pos->concat_dim, 1);
                CHECK(pos->src == std::vector<std::string>{ "model.vision_embedder.pos_embedding" });
                REQUIRE_EQ(pos->src_index.size(), (size_t)1);
                CHECK_EQ(pos->src_index[0], t);
                const RecWeight* w = find_w(b, t ? "v.pos_y.weight" : "v.pos_x.weight");
                REQUIRE(w != nullptr);
                CHECK_EQ(w->d.shape[0], 1120);
                CHECK_EQ(w->d.shape[1], 3840);
            }
            const struct { const char* d; const char* s; } src[] = {
                { "v.ln1.weight", "model.vision_embedder.patch_ln1.weight" },
                { "v.ln1.bias", "model.vision_embedder.patch_ln1.bias" },
                { "v.in.weight", "model.vision_embedder.patch_dense.weight" },
                { "v.in.bias", "model.vision_embedder.patch_dense.bias" },
                { "v.ln2.weight", "model.vision_embedder.patch_ln2.weight" },
                { "v.ln2.bias", "model.vision_embedder.patch_ln2.bias" },
                { "v.pn.weight", "model.vision_embedder.pos_norm.weight" },
                { "v.pn.bias", "model.vision_embedder.pos_norm.bias" },
                { "v.embed.weight", "model.embed_vision.embedding_projection.weight" },
                { "a.embed.weight", "model.embed_audio.embedding_projection.weight" } };
            for (const auto& e : src) {
                const RecMap* mp = find_map(b, e.d);
                REQUIRE(mp != nullptr);
                CHECK(mp->src == std::vector<std::string>{ e.s });
                CHECK(find_w(b, e.d) != nullptr);
            }
            const RecWeight* dense = find_w(b, "v.in.weight");
            REQUIRE(dense != nullptr);
            CHECK_EQ(dense->d.shape[0], 3840);
            CHECK_EQ(dense->d.shape[1], 6912);
            CHECK_EQ(dense->d.shard, (int)RAD_SHARD_NONE);
            CHECK(find_w(b, "v.blk.0.qkv") == nullptr);           /* no tower */
            for (const auto& o : b.ops)
                if (o.op == "layernorm") CHECK_NEAR(pflt(&o, "eps"), 1e-5, 0.0);

            const auto vis = enc_pass(RAD_MM_IMAGE, 280, 6912);
            RadCtx cv{ .b = &b, .batch = &vis->b };
            cv.rank = rank; cv.world = world;
            gemma4_bf16::step(&cv, &vis->b);
            CHECK(cv.step_fail.empty());
            CHECK_LINT(b, &cv);
            const std::vector<std::string> want = { "layernorm", "gemm_nt_bias", "layernorm",
                                                    "embed_lookup", "embed_lookup", "add", "add",
                                                    "layernorm", "rmsnorm", "gemm_nt" };
            CHECK_EQ(join(issued_ops(b, cv)), join(want));
            REQUIRE_EQ(cv.issues.size(), want.size());
            CHECK(cv.issues[0].opd[0].raw == vis->pix.data());
            CHECK(cv.issues[3].opd[0].raw == vis->coord.data() + 280);   /* the column */
            CHECK(cv.issues[4].opd[0].raw == vis->coord.data());         /* the row */
            CHECK_EQ(cv.issues[3].opd[1].handle, (uint32_t)gemma4_bf16::g_model[rank].uvis.w_px);
            CHECK_EQ(cv.issues[4].opd[1].handle, (uint32_t)gemma4_bf16::g_model[rank].uvis.w_py);
            CHECK_EQ(cv.issues.back().n, 280);
            CHECK_EQ(cv.issues.back().opd.back().handle, b.encoder.out);

            const auto aud = enc_pass(RAD_MM_AUDIO, 125, 640);
            RadCtx ca{ .b = &b, .batch = &aud->b };
            ca.rank = rank; ca.world = world;
            gemma4_bf16::step(&ca, &aud->b);
            CHECK(ca.step_fail.empty());
            CHECK_LINT(b, &ca);
            CHECK_EQ(join(issued_ops(b, ca)), join({ "rmsnorm", "gemm_nt" }));
            CHECK_EQ(ca.issues.back().n, 125);
            CHECK_EQ(ca.issues.back().opd.back().handle, b.audio_encoder.out);

            /* More patches than declared is refused, issuing nothing. */
            const auto big = enc_pass(RAD_MM_IMAGE, 1121, 6912);
            RadCtx cb{ .b = &b, .batch = &big->b };
            gemma4_bf16::step(&cb, &big->b);
            CHECK(!cb.step_fail.empty());
            CHECK(cb.issues.empty());
        }
    }
}

/* The 12B (and the 31B) read a picture's placeholders both ways (use_bidirectional_attention
 * "vision") on the sliding layers; the global layers stay causal, as transformers' Gemma 4 masks
 * and KerasHub's have it. Every sliding layer declares a second attention without the causal
 * bound (its window two-sided), the encoder says so to the core (RadEncoderDecl::bidirectional),
 * and on a pass with a run (RadBatch::n_bidi) each sliding layer attends the run's rows again over
 * their sequence's cache up to the run's end, written over the causal result in the same rows.
 * Without the config key, nothing of it. */
TEST(the_gemma4_12b_reads_a_pictures_rows_both_ways) {
    std::vector<const char*> keys(std::begin(k_gem12_keys), std::end(k_gem12_keys));
    std::vector<const char*> vals(std::begin(k_gem12_vals), std::end(k_gem12_vals));
    const char* mk[] = { "vision_config.model_type", "vision_config.mm_embed_dim",
                         "vision_config.mm_posemb_size", "vision_config.model_patch_size",
                         "use_bidirectional_attention" };
    const char* mv[] = { "gemma4_unified_vision", "3840", "1120", "48", "vision" };
    keys.insert(keys.end(), std::begin(mk), std::end(mk));
    vals.insert(vals.end(), std::begin(mv), std::end(mv));
    static const int32_t row[] = { 40 }, seq[] = { 1 }, used[] = { 30 };
    const int64_t L_sliding = 10;                    /* layers 5 and 11 are global */
    /* A run of 10 rows within the window, and one longer than a window of 8, whose rows read the
     * keys behind them only through the window (attn_paged_ahead). */
    const int32_t run = 10;
    static const int32_t rows[] = { run };
    for (const int win : { 1024, 8 })
    for (int mode = 0; mode < 2; ++mode) {          /* 0 on, 1 no key */
        std::vector<const char*> wvals = vals;
        for (size_t k = 0; k < keys.size(); ++k)
            if (!std::strcmp(keys[k], "sliding_window")) wvals[k] = win == 8 ? "8" : "1024";
        for (bool fused : { false, true }) {
            for (int world : { 1, 2 }) {
                for (int rank = 0; rank < world; ++rank) {
                    RadBuilder b;
                    if (fused) {
                        const RadEncoding e = rad_enc_affine(RAD_I4, RAD_F16, 1, 128);
                        b.encs = { { "attn_qkv.", e }, { "attn_o.", e }, { "ffn_gate_up.", e },
                                   { "ffn_down.", e } };
                    }
                    RadModelMeta meta = gemma4_12b_meta();
                    meta.n_kv = (int)keys.size() - (mode == 1 ? 1 : 0);
                    meta.kv_key = keys.data(); meta.kv_val = wvals.data();
                    RadBuildCtx ctx = build_ctx(rank, world);
                    ctx.max_enc_patches = 1120;
                    const int rc = gemma4_bf16::declare(&b, &meta, &ctx);
                    REQUIRE_EQ(rc, RAD_OK);
                    const bool on = mode == 0;
                    CHECK_EQ(b.encoder.bidirectional, on ? 1 : 0);
                    int nc = 0;
                    for (const auto& o : b.ops)
                        if ((o.op == "attn_paged" || o.op == "attn_paged_qrow") && pint(&o, "causal") == 0) {
                            ++nc;
                            CHECK_EQ(pint(&o, "window"), win);
                            CHECK_EQ(pint(&o, "head_dim"), 256);
                        }
                    CHECK_EQ(nc, on ? (int)L_sliding : 0);
                    int na = 0;
                    for (const auto& o : b.ops)
                        if (o.op == "attn_paged_ahead" || o.op == "attn_paged_qrow_ahead") {
                            ++na;
                            CHECK_EQ(pint(&o, "causal"), 0);
                            CHECK_EQ(pint(&o, "window"), win);
                        }
                    CHECK_EQ(na, on ? (int)L_sliding : 0);

                    RadBatch batch = prefill_batch();
                    batch.n_bidi = 1;
                    batch.bidi_row = row; batch.bidi_n = rows; batch.bidi_seq = seq;
                    batch.bidi_used = used;
                    RadCtx c; c.b = &b; c.rank = rank; c.world = world; c.batch = &batch;
                    gemma4_bf16::step(&c, &batch);
                    CHECK_LINT(b, &c);
                    CHECK(c.step_fail.empty());
                    int again = 0;
                    rad_op last_attn = 0;
                    for (const auto& i : c.issues) {
                        const RecOp* o = b.op_of(i.op);
                        if (!o || (o->op != "attn_paged" && o->op != "attn_paged_qrow" &&
                                   o->op != "attn_paged_ahead" && o->op != "attn_paged_qrow_ahead"))
                            continue;
                        if (pint(o, "causal") == 1) { last_attn = i.op; continue; }
                        ++again;
                        CHECK(last_attn != 0);                       /* behind the causal pass */
                        const bool ahead = o->op.size() > 6 && o->op.compare(o->op.size() - 6, 6, "_ahead") == 0;
                        CHECK_EQ(ahead, run > win);
                        CHECK_EQ(i.n, run);
                        REQUIRE(i.opd.size() == 8);
                        CHECK_EQ((int)i.opd[1].kind, (int)RAD_OPK_KV);
                        CHECK(i.opd[3].raw == used);
                        CHECK_EQ(i.opd[3].rows, 1);
                        CHECK_EQ(i.opd[2].rows, 1);                  /* the run's sequence's table */
                        CHECK(i.opd[6].kind == RAD_OPK_NONE);
                        const int64_t qd = (16 / world) * (pint(o, "head_dim"));
                        CHECK_EQ(i.opd[7].offset, 40 * qd);          /* its rows of the output */
                        CHECK_EQ(i.opd[7].rows, run);
                        last_attn = 0;
                    }
                    CHECK_EQ(again, on ? (int)L_sliding : 0);
                }
            }
        }
    }
}

/* ==================================================================== qwenimage21 */

namespace {

/* Qwen-Image 2.1 with every network cut: a two-layer conditioning language model of 512, a
 * two-block DiT of four 128-wide heads (rotary axes 16, 56, 56), and the residual VAE's own
 * shape. */
MetaKV qimg_meta() {
    RadModelMeta m{};
    m.arch_id = "qwenimage21"; m.name = "test-qwen-image"; m.quant = "";
    m.n_layers = 2; m.n_embd = 512; m.n_head = 4; m.n_head_kv = 2; m.head_dim = 128;
    m.n_ff = 1024; m.n_vocab = 151936; m.n_ctx_train = 32768;
    m.rms_eps = 1e-6f; m.rope_theta = 5e6f; m.rope_scale = 1.0f;
    MetaKV k(m);
    std::string mean, sd;
    for (int i = 0; i < 64; ++i) {
        mean += (i ? " " : "") + std::to_string(0.01 * i);
        sd += (i ? " " : "") + std::to_string(1.0 + 0.01 * i);
    }
    k.set("pipeline._class_name", "QwenImage21Pipeline")
     .set("transformer.patch_size", "1")
     .set("transformer.causal_condition", "1")
     .set("transformer.num_layers", "2")
     .set("transformer.attention_head_dim", "128")
     .set("transformer.num_attention_heads", "4")
     .set("transformer.mlp_ratio", "4")
     .set("transformer.in_channels", "64")
     .set("transformer.context_in_dim", "512")
     .set("transformer.axes_dims_rope", "16 56 56")
     .set("vae.is_residual", "1")
     .set("vae.z_dim", "64")
     .set("vae.latents_mean", mean.c_str())
     .set("vae.latents_std", sd.c_str())
     .set("vae.dim_mult", "1 2 4 4 4")
     .set("vae.temperal_downsample", "0 1 1 0");
    return k;
}

/* A generator pass: COND over a text prompt of `n` tokens, DENOISE over `entries` latents of `n`
 * rows each, or DECODE of a 64 x 64 picture. */
struct GenKit {
    std::vector<int32_t> tok, rope, cu, src, seg, seg_h, seg_bidi, seg_cu, seg_start, slot;
    std::vector<int32_t> pair, lane, flags, table, used;
    std::vector<uint32_t> seed;
    std::vector<float> sigma, sigma_next, cfg;
    RadKVGroupBatch kv{};
    RadGenBatch g{};
    RadBatch b{};
};

std::unique_ptr<GenKit> gen_pass(const RadBuilder& bld, int pass, int64_t n, int64_t entries = 1) {
    auto k = std::make_unique<GenKit>();
    const int64_t S = pass == RAD_GEN_PASS_DENOISE ? entries : 1, N = n * S;
    for (int64_t i = 0; i < N; ++i) {
        k->tok.push_back((int32_t)(3 + i % 50));
        k->src.push_back((int32_t)i);
        k->slot.push_back((int32_t)i);
    }
    k->rope.assign((size_t)(3 * N), 0);
    for (int64_t s = 0; s <= S; ++s) k->cu.push_back((int32_t)(s * n));
    k->seg = { 0, (int32_t)n };
    k->seg_h = k->seg;
    k->seg_bidi = { 0 };
    k->seg_cu = { 0, (int32_t)n };
    k->seg_start = { 0 };
    k->sigma.assign((size_t)S, pass == RAD_GEN_PASS_COND ? 0.0f : 0.5f);
    k->sigma_next.assign((size_t)S, 0.25f);
    k->cfg.assign((size_t)S, 1.0f);
    k->pair.assign((size_t)S, -1);
    for (int64_t s = 0; s < S; ++s) k->lane.push_back((int32_t)s);
    k->flags.assign((size_t)S, RAD_GEN_F_FIRST);
    k->seed.assign((size_t)(2 * S), 7u);
    k->table.assign((size_t)(S * 16), 0);
    k->used.assign((size_t)S, (int32_t)n);
    k->kv.group = 1;
    k->kv.slot_mapping = k->slot.data();
    k->kv.block_table = k->table.data();
    k->kv.block_table_pitch = 16;
    k->kv.seqused = k->used.data();
    k->kv.block_size = bld.kv_block;
    k->kv.max_blocks = 16;
    RadGenBatch& g = k->g;
    g.rows = n;
    g.src = k->src.data();
    g.rope = k->rope.data();
    g.n_seg = 1;
    g.seg = k->seg.data();
    g.seg_h = k->seg_h.data();
    g.seg_bidi_h = k->seg_bidi.data();
    g.seg_cu = k->seg_cu.data();
    g.seg_start = k->seg_start.data();
    g.slot_mapping = k->slot.data();
    g.sigma = k->sigma.data();
    g.sigma_next = k->sigma_next.data();
    g.cfg = k->cfg.data();
    g.pair = k->pair.data();
    g.lane = k->lane.data();
    g.lane_dh = k->lane.data();
    g.n_lane = S;
    g.flags = k->flags.data();
    g.seed = k->seed.data();
    g.dec_lane = 0;
    g.dec_height = g.dec_width = 64;
    RadBatch& b = k->b;
    b.gen = pass;
    b.gen_b = &k->g;
    b.n_tok = pass == RAD_GEN_PASS_DECODE ? 16 : N;
    b.n_seq = S;
    b.token_ids = k->tok.data();
    b.rope_pos = k->rope.data();
    b.cu_seqlens = k->cu.data();
    b.n_kv_groups = 1;
    b.kv = &k->kv;
    return k;
}

RadBuildCtx qimg_ctx(int rank, int world, int lossy = 0) {
    RadBuildCtx c = build_ctx(rank, world);
    c.max_tok = 512;
    c.max_seqs = 2;
    c.tp_wire_lossy = lossy;
    c.tp_wire_min_bytes = 64 * 1024;
    return c;
}

}  /* namespace */

/* An image generator, not a language model: no logits, the generator declared with the model's
 * prompt and sizes. One modulation projection is shared by every block; the DiT rotates three
 * sections of adjacent pairs from axes 16, 56, 56; the prefix is cached in a full KV group, read
 * causally by text and both ways by a picture. A Turbo container's fixed schedule names it. */
TEST(qwenimage21_declares_a_generator_with_one_shared_modulation) {
    MetaKV mk = qimg_meta();
    RadBuilder b;
    RadBuildCtx ctx = qimg_ctx(0, 1);
    REQUIRE_EQ(qwenimage21::declare(&b, mk.meta(), &ctx), RAD_OK);
    CHECK_EQ(b.logits, (rad_buf)0);
    CHECK_EQ(b.generator_name, std::string("qwen-image-2.1"));
    CHECK_EQ(b.generator.layout, (int32_t)RAD_GEN_LAYOUT_JOINT_GRID);
    CHECK_EQ(b.generator.latent_channels, 64);
    CHECK_EQ(b.generator.n_sigmas, 0);
    CHECK(b.generator.image_out != 0);
    int mods = 0;
    for (const auto& w : b.weights) mods += has(w.name, "dit.mod.weight");
    CHECK_EQ(mods, 1);
    const rad_buf mod = (rad_buf)buf_named(b, "dit.mod");
    int readers = 0;
    for (const auto& o : b.ops)
        if ((o.op == "ln_mod" || o.op == "gate_add" || o.op == "ln_mod_quant_fp8") &&
            in(o.reads, mod))
            ++readers;
    CHECK(readers >= 2 * 2);          /* both blocks' norms read the one modulation */
    bool dit_rope = false;
    for (const auto& o : b.ops)
        if (pstr(&o, "sections") == "8 28 28") dit_rope = true;
    CHECK(dit_rope);
    /* Per block: the causal and the bidirectional form, and (fp8 linears) the denoising pass's
     * bidirectional form with int8 scores. */
    int causal = 0, bidi = 0, bidi8 = 0;
    for (const auto& o : b.ops)
        if (o.op == "attn_prefix_self")
            (pint(&o, "causal") ? causal : pstr(&o, "qk") == "i8" ? bidi8 : bidi)++;
    CHECK_EQ(causal, 2);
    CHECK_EQ(bidi, 2);
    CHECK_EQ(bidi8, 2);
    REQUIRE_EQ(b.kv_groups.size(), (size_t)1);
    CHECK_EQ((int)b.kv_groups[0].d.kind, (int)RAD_KV_FULL);

    MetaKV turbo = qimg_meta();
    turbo.set("pipeline.sample_sigmas", "1.0 0.9 0.75 0.6 0.45 0.3 0.15 0.05");
    RadBuilder bt;
    REQUIRE_EQ(qwenimage21::declare(&bt, turbo.meta(), &ctx), RAD_OK);
    CHECK_EQ(bt.generator_name, std::string("qwen-image-2.1-turbo"));
    CHECK_EQ(bt.generator.n_sigmas, 8);
    CHECK_EQ(bt.generator.default_steps, 8);
}

/* Every collective follows --tp-wire: exact unless the lossy wire was accepted, and the floor
 * under which a message stays exact is the deployment's. */
/* The DiT's adapter names: one root before any GEMM, and every alias lands on a checkpoint tensor
 * the plugin maps, with the gate half of ComfyUI's `gate_up` on `gate_layer`. */
TEST(qwenimage21_names_its_adapter_keys_onto_mapped_tensors) {
    MetaKV mk = qimg_meta();
    RadBuilder b;
    const RadBuildCtx ctx = qimg_ctx(0, 1);
    REQUIRE_EQ(qwenimage21::declare(&b, mk.meta(), &ctx), RAD_OK);
    REQUIRE_EQ(b.lora_roots.size(), (size_t)1);
    CHECK_EQ(b.lora_roots[0].first, std::string("transformer."));
    CHECK(b.lora_roots[0].second.find("lora_unet_") != std::string::npos);
    std::set<std::string> srcs;
    for (const RecMap& m : b.maps) for (const std::string& x : m.src) srcs.insert(x);
    REQUIRE_EQ(b.lora_aliases.size(), (size_t)2);
    for (const auto& a : b.lora_aliases) {
        std::string to = a.native + a.to;
        const size_t h = to.find('#');
        if (h != std::string::npos) to.replace(h, 1, "0");
        CHECK(srcs.count(to + ".weight"));
    }
    CHECK(b.lora_aliases[0].to.find("gate_layer") != std::string::npos);
    CHECK_EQ(b.lora_aliases[0].from_lo, (int64_t)0);
    CHECK_EQ(b.lora_aliases[1].from_lo, b.lora_aliases[0].from_hi);
}

TEST(qwenimage21_collectives_follow_the_tp_wire) {
    MetaKV mk = qimg_meta();
    for (int lossy : { 0, 1 }) {
        RadBuilder b;
        RadBuildCtx ctx = qimg_ctx(0, 2, lossy);
        REQUIRE_EQ(qwenimage21::declare(&b, mk.meta(), &ctx), RAD_OK);
        int n = 0;
        for (const auto& o : b.ops) {
            if (o.op != "all_reduce") continue;
            ++n;
            CHECK_EQ(pint(&o, "exact"), lossy ? 0 : 1);
            CHECK_EQ(pint(&o, "min_bytes"), 64 * 1024);
        }
        CHECK(n >= 2 * 2 + 2 * 2);      /* two a layer in each network */
    }
}

/* The three passes the core drives (a text prompt's conditioning, denoising one image or two at
 * once, decoding one) lint clean at one and two ranks, the split all-reduces included. */
TEST(qwenimage21_generator_passes_lint_clean) {
    MetaKV mk = qimg_meta();
    for (int world : { 1, 2 })
        for (int rank = 0; rank < world; ++rank) {
            RadBuilder b;
            RadBuildCtx ctx = qimg_ctx(rank, world);
            REQUIRE_EQ(qwenimage21::declare(&b, mk.meta(), &ctx), RAD_OK);
            for (const auto& k : { gen_pass(b, RAD_GEN_PASS_COND, 12),
                                   gen_pass(b, RAD_GEN_PASS_DENOISE, 16),
                                   gen_pass(b, RAD_GEN_PASS_DENOISE, 16, 2),
                                   gen_pass(b, RAD_GEN_PASS_DECODE, 0) }) {
                RadCtx c{ .b = &b, .batch = &k->b, .rank = rank, .world = world };
                qwenimage21::step(&c, &k->b);
                CHECK(c.step_fail.empty());
                CHECK(!c.issues.empty());
                CHECK_EQ(c.lane, 0);
                CHECK_LINT(b, &c);
            }
            /* A token step is not a generator pass. */
            const auto tok = kit(b, { 1 }, {});
            RadCtx c{ .b = &b, .batch = &tok->b, .rank = rank, .world = world };
            qwenimage21::step(&c, &tok->b);
            CHECK(!c.step_fail.empty());
        }
}

/* ==================================================================== anima */

namespace {

/* Anima's text encoder (Qwen3-0.6B-Base) as the container's config states it; the DiT, adapter
 * and VAE are the plugin's own constants. */
MetaKV anima_meta(const char* variant) {
    RadModelMeta m{};
    m.arch_id = "anima"; m.name = "test-anima"; m.quant = "";
    m.n_layers = 28; m.n_embd = 1024; m.n_head = 16; m.n_head_kv = 8; m.head_dim = 128;
    m.n_ff = 3072; m.n_vocab = 151936; m.n_ctx_train = 32768;
    m.rms_eps = 1e-6f; m.rope_theta = 1e6f; m.rope_scale = 1.0f;
    MetaKV k(m);
    k.set("num_hidden_layers", "28").set("hidden_size", "1024").set("anima.variant", variant);
    return k;
}

RadBuildCtx anima_ctx() {
    RadBuildCtx c = build_ctx(0, 1);
    c.max_tok = 2 * (4096 + 512);
    c.max_seqs = 4;
    return c;
}

/* A JOINT_STEP pass as the driver lays one out for Anima: COND over a prompt of `nq` Qwen3 tokens
 * (padded to 512) and `nt` T5 ids, DENOISE over `entries` entries of 512 context rows and `ni`
 * image rows each, or DECODE of a 64 x 64 picture. */
struct AnimaKit {
    std::vector<int32_t> tok, pos, cu, src, lane, flags, pair, aux, aux_cu, valid_cu;
    std::vector<int32_t> img_cu, img_rows, mode_cu, mode_rows, mode_src, mode_ccu;
    std::vector<int64_t> n_mode;
    std::vector<uint32_t> seed;
    std::vector<float> sigma, sigma_next, cfg, rope_f, mode_rope_f;
    RadGenBatch g{};
    RadBatch b{};
};

std::unique_ptr<AnimaKit> anima_pass(int pass, int64_t nq = 12, int64_t nt = 9, int64_t ni = 16,
                                     int64_t entries = 1) {
    auto k = std::make_unique<AnimaKit>();
    RadGenBatch& g = k->g;
    RadBatch& b = k->b;
    b.gen = pass;
    b.gen_b = &k->g;
    if (pass == RAD_GEN_PASS_COND) {
        for (int64_t i = 0; i < 512; ++i) {
            k->tok.push_back(i < nq ? (int32_t)(100 + i) : 151643);
            k->pos.push_back(i < nq ? (int32_t)i : 1);
        }
        for (int64_t i = 0; i < nt; ++i) k->aux.push_back((int32_t)(3 + i));
        k->aux_cu = { 0, (int32_t)nt };
        k->valid_cu = { 0, (int32_t)nq };
        k->cu = { 0, 512 };
        k->lane = { 0, 1 };
        k->sigma = { 0.0f };
        b.n_tok = 512;
        b.n_seq = 1;
        b.token_ids = k->tok.data();
        b.positions = k->pos.data();
        b.cu_seqlens = k->cu.data();
        g.rows = 512;
        g.n_pad = (int32_t)(512 - nq);
        g.valid_cu = k->valid_cu.data();
        g.n_lane = 2;
        g.lane = k->lane.data();
        g.lane_h = k->lane.data();
        g.branch = 1;
        g.sigma = k->sigma.data();
        g.n_aux = nt;
        g.aux_ids = k->aux.data();
        g.aux_cu = k->aux_cu.data();
        return k;
    }
    if (pass == RAD_GEN_PASS_DECODE) {
        k->cu = { 0, 16 };
        b.n_tok = 16;
        b.n_seq = 1;
        b.cu_seqlens = k->cu.data();
        g.dec_lane = 1;
        g.dec_height = g.dec_width = 64;
        return k;
    }
    const int64_t S = entries, N = S * (512 + ni);
    k->cu.push_back(0);
    k->img_cu.push_back(0);
    for (int64_t s = 0; s < S; ++s) {
        k->mode_cu.push_back((int32_t)(s * (512 + ni)));
        k->mode_cu.push_back((int32_t)(s * (512 + ni) + 512));
        k->mode_cu.push_back((int32_t)(s * (512 + ni) + 512));
        for (int64_t r = 0; r < 512; ++r) k->src.push_back((int32_t)(s * 512 + r));
        for (int64_t r = 0; r < ni; ++r) {
            k->src.push_back((int32_t)(-1 - (s * ni + r)));
            k->img_rows.push_back((int32_t)(s * (512 + ni) + 512 + r));
        }
        k->cu.push_back((int32_t)((s + 1) * (512 + ni)));
        k->img_cu.push_back((int32_t)((s + 1) * ni));
        k->lane.push_back((int32_t)(s / 2));
        k->pair.push_back(S > 1 ? (s % 2 ? -2 : (int32_t)(s + 1)) : -1);
    }
    k->mode_cu.push_back((int32_t)N);
    for (int64_t s = 0; s < S; ++s)
        for (int64_t r = 0; r < 512; ++r) {
            k->mode_rows.push_back((int32_t)(s * (512 + ni) + r));
            k->mode_src.push_back((int32_t)(s * 512 + r));
        }
    for (int64_t s = 0; s < S; ++s)
        for (int64_t r = 0; r < ni; ++r) {
            k->mode_rows.push_back((int32_t)(s * (512 + ni) + 512 + r));
            k->mode_src.push_back((int32_t)(-1 - (s * ni + r)));
        }
    k->n_mode = { 512 * S, 0, ni * S };
    for (int m = 0; m < 3; ++m)
        for (int64_t s = 0; s <= S; ++s)
            k->mode_ccu.push_back((int32_t)(s * (m == 0 ? 512 : m == 1 ? 0 : ni)));
    k->rope_f.assign((size_t)(4 * N), 0.0f);
    k->mode_rope_f.assign((size_t)(4 * N), 0.0f);
    k->tok.assign((size_t)N, 0);
    k->pos.assign((size_t)N, 0);
    k->sigma.assign((size_t)S, 0.75f);
    k->sigma_next.assign((size_t)S, 0.5f);
    k->cfg.assign((size_t)S, 4.0f);
    k->flags.assign((size_t)S, RAD_GEN_F_FIRST);
    k->seed.assign((size_t)(2 * S), 7u);
    b.n_tok = N;
    b.n_seq = S;
    b.token_ids = k->tok.data();
    b.positions = k->pos.data();
    b.cu_seqlens = k->cu.data();
    g.src = k->src.data();
    g.n_img = ni * S;
    g.img_cu = k->img_cu.data();
    g.img_rows = k->img_rows.data();
    g.mode_cu = k->mode_cu.data();
    g.rope_f = k->rope_f.data();
    g.mode_rows = k->mode_rows.data();
    g.mode_src = k->mode_src.data();
    g.mode_ccu = k->mode_ccu.data();
    g.n_mode_h = k->n_mode.data();
    g.mode_rope_f = k->mode_rope_f.data();
    g.sigma = k->sigma.data();
    g.sigma_next = k->sigma_next.data();
    g.cfg = k->cfg.data();
    g.pair = k->pair.data();
    g.lane = k->lane.data();
    g.lane_dh = k->lane.data();
    g.flags = k->flags.data();
    g.seed = k->seed.data();
    return k;
}

/* The linears a LoRA for Anima names: every DiT block's attention, MLP and modulation linears
 * and the text encoder's. */
bool anima_lora_target(const std::string& w) {
    for (const char* t : { "attn_qkv", "attn_output", "cross_q", "cross_k", "cross_v",
                           "cross_output", "mlp_layer1", "mlp_layer2", ".mod_", "ffn_gate_up",
                           "ffn_down" })
        if (has(w, t) && !has(w, ".scale")) return true;
    return false;
}

}  /* namespace */

/* A JOINT_STEP generator that reads a second tokenizer, pads an empty prompt to one token and
 * samples on ComfyUI's simple schedule; the variant sets its defaults and the DiT keys' prefix is
 * the checkpoint's, `model.diffusion_model.` here and `net.` for Base. */
TEST(anima_declares_a_two_tokenizer_generator_under_the_checkpoints_prefix) {
    const RadEncoding plain = rad_enc_plain(RAD_BF16);
    RadBuildCtx ctx = anima_ctx();
    MetaKV mk = anima_meta("aesthetic");
    RadBuilder b;
    b.encs = { { "dit.t_norm.mdm", plain }, { "dit.blk.0.attn_qkv", plain } };
    REQUIRE_EQ(anima::declare(&b, mk.meta(), &ctx), RAD_OK);
    CHECK_EQ(b.logits, (rad_buf)0);
    CHECK_EQ(b.generator_name, std::string("anima-aesthetic"));
    const RadGeneratorDecl& d = b.generator;
    CHECK_EQ(d.layout, (int32_t)RAD_GEN_LAYOUT_JOINT_STEP);
    CHECK_EQ(d.aux_tokens, 1);
    CHECK_EQ(d.aux_max_tokens, (int64_t)512);
    CHECK_EQ(d.min_tokens, 1);
    CHECK_EQ(d.pad_multiple, 512);
    CHECK_EQ(d.cond_rows, (int64_t)512);
    CHECK_EQ(d.sigma_grid, 1000);
    CHECK_EQ(d.shift, 3.0);
    CHECK_EQ(d.dyn_shift, 0);
    CHECK_EQ(d.cfg_original, 0);
    CHECK_EQ(d.default_steps, (int64_t)30);
    CHECK_EQ(d.default_cfg, 4.0);
    CHECK_EQ(d.latent_channels, (int64_t)64);
    CHECK(b.kv_groups.empty());
    const RecMap* q = find_map(b, "dit.blk.27.attn_qkv.weight");
    REQUIRE(q != nullptr);
    REQUIRE_EQ(q->src.size(), (size_t)3);
    CHECK_EQ(q->src[0], std::string("model.diffusion_model.blocks.27.self_attn.q_proj.weight"));
    const RecMap* te = find_map(b, "te.blk.3.ffn_gate_up.weight");
    REQUIRE(te != nullptr);
    CHECK_EQ(te->src[1], std::string("model.layers.3.mlp.up_proj.weight"));
    /* The patch embedding over its first 64 columns, the final linear's rows in eight pieces. */
    const RecMap* xe = find_map(b, "dit.x_embed.weight");
    REQUIRE(xe != nullptr);
    CHECK_EQ(xe->mode, (int)RAD_MAP_COLS);
    int final_maps = 0;
    for (const auto& m : b.maps)
        if (m.declared == "dit.final.weight") { ++final_maps; CHECK_EQ(m.mode, (int)RAD_MAP_ROWS); }
    CHECK_EQ(final_maps, 8);
    /* The DiT's rotary: 22, 21 and 21 pairs, NeoX, over (frame, row, column). */
    int axial = 0;
    for (const auto& o : b.ops)
        if (o.op == "qk_norm_rope" && pstr(&o, "mode") == "axial") {
            CHECK_EQ(pstr(&o, "sections"), std::string("22 21 21"));
            ++axial;
        }
    CHECK_EQ(axial, 28);

    MetaKV turbo = anima_meta("turbo");
    RadBuilder bt;
    bt.encs = { { "dit.t_norm.mdm", plain } };
    REQUIRE_EQ(anima::declare(&bt, turbo.meta(), &ctx), RAD_OK);
    CHECK_EQ(bt.generator_name, std::string("anima-turbo"));
    CHECK_EQ(bt.generator.default_steps, (int64_t)10);
    CHECK_EQ(bt.generator.default_cfg, 1.0);

    MetaKV base = anima_meta("base");
    RadBuilder bb;
    bb.encs = { { "dit.t_norm.net", plain } };
    REQUIRE_EQ(anima::declare(&bb, base.meta(), &ctx), RAD_OK);
    const RecMap* nq = find_map(bb, "dit.blk.0.mlp_layer1.weight");
    REQUIRE(nq != nullptr);
    CHECK_EQ(nq->src[0], std::string("net.blocks.0.mlp.layer1.weight"));

    /* Neither spelling, or an unknown variant, is refused. */
    RadBuilder none;
    CHECK(anima::declare(&none, mk.meta(), &ctx) < 0);
    MetaKV odd = anima_meta("deluxe");
    RadBuilder bo;
    bo.encs = { { "dit.t_norm.mdm", plain } };
    CHECK(anima::declare(&bo, odd.meta(), &ctx) < 0);
}

/* Every linear a LoRA for Anima names is read by a plain GEMM a runtime LoRA can follow: gemm_nt
 * in a bf16 container, gemm_nt_q without rotated parts in a block-fp8 one, its activation a
 * separate op. */
TEST(anima_lora_targets_are_plain_gemms) {
    const RadEncoding plain = rad_enc_plain(RAD_BF16);
    const auto fp8 = rad_enc_affine(RAD_F8E4M3, RAD_BF16, 128, 128);
    RadBuildCtx ctx = anima_ctx();
    MetaKV mk = anima_meta("base");
    for (bool q : { false, true }) {
        RadBuilder b;
        b.encs = { { "dit.t_norm.net", plain } };
        if (!q) b.encs.push_back({ "dit.blk.0.attn_qkv", plain });
        if (q)
            for (const char* t : { "attn_qkv", "attn_output", "cross_q", "cross_k", "cross_v",
                                   "cross_output", "mlp_layer1", "mlp_layer2", "ffn_gate_up",
                                   "ffn_down" })
                b.encs.push_back({ t, fp8 });
        REQUIRE_EQ(anima::declare(&b, mk.meta(), &ctx), RAD_OK);
        int targets = 0;
        for (const auto& o : b.ops)
            for (rad_weight w : o.w) {
                const std::string& n = b.weights[w - 1].name;
                if (!anima_lora_target(n)) continue;
                ++targets;
                const bool ok = o.op == "gemm_nt" || (q && o.op == "gemm_nt_q" &&
                                                      pint(&o, "pb1") <= 0 && pint(&o, "pb2") <= 0);
                if (!ok) fprintf(stderr, "    '%s' read by %s\n", n.c_str(), o.op.c_str());
                CHECK(ok);
                CHECK(o.op != "gemm_nt_bias");
            }
        /* 28 blocks of 8 linears (two views a block-fp8 one) and 6 modulation linears; 28 text
         * encoder layers of 4. */
        CHECK(targets >= 28 * (8 + 6) + 28 * 4);
    }
}

/* The three passes the core drives (a conditioning with its T5 ids, denoising one image or a
 * guided pair, decoding one) lint clean in a bf16 and a block-fp8 container. */
TEST(anima_generator_passes_lint_clean) {
    const RadEncoding plain = rad_enc_plain(RAD_BF16);
    const auto fp8 = rad_enc_affine(RAD_F8E4M3, RAD_BF16, 128, 128);
    RadBuildCtx ctx = anima_ctx();
    MetaKV mk = anima_meta("aesthetic");
    for (bool q : { false, true }) {
        RadBuilder b;
        b.encs = { { "dit.t_norm.mdm", plain } };
        if (!q) b.encs.push_back({ "dit.blk.0.attn_qkv", plain });
        if (q) b.encs.push_back({ "attn_qkv", fp8 }), b.encs.push_back({ "attn_output", fp8 }),
               b.encs.push_back({ "cross_", fp8 }), b.encs.push_back({ "mlp_layer", fp8 }),
               b.encs.push_back({ "ffn_", fp8 });
        REQUIRE_EQ(anima::declare(&b, mk.meta(), &ctx), RAD_OK);
        for (const auto& k : { anima_pass(RAD_GEN_PASS_COND, 12, 9),
                               anima_pass(RAD_GEN_PASS_COND, 3, 40),
                               anima_pass(RAD_GEN_PASS_DENOISE, 12, 9, 16, 1),
                               anima_pass(RAD_GEN_PASS_DENOISE, 12, 9, 16, 2),
                               anima_pass(RAD_GEN_PASS_DECODE) }) {
            RadCtx c{ .b = &b, .batch = &k->b, .rank = 0, .world = 1 };
            anima::step(&c, &k->b);
            CHECK(c.step_fail.empty());
            if (!c.step_fail.empty()) fprintf(stderr, "    %s\n", c.step_fail.c_str());
            CHECK(!c.issues.empty());
            CHECK_LINT(b, &c);
        }
        const auto tok = kit(b, { 1 }, {});
        RadCtx c{ .b = &b, .batch = &tok->b, .rank = 0, .world = 1 };
        anima::step(&c, &tok->b);
        CHECK(!c.step_fail.empty());
    }
}

/* ======================================================== the conventional vocabulary */

namespace {

/* libref's vocabulary: every op its schemas name. A CPU-only engine, or a new hardware library
 * that implements only what libref does, declares exactly these (libavx's are a subset). Empty
 * when libref.so is not under $RADIANCE_HOME/kernels (ctest sets it to the build's plugin home). */
const std::set<std::string>& libref_vocab() {
    static std::set<std::string> v;
    static bool tried = false;
    if (tried) return v;
    tried = true;
    const char* home = std::getenv("RADIANCE_HOME");
    if (!home) return v;
    const std::string path = std::string(home) + "/kernels/libref.so";
    void* h = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!h) {
        fprintf(stderr, "    cannot load %s: %s\n", path.c_str(), dlerror());
        return v;
    }
    auto count = (int (*)(void))dlsym(h, "rad_kernel_schema_count");
    auto at = (const RadOpSchema* (*)(int))dlsym(h, "rad_kernel_schema_at");
    if (count && at)
        for (int i = 0; i < count(); ++i)
            if (const RadOpSchema* s = at(i); s && s->op) v.insert(s->op);
    return v;
}

/* Nomic BERT declares only ops libref serves, so a CPU-only engine can start it. */
TEST(nomicbert_declares_on_librefs_vocabulary) {
    const std::set<std::string>& vocab = libref_vocab();
    if (vocab.empty()) {
        fprintf(stderr, "    SKIP: libref.so not found under $RADIANCE_HOME/kernels\n");
        return;
    }
    MetaKV mk = nb_meta();
    RadBuilder b;
    b.vocab = &vocab;
    RadBuildCtx ctx = build_ctx();
    REQUIRE_EQ(stderr_of_rc([&] { return nomicbert::declare(&b, mk.meta(), &ctx); }), RAD_OK);
    for (const auto& op : b.asked_undeclared)
        fprintf(stderr, "    nomicbert asks for '%s'\n", op.c_str());
    CHECK(b.asked_undeclared.empty());
}

/* One architecture and configuration. `pinned` lists the device-only ops it may still ask for on
 * libref's vocabulary: an upper bound that may only shrink. An op libref gains drops out of the
 * expectation by itself; one the plugin stops asking for must be removed here. */
struct ArchCase {
    std::string name;
    std::function<int(RadBuilder*)> declare;
    StepFn step = nullptr;
    int max_spec = 0;
    std::vector<std::string> pinned;
    /* The declared graph's fingerprint with every op declared (graph_hash). */
    uint64_t graph = 0;
};

/* Every architecture in the tree, at the fixtures above. */
struct ArchCases {
    MetaKV q35 = q35fp8_meta(), q35df = with_dflash2(q35fp8_meta()), q35moe = q35moe_meta();
    MetaKV q35w8df = with_dflash2(q35w8a8_meta());
    MetaKV lla = with_dspark(llama_meta()), eg2 = eg2_meta(), qimg = qimg_meta();
    MetaKV q4s = q4_small();
    RadModelMeta q35b = qwen35_meta(), q4 = *q4s.meta(), lfm = lfm2_meta();
    RadModelMeta g4 = gemma4_meta(), g4m = gemma4_moe_meta(), g4df = gemma4_moe_meta();
    std::vector<const char*> g4dk = g4df_keys(), g4dv = g4df_vals();
    RadEncoding w4{}, w4g{}, fp8{};
    std::vector<ArchCase> list;

    ArchCases() {
        g4df.n_kv = (int)g4dk.size(); g4df.kv_key = g4dk.data(); g4df.kv_val = g4dv.data();
        w4 = rad_enc_affine(RAD_I4, RAD_BF16, 1, 128);
        rad_enc_copy_str(w4.transform, "fwht128");
        w4g = rad_enc_affine(RAD_I4, RAD_F16, 1, 128);
        fp8 = rad_enc_affine(RAD_F8E4M3, RAD_BF16, 128, 128);
        auto sc = [](int world, int max_spec) { return spec_ctx(0, world, max_spec); };
        auto g4w4 = [this](RadBuilder* b) {
            b->encs = { { "attn_q.", w4g }, { "attn_k.", w4g }, { "attn_v.", w4g },
                        { "attn_o.", w4g }, { "ffn_gate_up.", w4g }, { "ffn_down.", w4g } };
        };
        /* The same with q, k and v as one linear, as a recipe naming attn_qkv converts it. */
        auto g4qkv = [this](RadBuilder* b) {
            b->encs = { { "attn_qkv.", w4g }, { "attn_o.", w4g }, { "ffn_gate_up.", w4g },
                        { "ffn_down.", w4g } };
        };
        /* The ops libref lacks that each still asks for, both two-rank fusions with no chain:
         * qwen35_fp8's all-reduce norm (layer_fold assumes it at two ranks) and Flash-Next's
         * all-reduce into the wide stream. */
        auto add = [&](const char* name, std::function<int(RadBuilder*)> d, StepFn step,
                       int max_spec, std::vector<std::string> pinned, uint64_t graph) {
            list.push_back({ name, std::move(d), step, max_spec, std::move(pinned), graph });
        };
        add("qwen35_bf16", [this, sc](RadBuilder* b) {
                auto c = sc(1, 0); return qwen35_bf16::declare(b, &q35b, &c); },
            qwen35_bf16::step, 0, {}, 0xf82117051023e608ull);
        add("qwen35_fp8 + MTP", [this, sc](RadBuilder* b) {
                auto c = sc(1, 3); return qwen35_fp8::declare(b, q35.meta(), &c); },
            qwen35_fp8::step, 3, {}, 0x958b83102809266bull);
        add("qwen35_fp8 + MTP, two ranks", [this, sc](RadBuilder* b) {
                auto c = sc(2, 3); return qwen35_fp8::declare(b, q35.meta(), &c); },
            nullptr, 3, { "ar_rmsnorm_quant_fp8" }, 0x91408682a38a1754ull);
        add("qwen35_fp8 + DFlash2", [this, sc](RadBuilder* b) {
                auto c = sc(1, 7); return qwen35_fp8::declare(b, q35df.meta(), &c); },
            qwen35_fp8::step, 7, {}, 0x60d33ded99aa451eull);
        add("qwen35_w8a8 + DFlash2", [this, sc](RadBuilder* b) {
                auto c = sc(1, 7); return w8a8_declare(b, q35w8df.meta(), &c); },
            qwen35_w8a8::step, 7, {}, 0x570d3bc8fc15f701ull);
        add("qwen35_w8a8 + DFlash2, two ranks", [this, sc](RadBuilder* b) {
                auto c = sc(2, 7); return w8a8_declare(b, q35w8df.meta(), &c); },
            nullptr, 7, { "ar_rmsnorm_quant_fp8" }, 0x6c5267846652829full);
        add("qwen35moe_fp8 + MTP", [this, sc](RadBuilder* b) {
                auto c = sc(1, 3); return qwen35moe_fp8::declare(b, q35moe.meta(), &c); },
            qwen35moe_fp8::step, 3, {}, 0x325d0299495a0dd8ull);
        add("qwen4exp_fp8", [this](RadBuilder* b) {
                auto c = q4_ctx(0, 1); return qwen4exp_fp8::declare(b, &q4, &c); },
            qwen4exp_fp8::step, 3, {}, 0x9454e9dff6db286bull);
        add("qwen4exp_fp8, two ranks", [this](RadBuilder* b) {
                auto c = q4_ctx(0, 2); return qwen4exp_fp8::declare(b, &q4, &c); },
            nullptr, 3, { "ar_hc_write" }, 0xdb9da55c4fee69abull);
        add("qwen4exp_fp8, four-bit experts", [this](RadBuilder* b) {
                b->encs = { { "ffn_gate_up_exps", w4 }, { "ffn_down_exps", w4 } };
                auto c = q4_ctx(0, 1); return qwen4exp_fp8::declare(b, &q4, &c); },
            qwen4exp_fp8::step, 3, {}, 0x0ae8abfcf9200c50ull);
        /* The cache dtype stated rather than left to the plugin's default. The streamed store and
         * the prologue that folds it are declared only where the vocabulary has them, and both are
         * written at the KV group's dtype -- bf16 being the copy-only one, and it is what
         * every case above already gets from the default, the "fp8" in this architecture's name
         * being its trunk's quantisation rather than its cache. Naming it here makes that coverage
         * visible; the fingerprint below is therefore `qwen4exp_fp8`'s exact value, since the two
         * declare one graph, and the test after this table says by name what that graph holds. */
        add("qwen4exp_fp8, bf16 KV", [this](RadBuilder* b) {
                auto c = q4_ctx(0, 1);
                c.kv_dtype = RAD_BF16;
                return qwen4exp_fp8::declare(b, &q4, &c); },
            qwen4exp_fp8::step, 3, {}, 0x9454e9dff6db286bull);
        add("llama_fp8 + DSpark", [this](RadBuilder* b) {
                auto c = dspark_ctx(0, 1); return llama_fp8::declare(b, lla.meta(), &c); },
            llama_fp8::step, 7, {}, 0xdcf36a1d31aba73cull);
        add("lfm2_bf16", [this, sc](RadBuilder* b) {
                auto c = sc(1, 0); return lfm2_bf16::declare(b, &lfm, &c); },
            lfm2_bf16::step, 0, {}, 0x6d2adffaff3831f8ull);
        add("gemma4_bf16", [this, sc](RadBuilder* b) {
                auto c = sc(1, 0); return gemma4_bf16::declare(b, &g4, &c); },
            gemma4_bf16::step, 0, {}, 0x2ba2f4943031468full);
        add("gemma4_bf16, w4a8", [this, sc, g4w4](RadBuilder* b) {
                g4w4(b); auto c = sc(1, 0); return gemma4_bf16::declare(b, &g4, &c); },
            gemma4_bf16::step, 0, {}, 0x2e4c6e3235dd3802ull);
        add("gemma4_bf16, w4a8, two ranks", [this, sc, g4w4](RadBuilder* b) {
                g4w4(b); auto c = sc(2, 0); return gemma4_bf16::declare(b, &g4, &c); },
            nullptr, 0, {}, 0x3a160b13b3a80d4eull);
        add("gemma4_bf16, w4a8, fused qkv", [this, sc, g4qkv](RadBuilder* b) {
                g4qkv(b); auto c = sc(1, 0); return gemma4_bf16::declare(b, &g4, &c); },
            gemma4_bf16::step, 0, {}, 0x3913aca59733d0e2ull);
        add("gemma4_bf16, w4a8, fused qkv, two ranks", [this, sc, g4qkv](RadBuilder* b) {
                g4qkv(b); auto c = sc(2, 0); return gemma4_bf16::declare(b, &g4, &c); },
            nullptr, 0, {}, 0x7be4844610b039d8ull);
        add("gemma4", [this, sc](RadBuilder* b) {
                auto c = sc(1, 0); return gemma4::declare(b, &g4m, &c); },
            gemma4::step, 0, {}, 0x0f227f5853b6488cull);
        add("gemma4, fp8 experts", [this, sc](RadBuilder* b) {
                b->encs = { { "ffn_gate_up_exps", fp8 } };
                auto c = sc(1, 0); return gemma4::declare(b, &g4m, &c); },
            gemma4::step, 0, {}, 0x532d06c46f2e7488ull);
        add("gemma4 + DFlash", [this, sc](RadBuilder* b) {
                auto c = sc(1, 15); return gemma4::declare(b, &g4df, &c); },
            gemma4::step, 15, {}, 0x37bffcc9bd749b88ull);
        add("embgemma2", [this](RadBuilder* b) {
                auto c = eg2_ctx(); return embgemma2::declare(b, eg2.meta(), &c); },
            embgemma2::step, 0, {}, 0xac72c705bc97d2b3ull);
        add("qwenimage21", [this](RadBuilder* b) {
                auto c = qimg_ctx(0, 1); return qwenimage21::declare(b, qimg.meta(), &c); },
            nullptr, 0, {}, 0xd7990ce44671b171ull);
    }
};

ArchCases& arch_cases() {
    static ArchCases c;
    return c;
}

/* The engine steps a model runs: decode, a prefill chunk, a mixed step, and with a drafter a
 * verify followed by its passes, each run on its own contexts. */
std::vector<std::vector<std::unique_ptr<RadCtx>>> model_steps(RadBuilder& b, StepFn step,
                                                               int max_spec) {
    std::vector<std::vector<std::unique_ptr<RadCtx>>> out;
    for (const auto& k : { kit(b, { 1, 1, 1 }, {}), kit(b, {}, { 24 }), kit(b, { 1 }, { 6 }) })
        out.push_back(run_passes(b, step, { k.get() }));
    if (b.drafter.kind == RAD_DRAFT_NONE) return out;
    const auto ver = kit(b, std::vector<int>(3, 1 + max_spec), {});
    std::vector<std::unique_ptr<Kit>> ps;
    if (b.drafter.kind == RAD_DRAFT_SERIAL) {
        ps.push_back(history_pass(b, *ver));
        for (int r = 2; r <= b.drafter.depth; ++r) ps.push_back(round_pass(b, 3, r));
    } else {
        ps.push_back(context_pass(b, *ver));
        ps.push_back(query_pass(b, 3, b.drafter.block, b.drafter.proposal_pitch));
    }
    std::vector<const Kit*> all = { ver.get() };
    for (const auto& p : ps) all.push_back(p.get());
    out.push_back(run_passes(b, step, all));
    return out;
}

std::string joined(const std::set<std::string>& s) {
    std::string r;
    for (const auto& x : s) r += (r.empty() ? "" : " ") + x;
    return r.empty() ? std::string("(none)") : r;
}

}  /* namespace */

/* For every architecture, declaring with only libref's vocabulary either asks for nothing else and
 * then issues only libref's ops (a CPU-only engine serves it), or asks for exactly the pinned
 * device-only ops libref lacks. A new fused op declared without a chain, or a block that starts
 * calling a device-only op, fails here rather than at a CPU-only engine's startup, where a
 * request for an op no library declares stops the declare. */
TEST(each_architecture_declares_on_librefs_vocabulary_or_names_its_device_only_ops) {
    const std::set<std::string>& vocab = libref_vocab();
    if (vocab.empty()) {
        fprintf(stderr, "    SKIP: libref.so not found under $RADIANCE_HOME/kernels\n");
        return;
    }
    for (const ArchCase& ac : arch_cases().list) {
        RadBuilder b;
        b.vocab = &vocab;
        const int rc = stderr_of_rc([&] { return ac.declare(&b); });
        const std::set<std::string> asked(b.asked_undeclared.begin(), b.asked_undeclared.end());
        std::set<std::string> want;
        for (const auto& op : ac.pinned) {
            if (vocab.count(op))
                fprintf(stderr, "    note: %s: libref now declares '%s'; drop it from the pin\n",
                        ac.name.c_str(), op.c_str());
            else
                want.insert(op);
        }
        if (asked != want)
            fprintf(stderr, "    %s asks for: %s\n    pinned: %s\n", ac.name.c_str(),
                    joined(asked).c_str(), joined(want).c_str());
        CHECK(asked == want);
        if (!asked.empty()) continue;
        CHECK_EQ(rc, RAD_OK);
        if (rc != RAD_OK || !ac.step) continue;
        for (const auto& v : model_steps(b, ac.step, ac.max_spec)) {
            CHECK_PASSES(b, v);
            for (const auto& c : v)
                for (const auto& op : issued_ops(b, *c))
                    if (!vocab.count(op)) {
                        fprintf(stderr, "    %s issues '%s'\n", ac.name.c_str(), op.c_str());
                        CHECK(vocab.count(op));
                    }
        }
    }
}

/* With every op declared, as an engine with libr4d sees it, each architecture declares its pinned
 * graph: the conventional-vocabulary fallbacks are taken only where a fused op is not declared or
 * does not resolve, so they leave these values alone. A snapshot (the fingerprint of the recorded
 * declare), since nothing independent describes a whole graph. */
TEST(with_every_op_declared_each_architecture_declares_its_unchanged_graph) {
    for (const ArchCase& ac : arch_cases().list) {
        RadBuilder b;
        const int rc = stderr_of_rc([&] { return ac.declare(&b); });
        CHECK_EQ(rc, RAD_OK);
        const uint64_t h = graph_hash(b);
        if (h != ac.graph)
            fprintf(stderr, "    %s: graph 0x%016llx, pinned 0x%016llx\n", ac.name.c_str(),
                    (unsigned long long)h, (unsigned long long)ac.graph);
        CHECK_EQ(h, ac.graph);
    }
}

/* What the bf16 KV pin above is worth: a fingerprint that moves says nothing about which ops it
 * covered. The full-attention group must be bf16, and every layer that declares its cache store
 * must have both forms at that dtype -- the streamed store and the prologue that folds it in, which
 * is the one bf16 issues. With the store's row gone from the vocabulary the bf16
 * declare loses both and the hash above moves; this names them, so a bf16 streamed path that
 * silently disappears fails as itself rather than as a number. */
TEST(the_bf16_kv_qwen4exp_graph_declares_the_streamed_store_and_its_fold) {
    const ArchCase* ac = nullptr;
    for (const ArchCase& c : arch_cases().list)
        if (c.name == "qwen4exp_fp8, bf16 KV") ac = &c;
    REQUIRE(ac != nullptr);
    RadBuilder b;
    REQUIRE_EQ(ac->declare(&b), RAD_OK);
    int group = 0, store = 0, folded = 0, hosted = 0;
    for (const auto& g : b.kv_groups)
        if (g.name.find("kv_attn") != std::string::npos) {
            CHECK_EQ((int)g.d.dtype, (int)RAD_BF16);
            ++group;
        }
    for (const auto& o : b.ops) {
        const bool stream = o.op == "kv_store_streamed";
        const bool fold   = o.op == "qk_norm_rope_gate_kv_store_streamed";
        if (o.op == "kv_store") ++hosted;
        if (!stream && !fold) continue;
        for (const auto& p : o.p)
            if (p.key == "kv_dtype") CHECK_EQ(p.sval, std::string("bf16"));
        ++(stream ? store : folded);
    }
    CHECK_EQ(group, 1);
    CHECK_EQ(hosted, 3);              /* two full-attention layers and the MTP head's */
    CHECK_EQ(store, hosted);          /* each one's store has a streamed form ... */
    CHECK_EQ(folded, store);          /* ... and a folded form beside it */
}

/* Where gate_quant_fp8 is not declared, or declared and not resolved, the fp8 gated attention runs
 * the chain it fuses: the per-head sigmoid into a gate buffer of the layer's own, the multiply
 * into the attention output, and quant_act_fp8 into the codes the output projection reads, the
 * three buffers the fused op writes. */
TEST(the_fp8_output_gate_runs_its_chain_where_gate_quant_fp8_is_not_served) {
    MetaKV mk = q35fp8_meta();
    for (int how = 0; how < 2; ++how) {
        RadBuilder b;
        if (how == 0) b.undeclared.insert("gate_quant_fp8");
        else          b.refuse.insert("gate_quant_fp8");
        RadBuildCtx ctx = build_ctx();
        REQUIRE_EQ(qwen35_fp8::declare(&b, mk.meta(), &ctx), RAD_OK);
        CHECK_EQ(count_resolved(b, "gate_quant_fp8"), 0);
        CHECK_EQ(count_op(b, "sigmoid"), 2);
        CHECK_EQ(count_op(b, "mul"), 2);
        const rad_buf ax = (rad_buf)buf_named(b, "attn_out");
        const rad_buf aq = (rad_buf)buf_named(b, "attn_out.q");
        const rad_buf as = (rad_buf)buf_named(b, "attn_out.s");
        REQUIRE(ax && aq && as);
        CHECK(find_b(b, "blk.3.attn_gate") != nullptr);
        CHECK(find_b(b, "blk.7.attn_gate") != nullptr);
        const auto k = kit(b, { 1, 1 }, {});
        const auto v = run_passes(b, qwen35_fp8::step, { k.get() });
        CHECK_PASSES(b, v);
        /* attention, then gate, multiply and quantiser, then the out projection, per layer */
        const std::vector<std::string> ops = issued_ops(b, *v[0]);
        int chains = 0;
        for (size_t i = 0; i + 4 < ops.size(); ++i)
            if (ops[i] == "attn_paged") {
                CHECK_EQ(ops[i + 1], std::string("sigmoid"));
                CHECK_EQ(ops[i + 2], std::string("mul"));
                CHECK_EQ(ops[i + 3], std::string("quant_act_fp8"));
                CHECK_EQ(ops[i + 4], std::string("gemm_nt_q"));
                const RecIssue& q = v[0]->issues[i + 3];
                CHECK_EQ(q.opd[0].handle, ax);
                CHECK_EQ(q.opd[1].handle, aq);
                CHECK_EQ(q.opd[2].handle, as);
                ++chains;
            }
        CHECK_EQ(chains, 2);
    }
}

/* Where gated_had_quant_fp8 is not served, a four-bit routed down projection's input is made by
 * silu_mul into the bf16 plane and had_quant_act_fp8 from it, into the rotated codes the fused op
 * writes. */
TEST(the_rotated_expert_gate_runs_its_chain_where_gated_had_quant_fp8_is_not_served) {
    MetaKV mk = q4_small();
    const RadModelMeta& meta = *mk.meta();
    const RadEncoding w4 = [] { RadEncoding e = rad_enc_affine(RAD_I4, RAD_BF16, 1, 128);
                                rad_enc_copy_str(e.transform, "fwht128"); return e; }();
    RadBuilder b;
    b.encs = { { "ffn_gate_up_exps", w4 }, { "ffn_down_exps", w4 } };
    b.undeclared.insert("gated_had_quant_fp8");
    RadBuildCtx ctx = q4_ctx(0, 1);
    REQUIRE_EQ(qwen4exp_fp8::declare(&b, &meta, &ctx), RAD_OK);
    CHECK(b.asked_undeclared.empty());
    CHECK_EQ(count_op(b, "gated_had_quant_fp8"), 0);
    /* One a routed layer (eight trunk layers and the MTP head), from the product into the down
     * projection's codes. */
    const rad_buf eff = (rad_buf)buf_named(b, "moe_eff"), effq = (rad_buf)buf_named(b, "moe_eff.q");
    int chained = 0;
    for (const auto& o : b.ops)
        if (o.op == "had_quant_act_fp8" && in(o.reads, eff)) {
            ++chained;
            CHECK_EQ(pint(&o, "group"), 128);
            CHECK(in(o.writes, effq));
        }
    CHECK_EQ(chained, 9);
    const auto k = kit(b, { 1, 1 }, { 6 });
    const auto v = run_passes(b, qwen4exp_fp8::step, { k.get() });
    CHECK_PASSES(b, v);
    const std::vector<std::string> ops = issued_ops(b, *v[0]);
    int pairs = 0;
    for (size_t i = 0; i + 1 < ops.size(); ++i)
        pairs += ops[i] == "silu_mul" && ops[i + 1] == "had_quant_act_fp8";
    CHECK(pairs >= 8);
}

/* What each plugin's probe tells the engine before declare: a drafter's depth (an MTP head's
 * operating point, a block drafter's trained block, fixed), an encoder's pooling window and audio
 * budget, a generator's widest pass. */
TEST(the_probes_size_what_declare_needs) {
    {   /* the routed and dense fp8 plugins share the MTP head's depth of 3, not fixed */
        MetaKV moe = q35moe_meta();
        RadArchProbe p{};
        CHECK_OK(qwen35moe_fp8::probe(moe.meta(), &p));
        CHECK_EQ(p.draft_depth, 3);
        CHECK_EQ(p.draft_depth_fixed, 0);
        MetaKV none = q35moe_meta();
        none.drop("qwen35.nextn_predict_layers");
        RadArchProbe q{};
        CHECK_OK(qwen35moe_fp8::probe(none.meta(), &q));
        CHECK_EQ(q.draft_depth, 0);
    }
    {   /* the dense llama build reads DSpark's trained block like llama_fp8 */
        MetaKV d = with_dspark(llama_meta(""));
        RadArchProbe p{};
        CHECK_OK(llama_dense_fp8::probe(d.meta(), &p));
        CHECK_EQ(p.draft_depth, 7);
        CHECK_EQ(p.draft_depth_fixed, 1);
    }
    {   /* the vision tower pools 3 x 3; 30 s of audio at a 10 ms hop is 3000 frames, whole rows of
         * four */
        MetaKV e = eg2_meta();
        RadArchProbe p{};
        CHECK_OK(embgemma2::probe(e.meta(), &p));
        CHECK_EQ(p.enc_merge, 9);
        CHECK_EQ(p.audio_frames, 3000);
    }
    {   /* two entries (an image and its guidance) of the largest image's 16800 latent rows; ten
         * references of 1024 x 1024 pixels at 16 x 16 a patch, with a tenth for rounding */
        MetaKV q = qimg_meta();
        RadArchProbe p{};
        CHECK_OK(qwenimage21::probe(q.meta(), &p));
        CHECK_EQ(p.gen_rows, 2 * 16800);
        CHECK_EQ(p.gen_patches, 10 * 4096 * 11 / 10);
    }
    {   /* Anima: an image and its guidance at the largest size, each with its 512 context rows;
         * no reference patches */
        MetaKV a = anima_meta("aesthetic");
        RadArchProbe p{};
        CHECK_OK(anima::probe(a.meta(), &p));
        CHECK_EQ(p.gen_rows, 2 * (9216 + 512));
        CHECK_EQ(p.gen_patches, 0);
    }
}

/* ==================================================================== rad_arch.h's helpers */

/* The vocabulary split, swept: every rank's slice starts where the previous ends, the slices sum
 * to the vocabulary, a split that divides is even, and one that does not cuts only at whole
 * 128-row tiles (a block-fp8 lm_head's tile), the remainder going to the last rank with rows. A
 * rank can be left empty (301 rows over four ranks: 128, 128, 45, 0), and geom_from refuses that
 * world rather than declare a zero-row head. */
TEST(the_vocabulary_split_tiles_the_vocabulary) {
    int bad = 0;
    for (int64_t total : { 1, 7, 127, 128, 129, 300, 301, 1000, 32000, 151669, 248320, 262144 })
        for (int world = 1; world <= 8; ++world) {
            int64_t at = 0;
            for (int r = 0; r < world; ++r) {
                const int64_t lo = rad::arch::shard_begin(total, world, r);
                const int64_t n = rad::arch::shard_extent(total, world, r);
                const bool ok = lo == at && n >= 0 && lo + n <= total &&
                                (total % world == 0 ? n == total / world
                                                    : (n % 128 == 0 || lo + n == total));
                if (!ok) {
                    ++bad;
                    fprintf(stderr, "    total %lld world %d rank %d: [%lld, +%lld)\n",
                            (long long)total, world, r, (long long)lo, (long long)n);
                }
                at = lo + n;
            }
            if (at != total) ++bad;
        }
    CHECK_EQ(bad, 0);
    CHECK_EQ(rad::arch::shard_extent(301, 4, 2), 45);
    CHECK_EQ(rad::arch::shard_extent(301, 4, 3), 0);
    CHECK_EQ(rad::arch::shard_extent(300, 4, 3), 75);
    CHECK_EQ(rad::arch::shard_extent(248320, 3, 2), 82688);
    rad::arch::Geom g{};
    RadModelMeta m = lfm2_meta();
    m.n_vocab = 301;
    m.n_head = 4; m.n_head_kv = 4;
    RadBuildCtx c = build_ctx(3, 4);
    CHECK_EQ(stderr_of_rc([&] { return rad::arch::geom_from(g, &m, &c, "bf16", RAD_BF16); }),
             RAD_E_INVAL);
}

/* A layer schedule: names map to full (1) or linear (0), an unknown name is refused by its
 * index, a list shorter than the trunk is refused, and entries past the trunk (an MTP block's)
 * are not compared. */
TEST(the_layer_schedule_readers) {
    std::vector<int> k;
    CHECK_OK(rad::arch::parse_layer_kinds("t", "[\"a\", \"b\", \"a\"]", { "b" }, "a", &k));
    CHECK(k == (std::vector<int>{ 0, 1, 0 }));
    CHECK_EQ(stderr_of_rc([&] {
                 return rad::arch::parse_layer_kinds("t", "a c", { "b" }, "a", &k); }),
             RAD_E_UNSUPPORTED);
    CHECK(rad::arch::is_full_attention(3, 4) && rad::arch::is_full_attention(7, 4));
    CHECK(!rad::arch::is_full_attention(4, 4) && !rad::arch::is_full_attention(3, 0));
    const char* lin = "linear_attention", * ful = "full_attention";
    const std::string four = std::string(lin) + " " + lin + " " + lin + " " + ful;
    CHECK_OK(rad::arch::check_layer_schedule("t", four.c_str(), 4, 4, { ful }));
    CHECK_OK(rad::arch::check_layer_schedule("t", (four + " " + ful).c_str(), 4, 4, { ful }));
    CHECK_OK(rad::arch::check_layer_schedule("t", nullptr, 4, 4, { ful }));
    CHECK_OK(rad::arch::check_layer_schedule("t", "", 4, 4, { ful }));
    CHECK_EQ(stderr_of_rc([&] {
                 return rad::arch::check_layer_schedule("t", four.c_str(), 8, 4, { ful }); }),
             RAD_E_UNSUPPORTED);
    CHECK_EQ(stderr_of_rc([&] {
                 return rad::arch::check_layer_schedule("t", four.c_str(), 4, 2, { ful }); }),
             RAD_E_UNSUPPORTED);
}

/* A drafter's taps: out-of-range ids are dropped, not clamped; parsing stops at the first token
 * that is not a number; at most `max` are kept. */
TEST(parse_layer_ids_keeps_the_trunks_layers_in_order) {
    int out[4] = {};
    CHECK_EQ(rad::arch::parse_layer_ids("1 10 20 30 39", 40, out, 4), 4);
    CHECK(out[0] == 1 && out[1] == 10 && out[2] == 20 && out[3] == 30);
    CHECK_EQ(rad::arch::parse_layer_ids("[3, 64, -1, 5]", 40, out, 4), 2);
    CHECK(out[0] == 3 && out[1] == 5);
    CHECK_EQ(rad::arch::parse_layer_ids("2 x 5", 40, out, 4), 1);
    CHECK_EQ(rad::arch::parse_layer_ids(nullptr, 40, out, 4), 0);
    CHECK_EQ(rad::arch::parse_layer_ids("", 40, out, 4), 0);
}

/* The remainder order is a permutation of the ranks for every rotation: attention-zero ranks
 * take places 0.. first, then the attention ranks rotated by `parity`. */
TEST(remainder_place_orders_every_rank_once) {
    for (int world : { 1, 2, 3, 4, 6 })
        for (int attn_world : { world, world - 1 }) {
            if (attn_world < 1) continue;
            rad::arch::Geom g{};
            g.world = world;
            g.attn_world = attn_world;
            for (int parity = 0; parity < world; ++parity) {
                std::set<int64_t> seen;
                for (int r = 0; r < world; ++r) {
                    const int64_t p = rad::arch::remainder_place(g, r, parity);
                    seen.insert(p);
                    if (r >= attn_world) CHECK_EQ(p, (int64_t)(r - attn_world));
                }
                CHECK_EQ((int)seen.size(), world);
                CHECK_EQ(*seen.begin(), 0);
                CHECK_EQ(*seen.rbegin(), (int64_t)(world - 1));
            }
        }
}

/* divide_or_fail refuses rather than rounds, a world of zero included; batch_split takes a pure
 * step's split from its phase and a mixed step's from its fields. */
TEST(divide_or_fail_and_batch_split) {
    int64_t q = -1;
    CHECK_OK(rad::arch::divide_or_fail(48, 4, "x", &q));
    CHECK_EQ(q, 12);
    CHECK_EQ(stderr_of_rc([&] { return rad::arch::divide_or_fail(48, 5, "x", &q); }), RAD_E_INVAL);
    CHECK_EQ(stderr_of_rc([&] { return rad::arch::divide_or_fail(48, 0, "x", &q); }), RAD_E_INVAL);
    RadBatch b{};
    b.n_seq = 5; b.n_tok = 40; b.n_seq_decode = 2; b.n_tok_decode = 7;
    int64_t s = -1, t = -1;
    b.phase = RAD_PHASE_PREFILL; rad::arch::batch_split(&b, &s, &t);
    CHECK(s == 0 && t == 0);
    b.phase = RAD_PHASE_DECODE;  rad::arch::batch_split(&b, &s, &t);
    CHECK(s == 5 && t == 40);
    b.phase = RAD_PHASE_MIXED;   rad::arch::batch_split(&b, &s, &t);
    CHECK(s == 2 && t == 7);
}

/* Gemma 4's assistant head keeps no cache of its own: its history pass is one row per drafting
 * sequence, gathered from the trunk's verify rows, and each later round one row per sequence. The
 * trunk's verify and the head's passes, linted as the one engine step they are, at one and two
 * ranks. */
TEST(gemma4_assistant_head_engine_step_lints_clean) {
    RadModelMeta meta = gemma4_draft_meta();
    for (int world : { 1, 2 })
        for (int rank = 0; rank < world; ++rank) {
            RadBuilder b;
            RadBuildCtx ctx = spec_ctx(rank, world, 3);
            REQUIRE_EQ(gemma4_bf16::declare(&b, &meta, &ctx), RAD_OK);
            const auto ver = kit(b, std::vector<int>(4, 4), {});
            auto his = kit(b, { 1, 1, 1, 1 }, {});
            his->b.draft_pass = -1;
            his->out = { 3, 7, 11, 15 };               /* each sequence's last verify row */
            his->b.out_ids = his->out.data();
            his->b.n_out = 4;
            his->dout = { 0, 1, 2, 3 };
            his->b.draft_out_ids = his->dout.data();
            his->b.n_draft_out = 4;
            const auto r2 = round_pass(b, 4, 2), r3 = round_pass(b, 4, 3);
            const auto v = run_passes(b, gemma4_bf16::step,
                                      { ver.get(), his.get(), r2.get(), r3.get() }, rank, world);
            CHECK_PASSES(b, v);
        }
}

/* gemma4_bf16 asks for its fused prologue and int8 junctions only where a library declares them:
 * on libref's and libavx's vocabulary a w4a8 (compressed-tensors) model declares the unfused
 * chains and asks for no op outside it, at one rank and at two, issuing what it issues when the
 * fused ops are declared and do not resolve. With them declared nothing changes (the graph
 * fingerprints above). */
TEST(gemma4_bf16_without_the_fused_ops_declares_the_chains_and_asks_for_no_undeclared_op) {
    const RadEncoding w4 = rad_enc_affine(RAD_I4, RAD_F16, 1, 128);
    const std::set<std::string> fused = { "qkv_norm_rope", "qkv_norm_rope_kv_store", "rmsnorm_quant_i8",
                                          "gelu_mul_quant_i8", "ar_rmsnorm_quant_i8" };
    for (int world : { 1, 2 }) {
        std::vector<std::string> seq[2];
        for (int undeclared = 0; undeclared < 2; ++undeclared) {
            RadBuilder b;
            b.encs = { { "attn_q.", w4 }, { "attn_k.", w4 }, { "attn_v.", w4 }, { "attn_o.", w4 },
                       { "ffn_gate_up.", w4 }, { "ffn_down.", w4 } };
            (undeclared ? b.undeclared : b.refuse) = fused;
            RadModelMeta meta = gemma4_meta();
            RadBuildCtx ctx = build_ctx(0, world);
            REQUIRE_EQ(gemma4_bf16::declare(&b, &meta, &ctx), RAD_OK);
            CHECK(b.asked_undeclared.empty());
            for (const auto& op : fused) CHECK_EQ(count_resolved(b, op), 0);
            const auto k = kit(b, { 1, 1, 1, 1 }, {});
            const auto v = run_passes(b, gemma4_bf16::step, { k.get() }, 0, world);
            CHECK_PASSES(b, v);
            seq[undeclared] = issued_ops(b, *v[0]);
        }
        CHECK_EQ(join(seq[1]), join(seq[0]));
        CHECK(count_issued(seq[1], "quant_act_i8") > 0);
    }
}

/* ==================================================================== qwen3asr */

/* Qwen3-ASR 1.7B's shape, its decoder and its audio tower each cut to TWO layers. */
const char* k_asr_keys[] = {
    "audio_config.model_type", "audio_config.d_model", "audio_config.encoder_attention_heads",
    "audio_config.encoder_ffn_dim", "audio_config.downsample_hidden_size",
    "audio_config.num_mel_bins", "audio_config.encoder_layers", "audio_config.n_window",
    "audio_config.n_window_infer", "audio_config.output_dim", "audio_config.num_key_value_heads",
    "audio_config.activation_function", "audio_token_id",
};
const char* k_asr_vals[] = { "qwen3_asr_encoder", "1024", "16", "4096", "480", "128", "2", "50",
                             "800", "2048", "16", "gelu", "151676" };

RadModelMeta qwen3asr_meta() {
    RadModelMeta m{};
    m.arch_id     = "qwen3asr";
    m.name        = "test-qwen3-asr-1.7b";
    m.quant       = "bf16";
    m.n_layers    = 2;
    m.n_embd      = 2048;
    m.n_head      = 16;
    m.n_head_kv   = 8;
    m.head_dim    = 128;
    m.n_ff        = 6144;
    m.n_vocab     = 151936;
    m.n_ctx_train = 65536;
    m.rms_eps     = 1e-6f;
    m.rope_theta  = 1e6f;
    m.rope_scale  = 1.0f;
    m.n_kv        = (int)(sizeof(k_asr_keys) / sizeof(k_asr_keys[0]));
    m.kv_key      = k_asr_keys;
    m.kv_val      = k_asr_vals;
    return m;
}

/* The decoder is plain Qwen3 and the tower is declared as the audio encoder: GQA 2 paged attention
 * with NeoX rotary over the whole head and a tied head; the two 480-channel convolutions as unfold
 * plus GEMM against the checkpoint's kernels read as matrices; positions a second at a time and
 * attention in blocks of 104 rows read at cu_div 8. */
TEST(qwen3asr_declares_a_qwen3_decoder_and_its_audio_tower) {
    RadModelMeta meta = qwen3asr_meta();
    RadArchProbe pb{};
    CHECK_OK(qwen3asr_bf16::probe(&meta, &pb));
    CHECK_EQ(pb.audio_frames, (int64_t)3120);

    RadBuilder b;
    RadBuildCtx ctx = build_ctx();
    ctx.max_audio_frames = pb.audio_frames;
    CHECK_OK(qwen3asr_bf16::declare(&b, &meta, &ctx));

    CHECK_EQ(b.audio_encoder_name, std::string("audio"));
    CHECK_EQ(b.audio_encoder.modalities, (uint32_t)RAD_MM_AUDIO);
    CHECK_EQ(b.audio_encoder.patch_dim, 128);
    CHECK_EQ(b.audio_encoder.merge, 8);
    CHECK_EQ(b.audio_encoder.max_patches, 3120);
    CHECK_EQ(b.audio_encoder.n_embd, 2048);

    for (const auto& o : b.ops)
        if (o.op == "attn_paged") {
            CHECK_EQ(pint(&o, "gqa"), 2);
            CHECK_EQ(pint(&o, "head_dim"), 128);
            CHECK_EQ(pint(&o, "causal"), 1);
        }
    int rope = 0;
    for (const auto& o : b.ops)
        if (o.op == "rope") {
            ++rope;
            CHECK_EQ(pstr(&o, "mode"), std::string("neox"));
            CHECK_EQ(pint(&o, "rotary_dim"), 128);
        }
    CHECK_EQ(rope, 4);
    const RecMap* head = find_map(b, "output.weight");
    REQUIRE(head != nullptr);
    REQUIRE_EQ(head->src.size(), (size_t)2);
    CHECK_EQ(head->src[1], std::string("model.language_model.embed_tokens.weight"));

    CHECK_EQ(count_op(b, "conv2d"), 1);
    CHECK_EQ(count_op(b, "conv2d_unfold"), 3);
    CHECK_EQ(count_op(b, "seg_sinusoid"), 1);
    const RecWeight* c2 = find_w(b, "a.conv2.w");
    REQUIRE(c2 != nullptr);
    CHECK_EQ(c2->d.rank, 2u);
    CHECK_EQ(c2->d.shape[0], 480);
    CHECK_EQ(c2->d.shape[1], 4320);
    const RecMap* qkv = find_map(b, "a.blk.1.qkv.w");
    REQUIRE(qkv != nullptr);
    REQUIRE_EQ(qkv->src.size(), (size_t)3);
    CHECK_EQ(qkv->src[2], std::string("model.audio_tower.layers.1.self_attn.v_proj.weight"));
    int dense = 0;
    for (const auto& o : b.ops)
        if (o.op == "attn_dense") {
            ++dense;
            CHECK_EQ(pint(&o, "block"), 104);
            CHECK_EQ(pint(&o, "cu_div"), 8);
            CHECK_EQ(pint(&o, "head_dim"), 64);
        }
    CHECK_EQ(dense, 2);
    for (const auto& o : b.ops)
        if (o.op == "conv2d_unfold" || o.op == "conv2d")
            CHECK_EQ(pint(&o, "t_last"), pint(&o, "kh") == 3 ? 1 : 0);
    CHECK_EQ(count_op(b, "scatter_rows"), 1);

    /* How it hears: the clip's markers and a transcription turn with every slot. */
    const RadAudioFormat* f = qwen3asr_bf16::audio_format(&meta);
    REQUIRE(f != nullptr);
    CHECK_EQ(f->struct_size, (uint32_t)sizeof(RadAudioFormat));
    CHECK_EQ(std::string(f->audio_open), std::string("<|audio_start|>"));
    CHECK(std::string(f->transcribe_prompt).find("{audio}") != std::string::npos);
    CHECK(std::string(f->transcribe_prompt).find("{context}") != std::string::npos);
    CHECK_EQ(f->n_languages, 30u);
}

/* An audio pass runs the tower, in order, and reads the core's planes: the first convolution and the
 * unfolds take plane 1 as their mask, the positions and the attention the pass's clip bounds. */
TEST(a_qwen3asr_audio_pass_issues_the_tower_and_nothing_else) {
    RadModelMeta meta = qwen3asr_meta();
    RadBuilder b;
    RadBuildCtx ctx = build_ctx();
    ctx.max_audio_frames = 3120;
    CHECK_OK(qwen3asr_bf16::declare(&b, &meta, &ctx));

    /* One clip of two whole seconds: 208 staged frames, 26 rows. */
    static uint16_t frames[208 * 128];
    static int32_t  coord[4 * 208];
    static const int32_t cu[] = { 0, 208 };
    RadBatch batch{};
    batch.enc         = RAD_MM_AUDIO;
    batch.enc_n_patch = 208;
    batch.enc_pixels  = frames;
    batch.enc_coord   = coord;
    batch.enc_n_seg   = 1;
    batch.enc_cu      = cu;
    batch.enc_max_seg = 208;
    RadCtx c; c.b = &b; c.rank = 0; c.world = 1; c.batch = &batch;
    qwen3asr_bf16::step(&c, &batch);
    CHECK(c.step_fail.empty());

    std::vector<std::string> want = { "conv2d", "conv2d_unfold", "gemm_nt_bias", "conv2d_unfold",
                                      "gemm_nt_bias", "conv2d_unfold", "gemm_nt", "seg_sinusoid",
                                      "add" };
    for (int l = 0; l < 2; ++l)
        for (const char* s : { "layernorm", "gemm_nt_bias", "attn_dense", "gemm_nt_bias",
                               "layernorm", "gemm_nt_bias", "gemm_nt_bias" })
            want.push_back(s);
    for (const char* s : { "layernorm", "gemm_nt_bias", "gemm_nt_bias" }) want.push_back(s);
    CHECK_EQ(join(issued_ops(b, c)), join(want));

    const RecIssue* c1 = issue_of(b, c, "conv2d");
    REQUIRE(c1 != nullptr);
    CHECK_EQ(c1->n, 208);
    CHECK(c1->opd[3].raw == coord + 208);
    /* The second convolution's GEMM runs over 52 time rows of 32 positions. */
    const RecIssue* g2 = issue_of(b, c, "gemm_nt_bias");
    REQUIRE(g2 != nullptr);
    CHECK_EQ(g2->n, 52 * 32);
    const RecIssue* at = issue_of(b, c, "attn_dense");
    REQUIRE(at != nullptr);
    CHECK_EQ(at->n, 26);
    CHECK(at->opd[3].raw == cu);
    CHECK_EQ(c.issues.back().n, 26);
}

/* What this tower does not carry is refused by name. */
TEST(qwen3asr_refuses_a_tower_it_does_not_serve) {
    static const char* vals[] = { "qwen3_asr_encoder", "1024", "16", "4096", "480", "128", "2",
                                  "50", "800", "2048", "16", "silu", "151676" };
    RadModelMeta meta = qwen3asr_meta();
    meta.kv_val = vals;
    RadBuilder b;
    RadBuildCtx ctx = build_ctx();
    ctx.max_audio_frames = 3120;
    CHECK_EQ(qwen3asr_bf16::declare(&b, &meta, &ctx), RAD_E_UNSUPPORTED);
    /* No audio budget: the decoder alone, and no tower. */
    RadModelMeta ok = qwen3asr_meta();
    RadBuilder bt;
    RadBuildCtx text = build_ctx();
    CHECK_OK(qwen3asr_bf16::declare(&bt, &ok, &text));
    CHECK(bt.audio_encoder_name.empty());
    CHECK_EQ(count_op(bt, "conv2d"), 0);
}

/* A control vector's projection is declared for the layers whose scale is nonzero, and issued only
 * on a pass where some row takes the vector (RadBatch::control_vector): with no such row every
 * row would be skipped, so the pass is the one a deployment without a vector runs. */
TEST(the_control_vector_projection_is_issued_only_when_a_row_takes_it) {
    using namespace rad::arch;
    RadBuilder b;
    Geom g{};
    g.n_layer = 4; g.n_embd = 64; g.max_tok = 16;
    std::vector<float> dir((size_t)(4 * 64), 0.0f);
    float scales[4] = { 0.0f, 1.0f, 0.0f, 1.0f };
    const RadControlVector cv{ dir.data(), scales, 64, 4 };
    RadBufDecl hd{};
    hd.dtype = RAD_BF16; hd.rank = 2; hd.shape[0] = 16; hd.shape[1] = 4 * 64;
    const rad_buf h = rad_decl_buffer(&b, "h", &hd);
    const rad_buf mask = HcProject::declare_mask(&b, "on", g, &cv);
    REQUIRE(mask != 0);
    HcProject p[4];
    for (int l = 0; l < 4; ++l) CHECK_OK(p[l].declare(&b, "proj", g, l, &cv, mask, h, 4));
    CHECK(!p[0].steered());
    CHECK(p[1].steered());
    CHECK(!p[2].steered());
    CHECK(p[3].steered());
    CHECK_EQ(count_op(b, "hc_project"), 2);

    RadBatch none{};
    none.n_tok = 3;
    RadCtx c{ .b = &b, .batch = &none };
    for (const HcProject& x : p) x.step(&c, &none, 0, 3);
    CHECK_EQ(c.issues.size(), (size_t)0);
    RadBatch some = none;
    some.control_vector = 1;
    c.batch = &some;
    for (const HcProject& x : p) x.step(&c, &some, 0, 3);
    CHECK_EQ(c.issues.size(), (size_t)2);

    /* No vector: no mask, no op. */
    RadBuilder b0;
    CHECK_EQ(HcProject::declare_mask(&b0, "on", g, nullptr), (rad_buf)0);
    HcProject q;
    CHECK_OK(q.declare(&b0, "proj", g, 1, nullptr, 0, h, 4));
    CHECK(!q.steered());
}

RAD_TEST_MAIN()

/* Without --prefill-span a 4096 budget declares and steps the pinned graph and launches: for
 * Flash-Next and the other plugins built on the same fp8 blocks, at one, two and four ranks, taken
 * from the plugins as they were before the span. */
TEST(a_4096_budget_without_a_span_is_the_pinned_graph_and_steps) {
    MetaKV q4s = q4_small(), q35 = q35fp8_meta(), q35moe = q35moe_meta();
    struct Case {
        const char* name;
        int world, rank;
        uint64_t graph, steps;
    };
    /* fn4 W1b (10.11.2026): qwen4exp's step hashes re-pinned -- hc_read and hc_write now issue their trailing optional
     * `ss` operand (absent, RAD_NONE) so each issue still carries the schema's full count; the graphs are unchanged. */
    const Case cases[] = {
        { "qwen4exp_fp8", 1, 0, 0x32869dce302eb0e0ull, 0xe8f31869db7cc67aull },
        { "qwen4exp_fp8", 2, 0, 0xf0b6701dd7cbb37aull, 0x3bfababbd75d9957ull },
        { "qwen4exp_fp8", 2, 1, 0x4bc19e44d0743e49ull, 0xb7256695da2dfb73ull },
        { "qwen4exp_fp8", 4, 0, 0xea29df78a9297c5cull, 0x8cf4e752ed7ea163ull },
        { "qwen4exp_fp8", 4, 3, 0x1e4ba87a0d9619f4ull, 0x8314501760657f93ull },
        { "qwen35_fp8", 1, 0, 0x0f08ba5027cba71aull, 0xa7ec3cf6252cd441ull },
        { "qwen35_fp8", 2, 1, 0xe7780f241685a18bull, 0xdd5d65ef158c4136ull },
        { "qwen35moe_fp8", 1, 0, 0xb1e6173bd121dc2aull, 0x2b5989b2a6dbc7dfull },
        { "qwen35moe_fp8", 2, 0, 0x46d061a0de9a8933ull, 0x4a597c66b5868eeeull },
    };
    for (const Case& cs : cases) {
        RadBuilder b;
        RadBuildCtx ctx = spec_ctx(cs.rank, cs.world, 3);
        ctx.max_tok = 4096;
        ctx.max_seqs = 8;
        ctx.max_ctx = 200000;
        StepFn step = nullptr;
        int rc = RAD_E_INVAL;
        if (!std::strcmp(cs.name, "qwen4exp_fp8")) {
            b.encs = { { "draft_head", u2_head() } };
            rc = stderr_of_rc([&] { return qwen4exp_fp8::declare(&b, q4s.meta(), &ctx); });
            step = qwen4exp_fp8::step;
        } else if (!std::strcmp(cs.name, "qwen35_fp8")) {
            rc = stderr_of_rc([&] { return qwen35_fp8::declare(&b, q35.meta(), &ctx); });
            step = qwen35_fp8::step;
        } else {
            rc = stderr_of_rc([&] { return qwen35moe_fp8::declare(&b, q35moe.meta(), &ctx); });
            step = qwen35moe_fp8::step;
        }
        REQUIRE_EQ(rc, RAD_OK);
        const uint64_t g = graph_hash(b);
        const uint64_t s = pinned_steps(b, step, cs.rank, cs.world);
        fprintf(stderr, "    pin: %s world %d rank %d: graph 0x%016llxull, steps 0x%016llxull\n",
                cs.name, cs.world, cs.rank, (unsigned long long)g, (unsigned long long)s);
        CHECK_EQ(g, cs.graph);
        CHECK_EQ(s, cs.steps);
    }
}

/* qwen35_w8a8 at two ranks where libr4d serves the `_had_quant_i8g` norms (a_h.q8_fed): the norms write
 * rotated int8 codes, which the pipelined prefill's boundary norms (NormQuantFP8::step_plain) do not issue,
 * so the prefill stays serial there: the step whole, nothing on the second lane, no step failure. Where
 * the forms are not served each projection quantises its own input and the pipeline runs as on
 * qwen35_fp8. A pipeline over the int8 codes would hand the int8 op the boundary norm's E4M3 codes,
 * which libr4d refuses, failing every such step. */
TEST(qwen35_w8a8_with_int8_codes_from_the_norms_prefills_serially) {
    MetaKV mk = with_dflash2(q35w8a8_meta());
    for (bool fused : { true, false })
        for (int rank = 0; rank < 2; ++rank) {
            RadBuilder b;
            if (!fused)
                for (const char* op : kW8a8Fused) b.undeclared.insert(op);
            w8a8_encs(&b);
            RadBuildCtx ctx = spec_ctx(rank, 2, 7);
            ctx.max_tok = 2048;
            REQUIRE_EQ(stderr_of_rc([&] { return qwen35_w8a8::declare(&b, mk.meta(), &ctx); }),
                       RAD_OK);
            const qwen35_w8a8::Model& m = qwen35_w8a8::g_model[rank];
            CHECK_EQ(m.a_h.q8_fed, fused);
            CHECK_EQ(m.pipe_on, !fused);
            const auto pf = kit(b, {}, { 2048 }, 0);
            const auto v = run_passes(b, qwen35_w8a8::step, { pf.get() }, rank, 2);
            CHECK_PASSES(b, v);
            const RadCtx& c = *v[0];
            CHECK(c.step_fail.empty());
            int lane1 = 0;
            for (const RecIssue& i : c.issues) lane1 += i.lane == 1;
            if (fused) CHECK_EQ(lane1, 0);
            else CHECK(lane1 > 0);
        }
}

/* A Qwen3.5/3.8 prefill step of one sequence at two ranks runs in two pieces of 1024 rows
 * (step_pipelined): every collective is on the second lane, the layers' all-reduces a piece at a
 * time at `overlap` 1, the embedding's whole (standalone, or folded into layer 0's norm where the
 * wire is exact, as this geometry's is); no other fused all-reduce + norm is issued; the delta net
 * and the attention run twice, each piece over its own bounds; the DFlash2 taps are copied a piece
 * at a time. A prompt's first chunk and a later one alike. One rank runs serially. */
TEST(qwen35_a_wide_prefill_runs_in_two_pieces_with_its_boundaries_on_the_second_lane) {
    MetaKV mk = with_dflash2(q35fp8_meta());
    for (int world : { 1, 2 })
        for (int rank = 0; rank < world; ++rank)
            for (int32_t pctx : { 0, 4096 }) {
                RadBuilder b;
                RadBuildCtx ctx = spec_ctx(rank, world, 7);
                ctx.max_tok = 2048;
                REQUIRE_EQ(stderr_of_rc([&] { return qwen35_fp8::declare(&b, mk.meta(), &ctx); }),
                           RAD_OK);
                const qwen35_fp8::Model& m = qwen35_fp8::g_model[rank];
                CHECK_EQ(m.pipe_on, world == 2);
                CHECK(m.n_taps > 0);
                const auto pf = kit(b, {}, { 2048 }, pctx);
                const auto v = run_passes(b, qwen35_fp8::step, { pf.get() }, rank, world);
                CHECK_PASSES(b, v);
                const RadCtx& c = *v[0];
                CHECK(c.step_fail.empty());
                const int64_t E = m.g.n_embd, piece = 1024 * E;
                int ar = 0, ar_lane0 = 0, ar_piece = 0, ar_overlap = 0, arn = 0, arn_lane0 = 0;
                int conv = 0, attn = 0, wide_attn = 0, taps = 0, wide_taps = 0, gdn = 0;
                for (const auto& l : m.layers) gdn += !l.full;
                const int full = (int)m.layers.size() - gdn;
                for (const RecIssue& i : c.issues) {
                    const RecOp* o = b.op_of(i.op);
                    if (!o) continue;
                    if (o->op == "all_reduce") {
                        ++ar;
                        ar_lane0 += i.lane == 0;
                        ar_piece += i.n == piece;
                        ar_overlap += pint(o, "overlap") == 1;
                    }
                    if (o->op == "ar_rmsnorm_quant_fp8") { ++arn; arn_lane0 += i.lane == 0; }
                    if (o->op == "gdn_conv_prep") ++conv;
                    if (o->op == "attn_paged") { ++attn; wide_attn += i.n > 1024; }
                    if (o->op == "cast") { ++taps; wide_taps += i.n > 1024; }
                }
                const int pieces = world == 2 ? 2 : 1;
                CHECK(gdn > 0 && full > 0);
                CHECK_EQ(conv, pieces * gdn);
                CHECK_EQ(attn, pieces * full);
                CHECK_EQ(taps, pieces * m.n_taps);
                if (world == 1) {
                    CHECK_EQ(ar + arn, 0);
                    CHECK(c.joins.empty());
                    CHECK_EQ(wide_attn, attn);
                    continue;
                }
                CHECK_EQ(ar_lane0 + arn_lane0, 0);
                /* Two blocks a layer, two pieces a block, and the embedding's whole. */
                CHECK_EQ(ar + arn, 4 * (int)m.layers.size() + 1);
                CHECK(arn <= 1);
                CHECK_EQ(ar_piece, 4 * (int)m.layers.size());
                CHECK_EQ(ar_overlap, 4 * (int)m.layers.size());
                CHECK_EQ(wide_attn, 0);
                CHECK_EQ(wide_taps, 0);
                CHECK(!c.joins.empty());
            }
}

/* Past two ranks the pipelined prefill is off: a 2048-row step of one sequence at four and eight
 * ranks runs whole, with nothing on the second lane. */
static void n_rank_serial_case(int world, bool gemma) {
    for (int rank = 0; rank < world; ++rank) {
        RadBuilder b;
        RadBuildCtx ctx = spec_ctx(rank, world, 7);
        ctx.max_tok = 2048;
        MetaKV mk = gemma ? gemma3_dflash2_meta() : with_dflash2(q35fp8_meta());
        if (gemma) b.encs = { { "blk.", rad_enc_affine(RAD_FP4E2M1, RAD_E8M0, 1, rad::arch::RAD_MX_GROUP) } };
        const int rc = stderr_of_rc([&] {
            return gemma ? gemma3::declare(&b, mk.meta(), &ctx) : qwen35_fp8::declare(&b, mk.meta(), &ctx);
        });
        REQUIRE_EQ(rc, RAD_OK);
        CHECK(!(gemma ? gemma3::g_model[rank].pipe_on : qwen35_fp8::g_model[rank].pipe_on));
        const auto pf = kit(b, {}, { 2048 }, 0);
        const auto v = run_passes(b, gemma ? gemma3::step : qwen35_fp8::step, { pf.get() }, rank, world);
        CHECK_PASSES(b, v);
        const RadCtx& c = *v[0];
        CHECK(c.step_fail.empty());
        CHECK(c.joins.empty());
        int lane1 = 0;
        for (const RecIssue& i : c.issues) lane1 += i.lane == 1;
        CHECK_EQ(lane1, 0);
    }
}
TEST(qwen35_four_ranks_prefill_serially) { n_rank_serial_case(4, false); }
TEST(gemma3_four_ranks_prefill_serially) { n_rank_serial_case(4, true); }
TEST(qwen35_eight_ranks_prefill_serially) { n_rank_serial_case(8, false); }
TEST(gemma3_eight_ranks_prefill_serially) { n_rank_serial_case(8, true); }

/* Under a span a Flash-Next prefill of two intervals runs a pass at a time. At every world its
 * connection reads take a pass each and the indexer scores its pass-tall plane in windows, the MTP
 * head's pass included. At four ranks the step is pipelined (step_pipelined): every layer's
 * all-reduce carries one pass's rows on the second lane at `overlap` 1 and the delta net runs each
 * piece over its own bounds, while the embedding's collective stays whole, on the second lane at
 * no overlap. At two ranks the gated residual's fused write takes the layers' all-reduces and the
 * step runs on one lane. */
TEST(flashnext_a_spanned_prefill_runs_a_pass_at_a_time_with_its_all_reduces_beside_it) {
    MetaKV mk = q4_small();
    const RadModelMeta& meta = *mk.meta();
    for (int world : { 1, 2, 4 })
        for (int rank = 0; rank < world; ++rank) {
            RadBuilder b;
            b.encs = { { "draft_head", u2_head() } };
            RadBuildCtx ctx = q4_ctx(rank, world);
            ctx.max_tok = 4096;
            ctx.max_mixed_tok = 2048;
            REQUIRE_EQ(stderr_of_rc([&] { return qwen4exp_fp8::declare(&b, &meta, &ctx); }),
                       RAD_OK);
            qwen4exp_fp8::Model& m = qwen4exp_fp8::g_model[rank];
            CHECK(m.span_on);
            CHECK_EQ(m.pipe_on, world > 2);
            CHECK_EQ(m.qsacfg.plane_rows, 2048);
            const auto pf = kit(b, {}, { 4096 }, 4096);
            const auto his = history_pass(b, *pf);
            const auto v = run_passes(b, qwen4exp_fp8::step, { pf.get(), his.get() }, rank, world);
            CHECK_PASSES(b, v);
            const RadCtx& c = *v[0];
            CHECK(c.step_fail.empty());
            /* The MTP head's pass over the same rows reads and scores a pass at a time too. */
            CHECK(v[1]->step_fail.empty());
            for (const RecIssue& i : v[1]->issues)
                if (const RecOp* o = b.op_of(i.op); o && (o->op == "hc_read" || o->op == "qsa_score"))
                    CHECK(i.n <= 2048);
            const int64_t piece = 2048 * m.g.n_embd;
            int reads = 0, wide_reads = 0, ar = 0, ar_lane0 = 0, ar_piece = 0, ar_overlap = 0;
            int score = 0, wide_score = 0, conv = 0, wide_conv = 0;
            for (const RecIssue& i : c.issues) {
                const RecOp* o = b.op_of(i.op);
                if (!o) continue;
                if (o->op == "hc_read") { ++reads; wide_reads += i.n > 2048; }
                if (o->op == "qsa_score") { ++score; wide_score += i.n > 2048; }
                if (o->op == "gdn_conv_prep") { ++conv; wide_conv += i.n > 2048; }
                if (o->op == "all_reduce") {
                    ++ar;
                    ar_lane0 += i.lane == 0;
                    ar_piece += i.n == piece;
                    ar_overlap += pint(o, "overlap") == 1;
                }
            }
            CHECK(reads > 0);
            CHECK_EQ(wide_reads, 0);
            CHECK(score > 0);
            CHECK_EQ(wide_score, 0);
            CHECK(conv > 0);
            /* This fake runtime has no engine teardown between model redeclarations. */
            rad_dev_free(m.pipe_cu_h, RAD_MEM_HOST_PINNED);
            m.pipe_cu_h = nullptr;
            m.pipe_cu_tried = false;
            if (world < 4) {
                CHECK_EQ(ar, world > 1 ? 1 : 0);
                CHECK_EQ(ar_lane0, ar);
                CHECK(c.joins.empty());
                continue;
            }
            CHECK_EQ(wide_conv, 0);
            CHECK(ar > 2);
            CHECK_EQ(ar_lane0, 0);
            CHECK_EQ(ar_piece, ar - 1);
            CHECK_EQ(ar_overlap, ar - 1);
            CHECK(!c.joins.empty());
        }
}

/* qfn-on-ds lever P2S (Qwen loop round 17): at four ranks under SP-hc in its hc_sp 2 order, moe_pair puts two pipelined pieces'
 * routed experts through ONE pass. An 8,192-row step of one sequence = four 2,048-row pieces: at 0 and 3 (the pair ORDER, each
 * piece's own pass) every routed GEMM and sort is a piece tall; at 1 every one is two pieces tall (two pairs a layer, half the
 * issues); at 4 only the first pair is joint (pieces 2 and 3 alone). Every mode issues the same gathers (a piece each) and the
 * same reduce-scatters, every operand fits its buffer (CHECK_PASSES), and no step fails. 0 is the control. The published
 * start's RADIANCE_FN4_GATHER_INV=1 (the joint pass needs the inverse sort and gather: MoeFP8::pair_ok). */
TEST(flashnext_p2s_pairs_pieces_routed_experts_under_hc_sp_2) {
    setenv("RADIANCE_FN4_SPHC", "1", 1);
    setenv("RADIANCE_FN4_P2X", "1", 1);
    setenv("RADIANCE_FN4_GATHER_INV", "1", 1);   /* the published start's: the joint pass gathers through the inverse table */
    MetaKV mk = q4_small();
    const RadModelMeta& meta = *mk.meta();
    int64_t g0 = -1, rs0 = -1, ga0 = -1;
    for (int mode : { 0, 3, 1, 4 })
        for (int rank = 0; rank < 4; ++rank) {
            RadBuilder b;
            b.encs = { { "draft_head", u2_head() } };
            RadBuildCtx ctx = q4_ctx(rank, 4);
            ctx.max_tok = 8192;
            ctx.max_mixed_tok = 2048;
            REQUIRE_EQ(stderr_of_rc([&] { return qwen4exp_fp8::declare(&b, &meta, &ctx); }), RAD_OK);
            qwen4exp_fp8::Model& m = qwen4exp_fp8::g_model[rank];
            CHECK(m.pipe_on);
            CHECK(m.sp_on);
            CHECK_EQ(m.moecfg.rows, 4096);
            qwen4exp_fp8::fn4_sp_flag().store(2);
            qwen4exp_fp8::fn4_pair_flag().store(mode);
            const auto pf = kit(b, {}, { 8192 }, 8192);
            const auto v = run_passes(b, qwen4exp_fp8::step, { pf.get() }, rank, 4);
            qwen4exp_fp8::fn4_pair_flag().store(0);
            qwen4exp_fp8::fn4_sp_flag().store(0);
            CHECK_PASSES(b, v);
            const RadCtx& c = *v[0];
            CHECK(c.step_fail.empty());
            int64_t gemm1 = 0, gemm2 = 0, gemm_other = 0, sort2 = 0, rs = 0, gather = 0, gather_wide = 0;
            int64_t sort2_hi = 0, inv_past = 0;   /* the second pair's sort reads ids rows [4096, 8192); no gather's slot
                                                   * table starts past its pass's scratch (2 x 2048 x top_k entries) */
            const int64_t k = m.moecfg.top_k;
            for (const RecIssue& i : c.issues) {
                const RecOp* o = b.op_of(i.op);
                if (!o) continue;
                const bool routed = o->op.rfind("moe_gemm", 0) == 0 || o->op.rfind("moe_exl3", 0) == 0;
                if (routed && o->op.find("shexp") == std::string::npos) {
                    if (i.n == 2048) ++gemm1; else if (i.n == 4096) ++gemm2; else ++gemm_other;
                }
                if (o->op.rfind("moe_scatter", 0) == 0 && i.n == 4096) {
                    ++sort2;
                    sort2_hi += !i.opd.empty() && i.opd[0].offset == 4096 * k;
                }
                if (o->op == "moe_gather_inv" && i.opd.size() > 2 && i.opd[2].offset + 2048 * k > 2 * 2048 * k) ++inv_past;
                if (o->op == "reduce_scatter_rows") ++rs;
                if (o->op.rfind("moe_gather", 0) == 0) { ++gather; gather_wide += i.n != 2048; }
            }
            rad_dev_free(m.pipe_cu_h, RAD_MEM_HOST_PINNED);
            m.pipe_cu_h = nullptr;
            m.pipe_cu_tried = false;
            CHECK_EQ(gemm_other, 0);
            CHECK_EQ(gather_wide, 0);
            if (mode == 0) {
                CHECK(gemm1 > 0);
                CHECK_EQ(gemm2, 0);
                CHECK_EQ(sort2, 0);
                g0 = gemm1, rs0 = rs, ga0 = gather;
                continue;
            }
            CHECK_EQ(rs, rs0);
            CHECK_EQ(gather, ga0);
            if (mode == 3) {            /* the order alone: today's passes */
                CHECK_EQ(gemm1, g0);
                CHECK_EQ(gemm2, 0);
                CHECK_EQ(sort2, 0);
            } else if (mode == 1) {     /* two pairs a layer: the second at rows [4096, 8192) */
                CHECK_EQ(gemm1, 0);
                CHECK_EQ(gemm2 * 2, g0);
                CHECK(sort2 > 0);
                CHECK_EQ(sort2_hi * 2, sort2);
            } else {                    /* the first pair joint, pieces 2 and 3 alone */
                CHECK_EQ(gemm2 * 4, g0);
                CHECK_EQ(gemm1 * 2, g0);
                CHECK(sort2 > 0);
                CHECK_EQ(sort2_hi, 0);
            }
            CHECK_EQ(inv_past, 0);
        }
    unsetenv("RADIANCE_FN4_SPHC");
    unsetenv("RADIANCE_FN4_P2X");
    unsetenv("RADIANCE_FN4_GATHER_INV");
}

/* qfn-on-ds lever PFH (Qwen loop round 69; switch pf_hide): two waits of the hc_sp 2 order's MoE tail moved. Bit 1 (WLR): the last
 * piece's ffn write waits on lane mark 14 (set right behind the last MoE reduce-scatter) instead of the whole second lane, which
 * by then also holds the next block's gathers of the pieces before; bit 2 (RSE, P2S only): the last pair's first reduce-scatter
 * goes out right after its piece's finish, beside the second piece's finish. At 4,096 rows (two pieces) and 8,192 rows (four)
 * of one sequence, under P2S (moe_pair 1, the AgentX / hero form) and the plain hc_sp 2 order (moe_pair 0), at pf_hide 0..3:
 * every operand fits (CHECK_PASSES), no step fails, NO RACE between the lanes (the fake models the runtime's lane marks: a wait
 * on a mark orders only what the lane issued before it), and each lane issues today's ops in today's order (the same ops, the
 * same operands): only the joins differ. Expected moves: WLR = one whole-lane wait a layer replaced by a mark wait (every layer
 * in both orders); RSE = under P2S the last pair's first reduce-scatter issued before the second piece's MoE gather (every
 * layer), nothing under moe_pair 0. Control: pf_hide 0 twice gives the same lists and joins. */
TEST(flashnext_pfh_moves_the_moe_tails_waits_and_keeps_every_lanes_ops_and_no_race) {
    setenv("RADIANCE_FN4_SPHC", "1", 1);
    setenv("RADIANCE_FN4_P2X", "1", 1);
    setenv("RADIANCE_FN4_GATHER_INV", "1", 1);
    MetaKV mk = q4_small();
    const RadModelMeta& meta = *mk.meta();
    struct Rec {
        std::vector<std::string> lane[2];
        std::vector<size_t> at0;   /* lane 0's issues' numbers */
        std::vector<RecJoin> joins;
        int marks = 0, whole10 = 0, rse = 0, rfp = 0, layers = 0;
    };
    auto sig = [](const RadBuilder& b, const RecIssue& i) {
        const RecOp* o = b.op_of(i.op);
        std::string t = (o ? o->op : "<null>") + " n" + std::to_string(i.n);
        for (const RadOperand& d : i.opd)
            t += " " + std::to_string((int)d.kind) + ":" + std::to_string(d.handle) + "@" + std::to_string(d.offset) + "x" +
                 std::to_string(d.rows);
        return t;
    };
    for (int64_t T : { (int64_t)4096, (int64_t)8192 })
        for (int pair : { 1, 0 })
            for (int rank = 0; rank < 4; rank += 3) {
                Rec ref;
                for (int pfh : { 0, 0, 1, 2, 3, 4, 7 }) {
                    RadBuilder b;
                    b.encs = { { "draft_head", u2_head() } };
                    RadBuildCtx ctx = q4_ctx(rank, 4);
                    ctx.max_tok = T;
                    ctx.max_mixed_tok = 2048;
                    REQUIRE_EQ(stderr_of_rc([&] { return qwen4exp_fp8::declare(&b, &meta, &ctx); }), RAD_OK);
                    qwen4exp_fp8::Model& m = qwen4exp_fp8::g_model[rank];
                    REQUIRE(m.pipe_on);
                    REQUIRE(m.sp_on);
                    qwen4exp_fp8::fn4_sp_flag().store(2);
                    qwen4exp_fp8::fn4_pair_flag().store(pair);
                    qwen4exp_fp8::fn4_pfh_flag().store(pfh);
                    const auto pf = kit(b, {}, { T }, T);
                    const auto v = run_passes(b, qwen4exp_fp8::step, { pf.get() }, rank, 4);
                    qwen4exp_fp8::fn4_pfh_flag().store(0);
                    qwen4exp_fp8::fn4_pair_flag().store(0);
                    qwen4exp_fp8::fn4_sp_flag().store(0);
                    CHECK_PASSES(b, v);
                    const RadCtx& c = *v[0];
                    CHECK(c.step_fail.empty());
                    CHECK_EQ(races(b, c), 0);
                    Rec r;
                    r.joins = c.joins;
                    const int64_t K = T / 2048, E = m.g.n_embd, NA = m.moecfg.n_expert_all;
                    int64_t last_rs_km2 = -1;   /* this layer's reduce-scatter of piece K - 2's rows */
                    int64_t topk_km2 = -1;      /* this layer's top-k of piece K - 2's rows (RFP: before the wait for gather K - 1) */
                    for (size_t x = 0; x < c.issues.size(); ++x) {
                        const RecIssue& i = c.issues[x];
                        r.lane[i.lane & 1].push_back(sig(b, i));
                        if ((i.lane & 1) == 0) r.at0.push_back(x);
                        const RecOp* o = b.op_of(i.op);
                        if (!o) continue;
                        if (o->op == "router_topk" && !i.opd.empty() && i.opd[0].offset == (K - 2) * 2048 * NA) topk_km2 = (int64_t)x;
                        if (o->op.rfind("moe_scatter", 0) == 0 && topk_km2 >= 0) {
                            for (const RecJoin& j : c.joins)
                                if (j.from == 1 && j.to == 0 && j.upto == SIZE_MAX && (int64_t)j.at > topk_km2 && j.at <= x) {
                                    ++r.rfp;
                                    break;
                                }
                            topk_km2 = -1;
                        }
                        if (o->op == "reduce_scatter_rows" && !i.opd.empty() && i.opd[0].offset == (K - 2) * 2048 * E)
                            last_rs_km2 = (int64_t)x;
                        /* piece K - 1's MoE gather: RSE puts piece K - 2's reduce-scatter before it */
                        if (o->op.rfind("moe_gather", 0) == 0 && i.n == 2048 && i.opd.size() > 5 &&
                            i.opd[5].offset == (K - 1) * 2048 * E) {
                            ++r.layers;
                            r.rse += last_rs_km2 >= 0;
                            last_rs_km2 = -1;
                        } else if (o->op.rfind("moe_gather", 0) == 0) {
                            last_rs_km2 = -1;
                        }
                    }
                    for (const RecJoin& j : c.joins) {
                        r.marks += j.upto != SIZE_MAX;
                        r.whole10 += j.from == 1 && j.to == 0 && j.upto == SIZE_MAX;
                    }
                    rad_dev_free(m.pipe_cu_h, RAD_MEM_HOST_PINNED);
                    m.pipe_cu_h = nullptr;
                    m.pipe_cu_tried = false;
                    if (ref.layers == 0) { ref = r; continue; }   /* the first pf_hide 0 */
                    CHECK_EQ(r.layers, ref.layers);
                    CHECK(r.lane[1] == ref.lane[1]);   /* lane 1: today's ops in today's order */
                    const bool wlr = (pfh & 1) != 0, rse = (pfh & 2) && pair == 1, rfp = (pfh & 4) && pair == 1;
                    if (!rfp) {
                        CHECK(r.lane[0] == ref.lane[0]);   /* lane 0 too, without RFP */
                    } else {
                        /* RFP reorders lane 0: the same ops (a permutation of today's list), and no two ops whose order flipped
                         * reach a common element that either WRITES (by its declared writes; every named buffer where an op
                         * declared none) -- so they commute */
                        std::vector<std::string> a = r.lane[0], bb = ref.lane[0];
                        std::sort(a.begin(), a.end());
                        std::sort(bb.begin(), bb.end());
                        REQUIRE(a == bb);
                        std::map<std::string, std::vector<size_t>> pos;   /* today's index of each signature, by occurrence */
                        for (size_t x = 0; x < ref.lane[0].size(); ++x) pos[ref.lane[0][x]].push_back(x);
                        std::map<std::string, size_t> seen;
                        std::vector<size_t> was(r.lane[0].size());
                        for (size_t x = 0; x < r.lane[0].size(); ++x) was[x] = pos[r.lane[0][x]][seen[r.lane[0][x]]++];
                        int flipped = 0, clash = 0;
                        for (size_t x = 0; x < was.size(); ++x)
                            for (size_t y = x + 1; y < was.size(); ++y) {
                                if (was[x] < was[y]) continue;
                                ++flipped;
                                const RecIssue& ix = c.issues[r.at0[x]];
                                const RecIssue& iy = c.issues[r.at0[y]];
                                const RecOp* ox = b.op_of(ix.op);
                                const RecOp* oy = b.op_of(iy.op);
                                /* an op writes a buffer it declared as written -- or any it names, where it declared none
                                 * (rad_op_reads / _writes not called): two READS of the same rows commute */
                                auto writes = [](const RecOp* o, rad_buf h) {
                                    return !o || !o->uses_declared || std::find(o->writes.begin(), o->writes.end(), h) != o->writes.end();
                                };
                                bool meet = false;
                                for (const RadOperand& p1 : ix.opd)
                                    for (const RadOperand& q1 : iy.opd) {
                                        rad_buf bp = 0, bq = 0;
                                        int64_t pl = 0, ph = 0, ql = 0, qh = 0;
                                        if (reach(b, p1, &bp, &pl, &ph) && reach(b, q1, &bq, &ql, &qh) && bp == bq && pl < qh && ql < ph &&
                                            (writes(ox, bp) || writes(oy, bp)))
                                            meet = true;
                                    }
                                clash += meet;
                            }
                        CHECK(flipped > 0);
                        CHECK_EQ(clash, 0);
                        fprintf(stderr, "    pfh RFP: T %lld rank %d pf_hide %d: %d lane-0 pairs flipped, %d reach a common element\n",
                                (long long)T, rank, pfh, flipped, clash);
                    }
                    CHECK_EQ(r.rfp, rfp ? r.layers : 0);
                    CHECK_EQ(ref.rfp, 0);
                    if (pfh == 0) {   /* control: the same joins */
                        CHECK_EQ(r.joins.size(), ref.joins.size());
                        CHECK_EQ(r.marks, ref.marks);
                        CHECK_EQ(r.rse, ref.rse);
                        continue;
                    }
                    CHECK_EQ(r.rse, rse ? r.layers : ref.rse);
                    if (pair == 1) CHECK_EQ(ref.rse, 0);   /* (moe_pair 0 issues piece K - 2's before piece K - 1's pass today) */
                    /* WLR: a mark wait in every layer whose writes issue the next block's reads (not the last layer's, nor the
                     * one before the PLE's) */
                    if (wlr) {   /* two mark waits a WLR layer (14: the last reduce-scatter; 13: the gathers but the last) */
                        const int w = r.marks - ref.marks;
                        CHECK_EQ(w % 2, 0);
                        CHECK(w >= 2 * (r.layers - 2));
                        CHECK(w <= 2 * r.layers);
                        CHECK_EQ(ref.whole10 - r.whole10, w / 2);   /* each in place of one whole-lane wait */
                    } else {
                        CHECK_EQ(r.marks, ref.marks);
                    }
                    fprintf(stderr, "    pfh: T %lld moe_pair %d rank %d pf_hide %d: %d layers, mark waits %d (today %d), whole "
                                    "1->0 joins %d (today %d), RSE layers %d, RFP layers %d\n",
                            (long long)T, pair, rank, pfh, r.layers, r.marks, ref.marks, r.whole10, ref.whole10, r.rse, r.rfp);
                }
                CHECK(ref.layers > 0);
            }
    unsetenv("RADIANCE_FN4_SPHC");
    unsetenv("RADIANCE_FN4_P2X");
    unsetenv("RADIANCE_FN4_GATHER_INV");
}

/* qfn-on-ds lever PFH bit 8 (MXA, Qwen loop round 70): in a two-piece hc_sp 2 step (4,096 rows = K 2) every delta-net layer
 * after an SP layer takes piece 1's gather + codes right before its piece-1 in-projection (lane mark 12 recorded where the
 * whole-lane wait stood; ArPieces::before) instead of before the block; at 8,192 rows (K 4: the delta net runs whole) nothing
 * moves. At moe_pair 1 / 0 x ranks 0 / 3 x pf_hide 8 and 15 (with WLR / RSE / RFP) against pf_hide 0 (twice: control): no
 * race; lane 1 = today's list; lane 0 a permutation of today's in which no flipped pair reaches a common element either
 * writes; X layers move = X more mark waits and X fewer whole-lane waits than pf_hide 0's (without WLR), X > 0 at K 2, 0 at
 * K 4. */
TEST(flashnext_mxa_joins_the_delta_nets_piece_1_gather_at_its_in_projection_and_no_race) {
    setenv("RADIANCE_FN4_SPHC", "1", 1);
    setenv("RADIANCE_FN4_P2X", "1", 1);
    setenv("RADIANCE_FN4_GATHER_INV", "1", 1);
    MetaKV mk = q4_small();
    const RadModelMeta& meta = *mk.meta();
    struct Rec {
        std::vector<std::string> lane[2];
        std::vector<size_t> at0;
        int marks = 0, whole10 = 0;
        bool set = false;
    };
    auto sig = [](const RadBuilder& b, const RecIssue& i) {
        const RecOp* o = b.op_of(i.op);
        std::string t = (o ? o->op : "<null>") + " n" + std::to_string(i.n);
        for (const RadOperand& d : i.opd)
            t += " " + std::to_string((int)d.kind) + ":" + std::to_string(d.handle) + "@" + std::to_string(d.offset) + "x" +
                 std::to_string(d.rows);
        return t;
    };
    int moved_k2 = 0;
    for (int64_t T : { (int64_t)4096, (int64_t)8192 })
        for (int pair : { 1, 0 })
            for (int rank = 0; rank < 4; rank += 3) {
                Rec ref, ref15;
                for (int pfh : { 0, 0, 8, 7, 15 }) {
                    RadBuilder b;
                    b.encs = { { "draft_head", u2_head() } };
                    RadBuildCtx ctx = q4_ctx(rank, 4);
                    ctx.max_tok = T;
                    ctx.max_mixed_tok = 2048;
                    REQUIRE_EQ(stderr_of_rc([&] { return qwen4exp_fp8::declare(&b, &meta, &ctx); }), RAD_OK);
                    qwen4exp_fp8::Model& m = qwen4exp_fp8::g_model[rank];
                    REQUIRE(m.pipe_on);
                    REQUIRE(m.sp_on);
                    qwen4exp_fp8::fn4_sp_flag().store(2);
                    qwen4exp_fp8::fn4_pair_flag().store(pair);
                    qwen4exp_fp8::fn4_pfh_flag().store(pfh);
                    const auto pf = kit(b, {}, { T }, T);
                    const auto v = run_passes(b, qwen4exp_fp8::step, { pf.get() }, rank, 4);
                    qwen4exp_fp8::fn4_pfh_flag().store(0);
                    qwen4exp_fp8::fn4_pair_flag().store(0);
                    qwen4exp_fp8::fn4_sp_flag().store(0);
                    CHECK_PASSES(b, v);
                    const RadCtx& c = *v[0];
                    CHECK(c.step_fail.empty());
                    CHECK_EQ(races(b, c), 0);
                    Rec r;
                    r.set = true;
                    for (size_t x = 0; x < c.issues.size(); ++x) {
                        const RecIssue& i = c.issues[x];
                        r.lane[i.lane & 1].push_back(sig(b, i));
                        if ((i.lane & 1) == 0) r.at0.push_back(x);
                    }
                    for (const RecJoin& j : c.joins) {
                        r.marks += j.upto != SIZE_MAX;
                        r.whole10 += j.from == 1 && j.to == 0 && j.upto == SIZE_MAX;
                    }
                    rad_dev_free(m.pipe_cu_h, RAD_MEM_HOST_PINNED);
                    m.pipe_cu_h = nullptr;
                    m.pipe_cu_tried = false;
                    if (!ref.set) { ref = r; continue; }
                    if (pfh == 7) { ref15 = r; continue; }   /* the base of pf_hide 15's mark count */
                    CHECK(r.lane[1] == ref.lane[1]);   /* lane 1: today's ops in today's order */
                    if (pfh == 0) {   /* control */
                        CHECK(r.lane[0] == ref.lane[0]);
                        CHECK_EQ(r.marks, ref.marks);
                        CHECK_EQ(r.whole10, ref.whole10);
                        continue;
                    }
                    /* lane 0: a permutation of the base's (pf_hide 0's; 7's for 15), and no flipped pair reaches a common element
                     * either writes */
                    const Rec& base = pfh == 15 ? ref15 : ref;
                    std::vector<std::string> a = r.lane[0], bb = base.lane[0];
                    std::sort(a.begin(), a.end());
                    std::sort(bb.begin(), bb.end());
                    REQUIRE(a == bb);
                    const int X = r.marks - base.marks;
                    CHECK_EQ(base.whole10 - r.whole10, X);   /* each a mark wait in place of a whole-lane wait */
                    int flipped = 0, clash = 0;
                    {
                        std::map<std::string, std::vector<size_t>> pos;
                        for (size_t x = 0; x < base.lane[0].size(); ++x) pos[base.lane[0][x]].push_back(x);
                        std::map<std::string, size_t> seen;
                        std::vector<size_t> was(r.lane[0].size());
                        for (size_t x = 0; x < r.lane[0].size(); ++x) was[x] = pos[r.lane[0][x]][seen[r.lane[0][x]]++];
                        auto writes = [](const RecOp* o, rad_buf h) {
                            return !o || !o->uses_declared || std::find(o->writes.begin(), o->writes.end(), h) != o->writes.end();
                        };
                        for (size_t x = 0; x < was.size(); ++x)
                            for (size_t y = x + 1; y < was.size(); ++y) {
                                if (was[x] < was[y]) continue;
                                ++flipped;
                                const RecIssue& ix = c.issues[r.at0[x]];
                                const RecIssue& iy = c.issues[r.at0[y]];
                                const RecOp* ox = b.op_of(ix.op);
                                const RecOp* oy = b.op_of(iy.op);
                                bool meet = false;
                                for (const RadOperand& p1 : ix.opd)
                                    for (const RadOperand& q1 : iy.opd) {
                                        rad_buf bp = 0, bq = 0;
                                        int64_t pl = 0, ph = 0, ql = 0, qh = 0;
                                        if (reach(b, p1, &bp, &pl, &ph) && reach(b, q1, &bq, &ql, &qh) && bp == bq && pl < qh && ql < ph &&
                                            (writes(ox, bp) || writes(oy, bp)))
                                            meet = true;
                                    }
                                clash += meet;
                            }
                        CHECK_EQ(clash, 0);
                        if (T == 4096) {
                            CHECK(X > 0);
                            CHECK(flipped > 0);
                            moved_k2 += X;
                        } else {
                            CHECK_EQ(X, 0);   /* K 4: the delta net runs whole; nothing moves */
                            CHECK(r.lane[0] == base.lane[0]);
                        }
                    }
                    fprintf(stderr, "    mxa: T %lld moe_pair %d rank %d pf_hide %d: delta-net layers moved %d, lane-0 pairs flipped %d "
                                    "(%d reach a common element), mark waits %d (base %d), whole 1->0 joins %d (base %d)\n",
                            (long long)T, pair, rank, pfh, X, flipped, clash, r.marks, base.marks, r.whole10, base.whole10);
                }
            }
    CHECK(moved_k2 > 0);
    unsetenv("RADIANCE_FN4_SPHC");
    unsetenv("RADIANCE_FN4_P2X");
    unsetenv("RADIANCE_FN4_GATHER_INV");
}

/* PF probe CGB (Qwen loop round 90; RADIANCE_FN4_CGB=1 declares, sp_route bits 65536 / 131072 / 262144; WRONG BYTES, timing
 * only): the codes gather's upper bound. A 4,096-row step (K 2) under hc_sp 2 + P2S (moe_pair 1), ranks 0 / 3, at sp_route 0
 * twice (control) and 65536 / 196608 / 327680 / 458752: no race, no failed step; lane 0 = today's list word for word; lane 1 =
 * today's list except X of its all_gather_rows over a_x.x, each now the probe's op over the scratch at offset 0 with a piece's
 * rows and numel = rows x n_embd (65536, 327680) or x cgb_w (196608, 458752); X the same at both widths, > 0, and larger with
 * 262144 (the attention mixers too). cgb_w = the codes row (n_embd / 2 + n_embd / 64 + 2 x value heads, padded to 32 words).
 * The ADD form (524288; + 131072 = 32 words; + 262144 attention too): lane 1 = today's list with X dummy gathers inserted, each
 * right after a real gather of a_x.x, over the scratch at numel = rows x (n_embd - cgb_w) / x 32; lane 0 word for word.
 * NEGATIVE CONTROLS: without RADIANCE_FN4_CGB the declare has no probe op or scratch and the switch refuses 65536 and 524288;
 * with it, 131072 alone, 65536 + 524288 and a value past 2097151 (1048575 until lever PSPU, round 94) are refused. */
TEST(flashnext_cgb_probe_moves_only_mixer_gathers_onto_the_scratch_and_no_race) {
    setenv("RADIANCE_FN4_SPHC", "1", 1);
    setenv("RADIANCE_FN4_P2X", "1", 1);
    setenv("RADIANCE_FN4_GATHER_INV", "1", 1);
    MetaKV mk = q4_small();
    const RadModelMeta& meta = *mk.meta();
    const int64_t T = 4096;
    auto decl = [&](RadBuilder& b, int rank) {
        b.encs = { { "draft_head", u2_head() } };
        RadBuildCtx ctx = q4_ctx(rank, 4);
        ctx.max_tok = T;
        ctx.max_mixed_tok = 2048;
        return stderr_of_rc([&] { return qwen4exp_fp8::declare(&b, &meta, &ctx); });
    };
    auto unpin = [](qwen4exp_fp8::Model& m) {
        rad_dev_free(m.pipe_cu_h, RAD_MEM_HOST_PINNED);
        m.pipe_cu_h = nullptr;
        m.pipe_cu_tried = false;
    };
    unsetenv("RADIANCE_FN4_CGB");
    {   /* NEGATIVE CONTROL: unset = nothing declared, the bit refused */
        RadBuilder b;
        REQUIRE_EQ(decl(b, 0), RAD_OK);
        qwen4exp_fp8::Model& m = qwen4exp_fp8::g_model[0];
        CHECK(m.sp_on);
        CHECK_EQ(m.sp_agc, 0u);
        CHECK_EQ(m.sp_agc2, 0u);
        CHECK_EQ(m.b_cgb, 0u);
        CHECK_EQ(qwen4exp_fp8::fn4_switch_impl("sp_route", 65536), -1);
        CHECK_EQ(qwen4exp_fp8::fn4_switch_impl("sp_route", 524288), -1);
        unpin(m);
    }
    setenv("RADIANCE_FN4_CGB", "1", 1);
    CHECK_EQ(qwen4exp_fp8::fn4_switch_impl("sp_route", 131072), -1);
    CHECK_EQ(qwen4exp_fp8::fn4_switch_impl("sp_route", 65536 + 524288), -1);
    CHECK_EQ(qwen4exp_fp8::fn4_switch_impl("sp_route", 2097152), -1);   /* round 96: 2097152 = lever QCG, refused without RADIANCE_FN4_QCG */
    CHECK_EQ(qwen4exp_fp8::fn4_switch_impl("sp_route", 4194304), -1);   /* round 99: 4194304 = lever QCM, refused without RADIANCE_FN4_QCG */
    CHECK_EQ(qwen4exp_fp8::fn4_switch_impl("sp_route", 8388608), -1);   /* past the range 0..8388607 (round 99) */
    CHECK_EQ(qwen4exp_fp8::fn4_switch_impl("sp_route", 0), 1);
    auto sig = [](const RadBuilder& b, const RecIssue& i) {
        const RecOp* o = b.op_of(i.op);
        std::string t = (o ? o->op : "<null>") + " n" + std::to_string(i.n);
        for (const RadOperand& d : i.opd)
            t += " " + std::to_string((int)d.kind) + ":" + std::to_string(d.handle) + "@" + std::to_string(d.offset) + "x" +
                 std::to_string(d.rows);
        return t;
    };
    int xg = -1, xa = -1;
    for (int rank = 0; rank < 4; rank += 3) {
        std::vector<std::string> ref0;
        std::vector<RecIssue> ref1;
        bool have = false;
        for (int sr : { 0, 0, 65536, 196608, 327680, 458752, 524288, 655360, 786432, 917504 }) {
            RadBuilder b;
            REQUIRE_EQ(decl(b, rank), RAD_OK);
            qwen4exp_fp8::Model& m = qwen4exp_fp8::g_model[rank];
            REQUIRE(m.pipe_on);
            REQUIRE(m.sp_on);
            REQUIRE(m.sp_agc != 0 && m.sp_agc2 != 0 && m.sp_agc3 != 0 && m.sp_agc4 != 0 && m.b_cgb != 0);
            const int64_t D = m.g.n_embd;
            CHECK_EQ(m.cgb_w, (D / 2 + D / 64 + 2 * m.gcfg.n_head_v_all + 31) / 32 * 32);
            CHECK(m.cgb_w % 32 == 0 && m.cgb_w < D);
            qwen4exp_fp8::fn4_sp_flag().store(2);
            qwen4exp_fp8::fn4_pair_flag().store(1);
            REQUIRE_EQ(qwen4exp_fp8::fn4_switch_impl("sp_route", sr), 1);
            const auto pf = kit(b, {}, { T }, T);
            const auto v = run_passes(b, qwen4exp_fp8::step, { pf.get() }, rank, 4);
            qwen4exp_fp8::fn4_sproute_flag().store(0);
            qwen4exp_fp8::fn4_pair_flag().store(0);
            qwen4exp_fp8::fn4_sp_flag().store(0);
            CHECK_PASSES(b, v);
            const RadCtx& c = *v[0];
            CHECK(c.step_fail.empty());
            CHECK_EQ(races(b, c), 0);
            std::vector<std::string> l0;
            std::vector<RecIssue> l1;
            for (const RecIssue& i : c.issues) {
                if ((i.lane & 1) == 0) l0.push_back(sig(b, i));
                else l1.push_back(i);
            }
            unpin(m);
            if (!have) { ref0 = l0; ref1 = l1; have = true; continue; }
            CHECK(l0 == ref0);   /* lane 0: today's ops in today's order, every arm */
            if (sr & 524288) {   /* the ADD form: today's list with the dummies inserted, each right after a real gather of a_x.x */
                const int64_t W = (sr & 131072) ? 32 : D - m.cgb_w;
                const rad_op dop = (sr & 131072) ? m.sp_agc4 : m.sp_agc3;
                std::vector<RecIssue> rest;
                int X = 0, bad = 0;
                for (size_t x = 0; x < l1.size(); ++x) {
                    const RecIssue& now = l1[x];
                    if (now.op != dop) { rest.push_back(now); continue; }
                    ++X;
                    const RecIssue* prev = x ? &l1[x - 1] : nullptr;
                    const bool ok = prev && prev->op == m.sp_ag && !prev->opd.empty() && prev->opd[0].handle == m.a_x.x &&
                                    !now.opd.empty() && now.opd[0].handle == m.b_cgb && now.opd[0].offset == 0 &&
                                    now.opd[0].rows == prev->opd[0].rows && now.n == now.opd[0].rows * W;
                    bad += !ok;
                }
                REQUIRE_EQ(rest.size(), ref1.size());
                for (size_t x = 0; x < rest.size(); ++x) bad += sig(b, rest[x]) != sig(b, ref1[x]);
                CHECK_EQ(bad, 0);
                CHECK_EQ(X, (sr & 262144) ? xa : xg);   /* the same sites as the scratch form */
                fprintf(stderr, "    cgb: rank %d sp_route %d (ADD): %d dummy gathers of %lld words inserted, %zu lane-1 issues (%d other "
                                "changes)\n", rank, sr, X, (long long)W, l1.size(), bad);
                continue;
            }
            REQUIRE_EQ(l1.size(), ref1.size());
            const bool wide = (sr & 131072) != 0;
            const int64_t W = wide ? m.cgb_w : D;
            int X = 0, bad = 0;
            for (size_t x = 0; x < l1.size(); ++x) {
                if (sig(b, l1[x]) == sig(b, ref1[x])) continue;
                const RecIssue& was = ref1[x];
                const RecIssue& now = l1[x];
                const bool was_ag = was.op == m.sp_ag && !was.opd.empty() && was.opd[0].handle == m.a_x.x;
                const bool now_cg = now.op == (wide ? m.sp_agc2 : m.sp_agc) && !now.opd.empty() && now.opd[0].handle == m.b_cgb &&
                                    now.opd[0].offset == 0 && now.opd[0].rows > 0 && now.opd[0].rows <= m.pass_rows &&
                                    now.n == now.opd[0].rows * W && was.n == now.opd[0].rows * D;
                if (was_ag && now_cg) ++X; else ++bad;
            }
            CHECK_EQ(bad, 0);
            if (sr == 0) CHECK_EQ(X, 0);   /* control */
            if (sr == 65536 || sr == 196608) { CHECK(X > 0); if (xg < 0) xg = X; CHECK_EQ(X, xg); }
            if (sr == 327680 || sr == 458752) { CHECK(X > xg); if (xa < 0) xa = X; CHECK_EQ(X, xa); }
            fprintf(stderr, "    cgb: rank %d sp_route %d: %d of %zu lane-1 issues moved onto the scratch at %lld words (%d other changes)\n",
                    rank, sr, X, l1.size(), (long long)W, bad);
        }
    }
    CHECK(xg > 0);
    CHECK(xa > xg);
    unsetenv("RADIANCE_FN4_CGB");
    unsetenv("RADIANCE_FN4_SPHC");
    unsetenv("RADIANCE_FN4_P2X");
    unsetenv("RADIANCE_FN4_GATHER_INV");
}

/* qfn-on-ds lever PSP (Qwen loop round 19): sp_route bit 512 lets a pipelined step's PARTIAL last piece take SP, so P2S pairs it
 * with the full piece before it. A 2,560-row step of one sequence = a 2,048-row piece + a 512-row partial one, at moe_pair 1
 * under hc_sp 2: at sp_route 0 (control) the partial piece keeps today's whole forms (two routed passes, 2,048 + 512 rows; no
 * read pinned to 512 rows); at 512 one joint routed pass of 2,560 rows, more reduce-scatters (the partial piece's own), and
 * its connection reads through the SP-serial twin pinned to the piece's tiles (kc_rows 512: the K split reading it whole
 * gives). Every operand fits its buffer and no step fails at both. RADIANCE_FN4_SPSERIAL=1 declares the twins (BEST's start);
 * without them the bit changes nothing (third arm). */
TEST(flashnext_psp_pairs_a_partial_last_piece_under_hc_sp_2) {
    setenv("RADIANCE_FN4_SPHC", "1", 1);
    setenv("RADIANCE_FN4_P2X", "1", 1);
    setenv("RADIANCE_FN4_GATHER_INV", "1", 1);
    MetaKV mk = q4_small();
    const RadModelMeta& meta = *mk.meta();
    int64_t rs0 = -1, g0 = -1;
    for (int arm : { 0, 1, 2 }) {   /* 0: sp_route 0; 1: sp_route 512; 2: 512 without the SP-serial twins */
        if (arm == 2) unsetenv("RADIANCE_FN4_SPSERIAL"); else setenv("RADIANCE_FN4_SPSERIAL", "1", 1);
        for (int rank = 0; rank < 4; ++rank) {
            RadBuilder b;
            b.encs = { { "draft_head", u2_head() } };
            RadBuildCtx ctx = q4_ctx(rank, 4);
            ctx.max_tok = 8192;
            ctx.max_mixed_tok = 2048;
            REQUIRE_EQ(stderr_of_rc([&] { return qwen4exp_fp8::declare(&b, &meta, &ctx); }), RAD_OK);
            qwen4exp_fp8::Model& m = qwen4exp_fp8::g_model[rank];
            CHECK(m.pipe_on);
            CHECK(m.sp_on);
            qwen4exp_fp8::fn4_sp_flag().store(2);
            qwen4exp_fp8::fn4_pair_flag().store(1);
            qwen4exp_fp8::fn4_sproute_flag().store(arm == 0 ? 0 : 512);
            const auto pf = kit(b, {}, { 2560 }, 8192);
            const auto v = run_passes(b, qwen4exp_fp8::step, { pf.get() }, rank, 4);
            qwen4exp_fp8::fn4_sproute_flag().store(0);
            qwen4exp_fp8::fn4_pair_flag().store(0);
            qwen4exp_fp8::fn4_sp_flag().store(0);
            CHECK_PASSES(b, v);
            const RadCtx& c = *v[0];
            CHECK(c.step_fail.empty());
            int64_t g2048 = 0, g512 = 0, g2560 = 0, g_other = 0, rs = 0, kc512 = 0;
            for (const RecIssue& i : c.issues) {
                const RecOp* o = b.op_of(i.op);
                if (!o) continue;
                const bool routed = o->op.rfind("moe_gemm", 0) == 0 || o->op.rfind("moe_exl3", 0) == 0;
                if (routed && o->op.find("shexp") == std::string::npos) {
                    if (i.n == 2048) ++g2048; else if (i.n == 512) ++g512; else if (i.n == 2560) ++g2560; else ++g_other;
                }
                if (o->op == "reduce_scatter_rows") ++rs;
                if (o->op == "hc_read")
                    for (const RecParam& q : o->p) if (q.key == "kc_rows" && q.ival == 512) ++kc512;
            }
            rad_dev_free(m.pipe_cu_h, RAD_MEM_HOST_PINNED);
            m.pipe_cu_h = nullptr;
            m.pipe_cu_tried = false;
            CHECK_EQ(g_other, 0);
            if (arm != 1) {             /* today's forms: two routed passes a layer, no read pinned to the partial piece */
                CHECK(g2048 > 0);
                CHECK_EQ(g512, g2048);
                CHECK_EQ(g2560, 0);
                CHECK_EQ(kc512, 0);
                if (arm == 0) { rs0 = rs; g0 = g2048; } else { CHECK_EQ(rs, rs0); CHECK_EQ(g2048, g0); }
            } else {                    /* PSP: one joint pass a layer, the partial piece's reduce-scatters, its pinned reads */
                CHECK_EQ(g2048, 0);
                CHECK_EQ(g512, 0);
                CHECK_EQ(g2560, g0);
                CHECK(rs > rs0);
                CHECK(kc512 > 0);
            }
        }
    }
    unsetenv("RADIANCE_FN4_SPSERIAL");
    unsetenv("RADIANCE_FN4_SPHC");
    unsetenv("RADIANCE_FN4_P2X");
    unsetenv("RADIANCE_FN4_GATHER_INV");
}

/* The same lever at an odd piece count: a 5,120-row step = 2,048 + 2,048 + a 1,024-row partial piece. Control: the step leaves the
 * hc_sp 2 order (a partial piece), no joint pass (P2S takes even counts only), three routed passes a layer. PSP: the pair (0, 1)
 * in one 4,096-row pass and the partial piece single in the SP order, its reads pinned to 1,024 rows. */
TEST(flashnext_psp_pairs_the_full_pieces_of_an_odd_step_and_keeps_the_last_single) {
    setenv("RADIANCE_FN4_SPHC", "1", 1);
    setenv("RADIANCE_FN4_P2X", "1", 1);
    setenv("RADIANCE_FN4_GATHER_INV", "1", 1);
    setenv("RADIANCE_FN4_SPSERIAL", "1", 1);
    MetaKV mk = q4_small();
    const RadModelMeta& meta = *mk.meta();
    int64_t rs0 = -1, g0 = -1;
    for (int arm : { 0, 1 })
        for (int rank = 0; rank < 4; ++rank) {
            RadBuilder b;
            b.encs = { { "draft_head", u2_head() } };
            RadBuildCtx ctx = q4_ctx(rank, 4);
            ctx.max_tok = 8192;
            ctx.max_mixed_tok = 2048;
            REQUIRE_EQ(stderr_of_rc([&] { return qwen4exp_fp8::declare(&b, &meta, &ctx); }), RAD_OK);
            qwen4exp_fp8::Model& m = qwen4exp_fp8::g_model[rank];
            qwen4exp_fp8::fn4_sp_flag().store(2);
            qwen4exp_fp8::fn4_pair_flag().store(1);
            qwen4exp_fp8::fn4_sproute_flag().store(arm ? 512 : 0);
            const auto pf = kit(b, {}, { 5120 }, 8192);
            const auto v = run_passes(b, qwen4exp_fp8::step, { pf.get() }, rank, 4);
            qwen4exp_fp8::fn4_sproute_flag().store(0);
            qwen4exp_fp8::fn4_pair_flag().store(0);
            qwen4exp_fp8::fn4_sp_flag().store(0);
            CHECK_PASSES(b, v);
            const RadCtx& c = *v[0];
            CHECK(c.step_fail.empty());
            int64_t g2048 = 0, g1024 = 0, g4096 = 0, g_other = 0, rs = 0, kc1024 = 0;
            for (const RecIssue& i : c.issues) {
                const RecOp* o = b.op_of(i.op);
                if (!o) continue;
                const bool routed = o->op.rfind("moe_gemm", 0) == 0 || o->op.rfind("moe_exl3", 0) == 0;
                if (routed && o->op.find("shexp") == std::string::npos) {
                    if (i.n == 2048) ++g2048; else if (i.n == 1024) ++g1024; else if (i.n == 4096) ++g4096; else ++g_other;
                }
                if (o->op == "reduce_scatter_rows") ++rs;
                if (o->op == "hc_read")
                    for (const RecParam& q : o->p) if (q.key == "kc_rows" && q.ival == 1024) ++kc1024;
            }
            rad_dev_free(m.pipe_cu_h, RAD_MEM_HOST_PINNED);
            m.pipe_cu_h = nullptr;
            m.pipe_cu_tried = false;
            CHECK_EQ(g_other, 0);
            if (!arm) {
                CHECK(g2048 > 0);
                CHECK_EQ(g2048, 2 * g1024);
                CHECK_EQ(g4096, 0);
                CHECK_EQ(kc1024, 0);
                rs0 = rs; g0 = g1024;
            } else {
                CHECK_EQ(g2048, 0);
                CHECK_EQ(g4096, g0);
                CHECK_EQ(g1024, g0);
                CHECK(rs > rs0);
                CHECK(kc1024 > 0);
            }
        }
    unsetenv("RADIANCE_FN4_SPSERIAL");
    unsetenv("RADIANCE_FN4_SPHC");
    unsetenv("RADIANCE_FN4_P2X");
    unsetenv("RADIANCE_FN4_GATHER_INV");
}

/* qfn-on-ds lever PSPU (Qwen loop round 94, QUEUE Q192; sp_route bit 1048576 with 512): PSP also at a partial piece whose rows
 * are not a multiple of four. A 3,887-row step = 2,048 + 1,839 (the 64k cold prompt's last chunk at 8,192 / span 4), moe_pair 1,
 * hc_sp 2, the SP-serial twins declared, every rank: at 512 (control) the partial piece stays whole (two routed passes a layer,
 * 2,048 + 1,839 rows; no read pinned to its 15 tiles); at 512 + 1048576 one joint routed pass of 3,887 rows, the partial
 * piece's reduce-scatters of 1,839 rows, and its connection reads through the twin pinned to kc_rows 1,920 on THIS rank's
 * quarter -- the collectives' own shard: 460 rows on ranks 0-2, 459 on rank 3, starting at 2,048 + 460 r. NEGATIVE CONTROLS:
 * 1048576 without 512 = the control's issue list word for word; a 2,307-row step (2,048 + 259: quarters 65 x 3 + 64) at
 * 512 + 1048576 = its 512 list word for word (the last rank's part not > 64 rows); a 2,560-row step (2,048 + 512, an even
 * split) at 512 + 1048576 = its 512 list word for word (PSPU acts only where PSP's even rule refused). No step fails. */
TEST(flashnext_pspu_takes_an_uneven_partial_piece_at_the_collectives_quarters) {
    setenv("RADIANCE_FN4_SPHC", "1", 1);
    setenv("RADIANCE_FN4_P2X", "1", 1);
    setenv("RADIANCE_FN4_GATHER_INV", "1", 1);
    setenv("RADIANCE_FN4_SPSERIAL", "1", 1);
    MetaKV mk = q4_small();
    const RadModelMeta& meta = *mk.meta();
    auto sig = [](const RadBuilder& b, const RecIssue& i) {
        const RecOp* o = b.op_of(i.op);
        std::string t = (o ? o->op : "<null>") + " n" + std::to_string(i.n);
        for (const RadOperand& d : i.opd)
            t += " " + std::to_string((int)d.kind) + ":" + std::to_string(d.handle) + "@" + std::to_string(d.offset) + "x" +
                 std::to_string(d.rows);
        return t;
    };
    struct Out { std::vector<std::string> s; int64_t g2048 = 0, gpart = 0, gjoint = 0, g_other = 0, rs = 0, rs_part = 0, kc = 0,
                 kc_bad = 0; bool ok = false; };
    auto run = [&](int rank, int64_t T, int sr) {
        Out o;
        RadBuilder b;
        b.encs = { { "draft_head", u2_head() } };
        RadBuildCtx ctx = q4_ctx(rank, 4);
        ctx.max_tok = 8192;
        ctx.max_mixed_tok = 2048;
        const int drc = stderr_of_rc([&] { return qwen4exp_fp8::declare(&b, &meta, &ctx); });
        CHECK_EQ(drc, RAD_OK);
        if (drc != RAD_OK) return o;
        qwen4exp_fp8::Model& m = qwen4exp_fp8::g_model[rank];
        CHECK(m.pipe_on && m.sp_on);
        CHECK_EQ(m.pass_rows, (int64_t)2048);
        if (!m.pipe_on || !m.sp_on || m.pass_rows != 2048) return o;
        const int64_t R = m.pass_rows, P = T - R, D = m.g.n_embd;
        const int64_t q = (P + 3) / 4, lo = R + (int64_t)rank * q, nq = rank < 3 ? q : P - 3 * q;
        const int64_t kc = 128 * ((P + 127) / 128), HN = m.hccfg.hc * D;
        qwen4exp_fp8::fn4_sp_flag().store(2);
        qwen4exp_fp8::fn4_pair_flag().store(1);
        qwen4exp_fp8::fn4_sproute_flag().store(sr);
        const auto pf = kit(b, {}, { (int)T }, 8192);
        const auto v = run_passes(b, qwen4exp_fp8::step, { pf.get() }, rank, 4);
        qwen4exp_fp8::fn4_sproute_flag().store(0);
        qwen4exp_fp8::fn4_pair_flag().store(0);
        qwen4exp_fp8::fn4_sp_flag().store(0);
        CHECK_PASSES(b, v);
        const RadCtx& c = *v[0];
        CHECK(c.step_fail.empty());
        for (const RecIssue& i : c.issues) {
            o.s.push_back(sig(b, i));
            const RecOp* op = b.op_of(i.op);
            if (!op) continue;
            const bool routed = op->op.rfind("moe_gemm", 0) == 0 || op->op.rfind("moe_exl3", 0) == 0;
            if (routed && op->op.find("shexp") == std::string::npos) {
                if (i.n == R) ++o.g2048; else if (i.n == P) ++o.gpart; else if (i.n == T) ++o.gjoint; else ++o.g_other;
            }
            if (op->op == "reduce_scatter_rows") { ++o.rs; if (i.n == P * D) ++o.rs_part; }
            if (op->op == "hc_read")
                for (const RecParam& p : op->p)
                    if (p.key == "kc_rows" && p.ival == kc) {
                        ++o.kc;
                        /* this rank's quarter of the partial piece, the collectives' shard */
                        if (!(i.n == nq && !i.opd.empty() && i.opd[0].rows == nq && i.opd[0].offset == lo * HN)) ++o.kc_bad;
                    }
        }
        rad_dev_free(m.pipe_cu_h, RAD_MEM_HOST_PINNED);
        m.pipe_cu_h = nullptr;
        m.pipe_cu_tried = false;
        o.ok = true;
        return o;
    };
    const int kU = 1048576;
    for (int rank = 0; rank < 4; ++rank) {
        const Out a = run(rank, 3887, 512), u = run(rank, 3887, 512 + kU), n = run(rank, 3887, kU);
        REQUIRE(a.ok && u.ok && n.ok);
        CHECK_EQ(a.g_other, 0);
        CHECK_EQ(u.g_other, 0);
        /* control: two routed passes a layer, nothing pinned to the partial piece's tiles */
        CHECK(a.g2048 > 0);
        CHECK_EQ(a.gpart, a.g2048);
        CHECK_EQ(a.gjoint, 0);
        CHECK_EQ(a.kc, 0);
        CHECK_EQ(a.rs_part, 0);
        /* PSPU: one joint pass a layer, the partial piece's own reduce-scatters, its quarter's pinned reads */
        CHECK_EQ(u.g2048, 0);
        CHECK_EQ(u.gpart, 0);
        CHECK_EQ(u.gjoint, a.g2048);
        CHECK(u.rs > a.rs);
        CHECK(u.rs_part > 0);
        CHECK(u.kc > 0);
        CHECK_EQ(u.kc_bad, 0);
        /* negative control: the bit without PSP's 512 changes nothing */
        CHECK(n.s == a.s);
        fprintf(stderr, "    pspu: rank %d 3,887 rows: control %lld + %lld routed passes, %lld RS; PSPU %lld joint passes, %lld RS (%lld of the "
                        "1,839-row piece), %lld reads at kc_rows 1,920 on the rank's %lld rows\n",
                rank, (long long)a.g2048, (long long)a.gpart, (long long)a.rs, (long long)u.gjoint, (long long)u.rs,
                (long long)u.rs_part, (long long)u.kc, (long long)(rank < 3 ? 460 : 459));
        for (int64_t T : { (int64_t)2307, (int64_t)2560 }) {   /* the 64-row floor; an even split */
            const Out c0 = run(rank, T, 512), c1 = run(rank, T, 512 + kU);
            REQUIRE(c0.ok && c1.ok);
            CHECK(c1.s == c0.s);
            if (T == 2307) CHECK_EQ(c0.gjoint, 0);   /* PSP keeps 259 rows whole, and so does PSPU (64 rows on rank 3) */
            if (T == 2560) CHECK(c0.gjoint > 0);     /* PSP's even case: already SP, PSPU changes nothing */
        }
    }
    unsetenv("RADIANCE_FN4_SPSERIAL");
    unsetenv("RADIANCE_FN4_SPHC");
    unsetenv("RADIANCE_FN4_P2X");
    unsetenv("RADIANCE_FN4_GATHER_INV");
}

/* qfn-on-ds lever TIP (Qwen loop round 21): a prompt's tail snapshot at the start of the step's LAST PIECE, taken inside the
 * step (rad_tip_set names the row). Every state op of the step -- each delta-net layer's convolution, solve and scan, the
 * PLE's ids and convolution -- runs [0, row) and [row, T) in two launches, and each of its state rows is staged exactly once
 * BETWEEN them (the issue before the stage call is the first launch's last op at `row` rows; the next of that op kind runs
 * T - row rows); every other issue is the control's (row 0). At 2,560 rows (two pieces) the delta net takes its piece path
 * (staged after piece 0's scan), at 5,120 (three pieces) the split. Negative control: a row that is not a piece start fails
 * the step; the hooks refuse without RADIANCE_FN4_TIP's declare (tip_free -1 on a model with no pipelined step: not here). */
namespace tipt {
struct St { int group, layer; size_t at; };
std::vector<St> st;
int cb(void*, int g, int l, void* s) { st.push_back({ g, l, ((RadCtx*)s)->issues.size() }); return 0; }
}  // namespace tipt
TEST(flashnext_tip_stages_every_state_row_between_its_ops_two_launches) {
    setenv("RADIANCE_FN4_TIP", "1", 1);
    setenv("RADIANCE_FN4_SPHC", "1", 1);
    setenv("RADIANCE_FN4_P2X", "1", 1);
    setenv("RADIANCE_FN4_GATHER_INV", "1", 1);
    setenv("RADIANCE_FN4_SPSERIAL", "1", 1);
    MetaKV mk = q4_small();
    const RadModelMeta& meta = *mk.meta();
    for (int64_t T : { 2560, 5120 }) {
        const int64_t row = (T - 1) / 2048 * 2048;
        std::map<std::pair<std::string, int64_t>, int64_t> ctl;
        for (int arm : { 0, 1, 2 }) {   /* 0: no row; 1: the last piece's start; 2: a row inside a piece (refused) */
            const int rank = 1;
            RadBuilder b;
            b.encs = { { "draft_head", u2_head() } };
            RadBuildCtx ctx = q4_ctx(rank, 4);
            ctx.max_tok = 8192;
            ctx.max_mixed_tok = 2048;
            REQUIRE_EQ(stderr_of_rc([&] { return qwen4exp_fp8::declare(&b, &meta, &ctx); }), RAD_OK);
            qwen4exp_fp8::Model& m = qwen4exp_fp8::g_model[rank];
            REQUIRE(m.pipe_on);
            int fg[8];
            const int nf = qwen4exp_fp8::tip_free(rank, fg, 8);
            CHECK(nf >= 0);
            if (m.qsacfg.kv_tail) { CHECK_EQ(nf, 1); CHECK_EQ(fg[0], (int)m.qsacfg.kv_tail); }
            qwen4exp_fp8::fn4_sp_flag().store(2);
            qwen4exp_fp8::fn4_pair_flag().store(1);
            qwen4exp_fp8::fn4_sproute_flag().store(512);
            tipt::st.clear();
            if (arm) CHECK_EQ(qwen4exp_fp8::tip_set(rank, arm == 1 ? row : row + 1000, &tipt::cb, nullptr), 1);
            const auto pf = kit(b, {}, { (int)T }, 8192);
            const auto v = run_passes(b, qwen4exp_fp8::step, { pf.get() }, rank, 4);
            CHECK_EQ(qwen4exp_fp8::tip_set(rank, 0, nullptr, nullptr), 1);
            qwen4exp_fp8::fn4_sproute_flag().store(0);
            qwen4exp_fp8::fn4_pair_flag().store(0);
            qwen4exp_fp8::fn4_sp_flag().store(0);
            rad_dev_free(m.pipe_cu_h, RAD_MEM_HOST_PINNED);
            m.pipe_cu_h = nullptr;
            m.pipe_cu_tried = false;
            const RadCtx& c = *v[0];
            if (arm == 2) {                                   /* the negative control */
                CHECK(!c.step_fail.empty());
                CHECK(c.step_fail.find("lever TIP") != std::string::npos);
                CHECK(tipt::st.empty());
                continue;
            }
            CHECK_PASSES(b, v);
            CHECK(c.step_fail.empty());
            int64_t n_gdn = 0;
            for (const auto& l : m.layers) n_gdn += l.full ? 0 : 1;
            REQUIRE(n_gdn > 0);
            auto opname = [&](size_t i) { const RecOp* o = b.op_of(c.issues[i].op); return o ? o->op : std::string("?"); };
            static const char* kState[] = { "gdn_conv_prep", "gdn_kkt_solve", "gdn_chunk_scan", "ngram_ids", "ple_conv" };
            auto state_op = [&](const std::string& o) { for (const char* k : kState) if (o == k) return true; return false; };
            std::map<std::pair<std::string, int64_t>, int64_t> other;
            int64_t at_row = 0, at_rest = 0;
            for (size_t i = 0; i < c.issues.size(); ++i) {
                const std::string o = opname(i);
                if (state_op(o)) { at_row += c.issues[i].n == row; at_rest += c.issues[i].n == T - row; continue; }
                ++other[{ o, c.issues[i].n }];
            }
            if (arm == 0) {
                CHECK(tipt::st.empty());
                ctl = other;
                continue;
            }
            CHECK(other == ctl);                               /* nothing but the state ops changed */
            /* every delta-net layer's state and window, the PLE's two windows: once each */
            const int64_t want = 2 * n_gdn + (m.ple_layer >= 0 ? 2 : 0);
            CHECK_EQ((int64_t)tipt::st.size(), want);
            std::map<std::pair<int, int>, int> seen;
            for (const tipt::St& s : tipt::st) {
                ++seen[{ s.group, s.layer }];
                REQUIRE(s.at > 0 && s.at < c.issues.size());
                const std::string before = opname(s.at - 1);
                const bool gdn = s.group == (int)m.kv_state || s.group == (int)m.kv_conv;
                if (gdn) CHECK_EQ(before, std::string("gdn_chunk_scan"));
                else CHECK(before == "ngram_ids" || before == "ple_conv");
                CHECK_EQ(c.issues[s.at - 1].n, row);           /* the first launch, [0, row) */
                size_t j = s.at;
                while (j < c.issues.size() && opname(j) != (gdn ? std::string("gdn_conv_prep") : before)) ++j;
                REQUIRE(j < c.issues.size());
                CHECK_EQ(c.issues[j].n, T - row);              /* the next of its kind: the second launch, [row, T) */
            }
            for (const auto& kv : seen) CHECK_EQ(kv.second, 1);
            CHECK(at_row >= 3 * n_gdn);
            CHECK(at_rest >= 3 * n_gdn);
        }
    }
    unsetenv("RADIANCE_FN4_SPSERIAL");
    unsetenv("RADIANCE_FN4_SPHC");
    unsetenv("RADIANCE_FN4_P2X");
    unsetenv("RADIANCE_FN4_GATHER_INV");
    unsetenv("RADIANCE_FN4_TIP");
}

/* qwen-port/prefill-1130 qnewc lever TMG (sched_tail_inner 5): lever TIP's inside snapshot in a ONE-PASS prefill step (T <= the
 * pass rows: step_serial, or step_serial_sp's SP-serial parts) at a 64-aligned row -- a follow-up resumed in its cold last
 * piece runs the rest of it as one step with its tail inside. Every state op -- each delta-net layer's convolution, solve and
 * scan, the PLE's ids and convolution -- runs [0, row) and [row, T) in two launches with its state rows staged exactly once
 * BETWEEN them; every other issue is the control's (no row). 402 rows at 102,400 (row 256: the served shape, 146 rows after
 * it) and 1,024 rows (row 512), serial and SP-serial. Negative control: a row off the 64-row grid fails the step (lever TIP). */
TEST(flashnext_tmg_one_pass_step_stages_every_state_row_between_its_ops_two_launches) {
    setenv("RADIANCE_FN4_TIP", "1", 1);
    setenv("RADIANCE_FN4_SPHC", "1", 1);
    setenv("RADIANCE_FN4_P2X", "1", 1);
    setenv("RADIANCE_FN4_GATHER_INV", "1", 1);
    setenv("RADIANCE_FN4_SPSERIAL", "1", 1);
    MetaKV mk = q4_small();
    const RadModelMeta& meta = *mk.meta();
    int n_cases = 0;
    for (const auto& tr : std::vector<std::pair<int64_t, int64_t>>{ { 402, 256 }, { 1024, 512 } }) {
        std::map<std::pair<std::string, int64_t>, int64_t> ctl_sps[2];
        for (int sps : { 0, 1 }) {
            const int64_t T = tr.first, row = tr.second;
            std::map<std::pair<std::string, int64_t>, int64_t>& ctl = ctl_sps[sps];
            for (int arm : { 0, 1, 2 }) {   /* 0: no row; 1: the 64-aligned row; 2: a row off the 64 grid (refused) */
                const int rank = 1;
                RadBuilder b;
                b.encs = { { "draft_head", u2_head() } };
                RadBuildCtx ctx = q4_ctx(rank, 4);
                ctx.max_tok = 8192;
                ctx.max_mixed_tok = 2048;
                REQUIRE_EQ(stderr_of_rc([&] { return qwen4exp_fp8::declare(&b, &meta, &ctx); }), RAD_OK);
                qwen4exp_fp8::Model& m = qwen4exp_fp8::g_model[rank];
                REQUIRE(m.pipe_on);
                REQUIRE(T <= m.pass_rows);   /* one pass: not pipelined */
                qwen4exp_fp8::fn4_sp_flag().store(2);
                qwen4exp_fp8::fn4_pair_flag().store(1);
                qwen4exp_fp8::fn4_hcbi_flag().store(5);
                qwen4exp_fp8::fn4_spser_flag().store(sps);
                qwen4exp_fp8::fn4_sproute_flag().store(512 | 8192);
                tipt::st.clear();
                if (arm) CHECK_EQ(qwen4exp_fp8::tip_set(rank, arm == 1 ? row : row + 44, &tipt::cb, nullptr), 1);
                const auto pf = kit(b, {}, { (int)T }, 102400);
                pf->b.positions_h = pf->pos.data();
                const auto v = run_passes(b, qwen4exp_fp8::step, { pf.get() }, rank, 4);
                CHECK_EQ(qwen4exp_fp8::tip_set(rank, 0, nullptr, nullptr), 1);
                qwen4exp_fp8::fn4_sproute_flag().store(0);
                qwen4exp_fp8::fn4_spser_flag().store(0);
                qwen4exp_fp8::fn4_hcbi_flag().store(0);
                qwen4exp_fp8::fn4_pair_flag().store(0);
                qwen4exp_fp8::fn4_sp_flag().store(0);
                rad_dev_free(m.pipe_cu_h, RAD_MEM_HOST_PINNED);
                m.pipe_cu_h = nullptr;
                m.pipe_cu_tried = false;
                const RadCtx& c = *v[0];
                if (arm == 2) {                               /* the negative control */
                    CHECK(!c.step_fail.empty());
                    CHECK(c.step_fail.find("lever TIP") != std::string::npos);
                    CHECK(tipt::st.empty());
                    continue;
                }
                CHECK_PASSES(b, v);
                CHECK(c.step_fail.empty());
                int64_t n_gdn = 0;
                for (const auto& l : m.layers) n_gdn += l.full ? 0 : 1;
                REQUIRE(n_gdn > 0);
                auto opname = [&](size_t i) { const RecOp* o = b.op_of(c.issues[i].op); return o ? o->op : std::string("?"); };
                static const char* kState[] = { "gdn_conv_prep", "gdn_kkt_solve", "gdn_chunk_scan", "ngram_ids", "ple_conv" };
                auto state_op = [&](const std::string& o) { for (const char* k : kState) if (o == k) return true; return false; };
                std::map<std::pair<std::string, int64_t>, int64_t> other;
                int64_t at_row = 0, at_rest = 0;
                for (size_t i = 0; i < c.issues.size(); ++i) {
                    const std::string o = opname(i);
                    if (state_op(o)) { at_row += c.issues[i].n == row; at_rest += c.issues[i].n == T - row; continue; }
                    ++other[{ o, c.issues[i].n }];
                }
                if (arm == 0) {
                    CHECK(tipt::st.empty());
                    ctl = other;
                    continue;
                }
                CHECK(other == ctl);                           /* nothing but the state ops changed */
                const int64_t want = 2 * n_gdn + (m.ple_layer >= 0 ? 2 : 0);
                CHECK_EQ((int64_t)tipt::st.size(), want);
                std::map<std::pair<int, int>, int> seen;
                for (const tipt::St& s : tipt::st) {
                    ++seen[{ s.group, s.layer }];
                    REQUIRE(s.at > 0 && s.at < c.issues.size());
                    const std::string before = opname(s.at - 1);
                    const bool gdn = s.group == (int)m.kv_state || s.group == (int)m.kv_conv;
                    if (gdn) CHECK_EQ(before, std::string("gdn_chunk_scan"));
                    else CHECK(before == "ngram_ids" || before == "ple_conv");
                    CHECK_EQ(c.issues[s.at - 1].n, row);       /* the first launch, [0, row) */
                    size_t j = s.at;
                    while (j < c.issues.size() && opname(j) != (gdn ? std::string("gdn_conv_prep") : before)) ++j;
                    REQUIRE(j < c.issues.size());
                    CHECK_EQ(c.issues[j].n, T - row);          /* the next of its kind: the second launch, [row, T) */
                }
                for (const auto& kv : seen) CHECK_EQ(kv.second, 1);
                CHECK(at_row >= 3 * n_gdn);
                CHECK(at_rest >= 3 * n_gdn);
                ++n_cases;
            }
        }
        CHECK(!ctl_sps[0].empty());
        CHECK(ctl_sps[0] != ctl_sps[1]);   /* the SP-serial form ran at sp_serial 1 (its own issue list) */
    }
    CHECK_EQ(n_cases, 4);
    unsetenv("RADIANCE_FN4_SPSERIAL");
    unsetenv("RADIANCE_FN4_SPHC");
    unsetenv("RADIANCE_FN4_P2X");
    unsetenv("RADIANCE_FN4_GATHER_INV");
    unsetenv("RADIANCE_FN4_TIP");
}

/* QUEUE Q167 (Qwen loop round 86; FINDINGS DEV note 17:51: M7 arm B stopped at its first snapshot row, 'lever TIP: no pinned /
 * device memory for the snapshot row's bounds'): under RADIANCE_FN4_TIP_DECL=1 the bounds live in the declared b_pipe_cu (16
 * words, theirs [8, 13)), so a TIP step runs on a card that refuses every device allocation after bring-up, and it issues
 * exactly what the lazy form issues with room (op, rows) and stages the same state rows. Negative control: TIP_DECL unset, the
 * same refusing allocator fails the step with that line. b_pipe_cu's 16 words round to the same 256-byte unit as 4 / 6. */
TEST(flashnext_tip_decl_bounds_need_no_device_allocation) {
    setenv("RADIANCE_FN4_TIP", "1", 1);
    setenv("RADIANCE_FN4_SPHC", "1", 1);
    setenv("RADIANCE_FN4_P2X", "1", 1);
    setenv("RADIANCE_FN4_GATHER_INV", "1", 1);
    setenv("RADIANCE_FN4_SPSERIAL", "1", 1);
    MetaKV mk = q4_small();
    const RadModelMeta& meta = *mk.meta();
    const int64_t T = 5120, row = (T - 1) / 2048 * 2048;
    std::vector<std::pair<std::string, int64_t>> ref;
    size_t ref_st = 0;
    for (int arm : { 0, 1, 2 }) {   /* 0: lazy form, room (reference); 1: TIP_DECL, device refused; 2: lazy, device refused */
        const int rank = 1;
        if (arm == 1) setenv("RADIANCE_FN4_TIP_DECL", "1", 1);
        else unsetenv("RADIANCE_FN4_TIP_DECL");
        qwen4exp_fp8::TipRank& tr = qwen4exp_fp8::g_tipr[rank];
        if (tr.cu_d) rad_dev_free(tr.cu_d, RAD_MEM_DEVICE);
        if (tr.ring_h) rad_dev_free(tr.ring_h, RAD_MEM_HOST_PINNED);
        tr = qwen4exp_fp8::TipRank{};
        RadBuilder b;
        b.encs = { { "draft_head", u2_head() } };
        RadBuildCtx ctx = q4_ctx(rank, 4);
        ctx.max_tok = 8192;
        ctx.max_mixed_tok = 2048;
        REQUIRE_EQ(stderr_of_rc([&] { return qwen4exp_fp8::declare(&b, &meta, &ctx); }), RAD_OK);
        qwen4exp_fp8::Model& m = qwen4exp_fp8::g_model[rank];
        REQUIRE(m.pipe_on);
        CHECK_EQ(m.tip_decl, arm == 1);
        REQUIRE(m.b_pipe_cu != 0);
        qwen4exp_fp8::fn4_sp_flag().store(2);
        qwen4exp_fp8::fn4_pair_flag().store(1);
        qwen4exp_fp8::fn4_sproute_flag().store(512);
        tipt::st.clear();
        g_fake_refuse_device = arm != 0;
        CHECK_EQ(qwen4exp_fp8::tip_set(rank, row, &tipt::cb, nullptr), 1);
        const auto pf = kit(b, {}, { (int)T }, 8192);
        const auto v = run_passes(b, qwen4exp_fp8::step, { pf.get() }, rank, 4);
        g_fake_refuse_device = false;
        CHECK_EQ(qwen4exp_fp8::tip_set(rank, 0, nullptr, nullptr), 1);
        qwen4exp_fp8::fn4_sproute_flag().store(0);
        qwen4exp_fp8::fn4_pair_flag().store(0);
        qwen4exp_fp8::fn4_sp_flag().store(0);
        rad_dev_free(m.pipe_cu_h, RAD_MEM_HOST_PINNED);
        m.pipe_cu_h = nullptr;
        m.pipe_cu_tried = false;
        const RadCtx& c = *v[0];
        if (arm == 2) {                                   /* the negative control: today's lazy form on that card */
            CHECK(!c.step_fail.empty());
            CHECK(c.step_fail.find("no pinned / device memory") != std::string::npos);
            CHECK(tipt::st.empty());
            continue;
        }
        CHECK_PASSES(b, v);
        CHECK(c.step_fail.empty());
        auto opname = [&](size_t i) { const RecOp* o = b.op_of(c.issues[i].op); return o ? o->op : std::string("?"); };
        std::vector<std::pair<std::string, int64_t>> got;
        for (size_t i = 0; i < c.issues.size(); ++i) got.push_back({ opname(i), c.issues[i].n });
        CHECK(!tipt::st.empty());
        if (arm == 0) { ref = got; ref_st = tipt::st.size(); continue; }
        CHECK(got == ref);                                /* the same issues, op for op */
        CHECK_EQ(tipt::st.size(), ref_st);                /* the same state rows staged */
        CHECK(tr.cu_d == nullptr);                        /* no device allocation was made */
    }
    {   /* the next TIP case starts from no lazy state (arm 1 left 'tried' with no device copy) */
        qwen4exp_fp8::TipRank& tr = qwen4exp_fp8::g_tipr[1];
        if (tr.cu_d) rad_dev_free(tr.cu_d, RAD_MEM_DEVICE);
        if (tr.ring_h) rad_dev_free(tr.ring_h, RAD_MEM_HOST_PINNED);
        tr = qwen4exp_fp8::TipRank{};
    }
    unsetenv("RADIANCE_FN4_TIP_DECL");
    unsetenv("RADIANCE_FN4_SPSERIAL");
    unsetenv("RADIANCE_FN4_SPHC");
    unsetenv("RADIANCE_FN4_P2X");
    unsetenv("RADIANCE_FN4_GATHER_INV");
    unsetenv("RADIANCE_FN4_TIP");
}

/* qfn-on-ds lever TIF (Qwen loop round 23, sched_tail_inner 3): lever TIP's inside snapshot at a 64-aligned row INSIDE the step's
 * last piece (lever G's 256-grid tail), not only at a piece start. A two-piece step (2,048 + 512) splits piece 1's delta-net
 * state ops at the row (the piece path: conv / solve / scan over [2,048, row) then [row, T), the rows staged between them); a
 * three-piece step (2,048 + 2,048 + 1,024) splits its whole-T launches at the row as TIP does; the PLE's windows split at the
 * row. Every other issue is the no-row control's. Negative controls: a row inside the last piece off the 64 grid and a row
 * inside an earlier piece fail the step with the lever's reason and stage nothing. */
TEST(flashnext_tif_stages_a_row_inside_the_last_piece) {
    setenv("RADIANCE_FN4_TIP", "1", 1);
    setenv("RADIANCE_FN4_SPHC", "1", 1);
    setenv("RADIANCE_FN4_P2X", "1", 1);
    setenv("RADIANCE_FN4_GATHER_INV", "1", 1);
    setenv("RADIANCE_FN4_SPSERIAL", "1", 1);
    MetaKV mk = q4_small();
    const RadModelMeta& meta = *mk.meta();
    for (int64_t T : { 2560, 5120 }) {
        const int64_t L = (T - 1) / 2048 * 2048, row = L + 256;
        std::map<std::pair<std::string, int64_t>, int64_t> ctl;
        for (int arm : { 0, 1, 2, 3 }) {   /* 0: no row; 1: the TIF row; 2: off the 64 grid (refused); 3: in an earlier piece (refused) */
            const int rank = 1;
            RadBuilder b;
            b.encs = { { "draft_head", u2_head() } };
            RadBuildCtx ctx = q4_ctx(rank, 4);
            ctx.max_tok = 8192;
            ctx.max_mixed_tok = 2048;
            REQUIRE_EQ(stderr_of_rc([&] { return qwen4exp_fp8::declare(&b, &meta, &ctx); }), RAD_OK);
            qwen4exp_fp8::Model& m = qwen4exp_fp8::g_model[rank];
            REQUIRE(m.pipe_on);
            qwen4exp_fp8::fn4_sp_flag().store(2);
            qwen4exp_fp8::fn4_pair_flag().store(1);
            qwen4exp_fp8::fn4_sproute_flag().store(512 | 8192);
            tipt::st.clear();
            const int64_t r = arm == 1 ? row : arm == 2 ? row + 32 : 1024;
            if (arm) CHECK_EQ(qwen4exp_fp8::tip_set(rank, r, &tipt::cb, nullptr), 1);
            const auto pf = kit(b, {}, { (int)T }, 8192);
            pf->b.positions_h = pf->pos.data();
            const auto v = run_passes(b, qwen4exp_fp8::step, { pf.get() }, rank, 4);
            CHECK_EQ(qwen4exp_fp8::tip_set(rank, 0, nullptr, nullptr), 1);
            qwen4exp_fp8::fn4_sproute_flag().store(0);
            qwen4exp_fp8::fn4_pair_flag().store(0);
            qwen4exp_fp8::fn4_sp_flag().store(0);
            rad_dev_free(m.pipe_cu_h, RAD_MEM_HOST_PINNED);
            m.pipe_cu_h = nullptr;
            m.pipe_cu_tried = false;
            const RadCtx& c = *v[0];
            if (arm >= 2) {                                   /* the negative controls */
                CHECK(!c.step_fail.empty());
                CHECK(c.step_fail.find("lever TIP") != std::string::npos);
                CHECK(tipt::st.empty());
                continue;
            }
            CHECK_PASSES(b, v);
            CHECK(c.step_fail.empty());
            int64_t n_gdn = 0;
            for (const auto& l : m.layers) n_gdn += l.full ? 0 : 1;
            REQUIRE(n_gdn > 0);
            auto opname = [&](size_t i) { const RecOp* o = b.op_of(c.issues[i].op); return o ? o->op : std::string("?"); };
            static const char* kState[] = { "gdn_conv_prep", "gdn_kkt_solve", "gdn_chunk_scan", "ngram_ids", "ple_conv" };
            auto state_op = [&](const std::string& o) { for (const char* k : kState) if (o == k) return true; return false; };
            std::map<std::pair<std::string, int64_t>, int64_t> other;
            int64_t convs = 0;
            for (size_t i = 0; i < c.issues.size(); ++i) {
                const std::string o = opname(i);
                if (o == "gdn_conv_prep") ++convs;
                if (state_op(o)) continue;
                ++other[{ o, c.issues[i].n }];
            }
            const bool two = T <= 4096;                        /* the two-piece path: piece 0, then piece 1 (split under TIF) */
            if (arm == 0) {
                CHECK(tipt::st.empty());
                CHECK_EQ(convs, (two ? 2 : 1) * n_gdn);
                ctl = other;
                continue;
            }
            CHECK(other == ctl);                               /* nothing but the state ops changed */
            CHECK_EQ(convs, (two ? 3 : 2) * n_gdn);            /* one more launch a layer: the split at the row */
            const int64_t want = 2 * n_gdn + (m.ple_layer >= 0 ? 2 : 0);
            CHECK_EQ((int64_t)tipt::st.size(), want);
            std::map<std::pair<int, int>, int> seen;
            for (const tipt::St& s2 : tipt::st) {
                ++seen[{ s2.group, s2.layer }];
                REQUIRE(s2.at > 0 && s2.at < c.issues.size());
                const std::string before = opname(s2.at - 1);
                const bool gdn = s2.group == (int)m.kv_state || s2.group == (int)m.kv_conv;
                if (gdn) {
                    CHECK_EQ(before, std::string("gdn_chunk_scan"));
                    CHECK_EQ(c.issues[s2.at - 1].n, two ? row - 2048 : row);   /* [R, row) on the piece path, [0, row) whole */
                } else {
                    CHECK(before == "ngram_ids" || before == "ple_conv");
                    CHECK_EQ(c.issues[s2.at - 1].n, row);
                }
                size_t j = s2.at;
                while (j < c.issues.size() && opname(j) != (gdn ? std::string("gdn_conv_prep") : before)) ++j;
                REQUIRE(j < c.issues.size());
                CHECK_EQ(c.issues[j].n, T - row);              /* the next of its kind: [row, T) */
            }
            for (const auto& kv : seen) CHECK_EQ(kv.second, 1);
        }
    }
    unsetenv("RADIANCE_FN4_SPSERIAL");
    unsetenv("RADIANCE_FN4_SPHC");
    unsetenv("RADIANCE_FN4_P2X");
    unsetenv("RADIANCE_FN4_GATHER_INV");
    unsetenv("RADIANCE_FN4_TIP");
}

/* qfn-on-ds lever GPF (Qwen loop round 22, sp_route bit 4096): a pipelined step of one sequence in TWO pieces runs the delta
 * net a piece at a time (its piece path: the in-projection, the a|b GEMM, convolution, solve and scan per piece), so a second
 * piece inside libr4d's narrow band (<= 64 rows) projects alone where a three-piece step of the same rows projects them in its
 * T-row launch (test tip5: a hit resuming one piece before an 11-row last piece answered otherwise than its cold). With the
 * bit, a (2048, <= 64) step runs the delta net whole: ONE convolution a layer and no in-projection / a|b launch of the last
 * piece's rows; at 65 rows the piece path stays (two convolutions a layer, as without the bit); a three-piece step issues the
 * same list with and without it. Negative control: the bit off issues the piece path at 11 and 64 rows. No step fails. */
TEST(flashnext_gpf_runs_a_two_piece_step_whole_when_its_last_piece_is_narrow) {
    setenv("RADIANCE_FN4_SPHC", "1", 1);
    setenv("RADIANCE_FN4_P2X", "1", 1);
    setenv("RADIANCE_FN4_GATHER_INV", "1", 1);
    setenv("RADIANCE_FN4_SPSERIAL", "1", 1);
    MetaKV mk = q4_small();
    const RadModelMeta& meta = *mk.meta();
    struct Out { int64_t conv = 0, conv_last = 0, gemm_last = 0, gemmq_last = 0; std::vector<std::pair<std::string, int64_t>> list; };
    auto run = [&](int64_t T, bool gpf) -> Out {
        const int rank = 1;
        RadBuilder b;
        b.encs = { { "draft_head", u2_head() } };
        RadBuildCtx ctx = q4_ctx(rank, 4);
        ctx.max_tok = 8192;
        ctx.max_mixed_tok = 2048;
        Out o;
        const int drc = stderr_of_rc([&] { return qwen4exp_fp8::declare(&b, &meta, &ctx); });
        CHECK_EQ(drc, RAD_OK);
        if (drc != RAD_OK) return o;
        qwen4exp_fp8::Model& m = qwen4exp_fp8::g_model[rank];
        CHECK(m.pipe_on);
        if (!m.pipe_on) return o;
        qwen4exp_fp8::fn4_sp_flag().store(2);
        qwen4exp_fp8::fn4_pair_flag().store(1);
        qwen4exp_fp8::fn4_sproute_flag().store(gpf ? 512 | 4096 : 512);
        const auto pf = kit(b, {}, { (int)T }, 8192);
        const auto v = run_passes(b, qwen4exp_fp8::step, { pf.get() }, rank, 4);
        qwen4exp_fp8::fn4_sproute_flag().store(0);
        qwen4exp_fp8::fn4_pair_flag().store(0);
        qwen4exp_fp8::fn4_sp_flag().store(0);
        rad_dev_free(m.pipe_cu_h, RAD_MEM_HOST_PINNED);
        m.pipe_cu_h = nullptr;
        m.pipe_cu_tried = false;
        CHECK_PASSES(b, v);
        const RadCtx& c = *v[0];
        CHECK(c.step_fail.empty());
        const int64_t last = T - (T - 1) / 2048 * 2048;
        for (const RecIssue& i : c.issues) {
            const RecOp* op = b.op_of(i.op);
            if (!op) continue;
            o.list.push_back({ op->op, i.n });
            if (op->op == "gdn_conv_prep") { ++o.conv; o.conv_last += i.n == last; }
            if (op->op == "gemm_nt" && i.n == last) ++o.gemm_last;
            if (op->op == "gemm_nt_q" && i.n == last) ++o.gemmq_last;
        }
        return o;
    };
    int64_t n_gdn = 0;
    {
        MetaKV mk2 = q4_small();
        RadBuilder b;
        b.encs = { { "draft_head", u2_head() } };
        RadBuildCtx ctx = q4_ctx(1, 4);
        ctx.max_tok = 8192;
        ctx.max_mixed_tok = 2048;
        REQUIRE_EQ(stderr_of_rc([&] { return qwen4exp_fp8::declare(&b, mk2.meta(), &ctx); }), RAD_OK);
        for (const auto& l : qwen4exp_fp8::g_model[1].layers) n_gdn += l.full ? 0 : 1;
    }
    REQUIRE(n_gdn > 0);
    for (int64_t T : { 2048 + 11, 2048 + 64 }) {
        const Out off = run(T, false), on = run(T, true);
        CHECK_EQ(off.conv, 2 * n_gdn);                 /* the control: the piece path, two convolutions a layer */
        CHECK_EQ(off.conv_last, n_gdn);
        CHECK_EQ(on.conv, n_gdn);                      /* GPF: one a layer, over the whole step */
        CHECK_EQ(on.conv_last, (int64_t)0);
        CHECK_EQ(off.gemm_last - on.gemm_last, n_gdn);     /* the a|b GEMM of the last piece's rows alone: gone */
        CHECK_EQ(off.gemmq_last - on.gemmq_last, n_gdn);   /* the in-projection of the last piece's rows alone: gone */
    }
    {
        const Out off = run(2048 + 65, false), on = run(2048 + 65, true);   /* above the band: the piece path either way */
        CHECK_EQ(on.conv, 2 * n_gdn);
        CHECK(on.list == off.list);
    }
    {
        const Out off = run(4096 + 11, false), on = run(4096 + 11, true);   /* three pieces: whole either way */
        CHECK_EQ(on.conv, n_gdn);
        CHECK(on.list == off.list);
    }
    unsetenv("RADIANCE_FN4_SPSERIAL");
    unsetenv("RADIANCE_FN4_SPHC");
    unsetenv("RADIANCE_FN4_P2X");
    unsetenv("RADIANCE_FN4_GATHER_INV");
}

/* qfn-on-ds lever HCP (Qwen loop round 23, sp_route bit 8192; QUEUE Q44 lever TIF's premise): libr4d's hc_read splits K by the
 * launch's row tiles, so a row read inside a 1,200-row last piece, a full piece or a 267-row tail step sums in three orders.
 * With the bit every connection read of a prefill segment that starts past the prompt's first interval (position >= a pass)
 * and has more than 64 rows goes through op_read_sp (kc_rows = the full piece's rows): the same issues, row counts and order,
 * only the op handle moves from op_read / op_read_kt[t] to op_read_sp -- a two-piece step (2,048 + 1,792 at 10,240, PSP on),
 * a 267-row tail step at 14,080 (whole, or SP-serial parts), a mixed step's prefill segment at 4,096 under hc_bi 5 (its decode
 * reads unchanged), a three-piece step. Negative controls: a prompt's first interval (1,170 rows at 0) issues the same list;
 * the bit off pins nothing; a mixed step without hc_bi (one read over decode + prefill rows) is never pinned. No step fails. */
TEST(flashnext_hcp_reads_a_prefill_segment_past_the_first_interval_at_a_full_pieces_split) {
    setenv("RADIANCE_FN4_SPHC", "1", 1);
    setenv("RADIANCE_FN4_P2X", "1", 1);
    setenv("RADIANCE_FN4_GATHER_INV", "1", 1);
    setenv("RADIANCE_FN4_SPSERIAL", "1", 1);
    MetaKV mk = q4_small();
    const RadModelMeta& meta = *mk.meta();
    using List = std::vector<std::pair<rad_op, int64_t>>;
    struct Sets { std::set<rad_op> sp, other; };
    auto run = [&](const std::vector<int>& dq, int pq, int32_t ctx0, int hcbi, int sps, bool hcp, Sets* sets) -> List {
        const int rank = 1;
        RadBuilder b;
        b.encs = { { "draft_head", u2_head() } };
        RadBuildCtx ctx = q4_ctx(rank, 4);
        ctx.max_tok = 8192;
        ctx.max_mixed_tok = 2048;
        List o;
        const int drc = stderr_of_rc([&] { return qwen4exp_fp8::declare(&b, &meta, &ctx); });
        CHECK_EQ(drc, RAD_OK);
        if (drc != RAD_OK) return o;
        qwen4exp_fp8::Model& m = qwen4exp_fp8::g_model[rank];
        CHECK(m.pipe_on);
        if (sets) {
            *sets = Sets{};
            auto add = [&](const rad::arch::HyperConn& h) {
                if (h.op_read_sp) sets->sp.insert(h.op_read_sp);
                if (h.op_read) sets->other.insert(h.op_read);
                for (int t = 2; t <= rad::arch::HyperConn::kSpTiles; ++t)
                    if (h.op_read_kt[t] && h.op_read_kt[t] != h.op_read_sp) sets->other.insert(h.op_read_kt[t]);
            };
            for (const auto& l : m.layers) { add(l.hc_mix); add(l.hc_ffn); }
            add(m.mixer);
        }
        qwen4exp_fp8::fn4_sp_flag().store(2);
        qwen4exp_fp8::fn4_pair_flag().store(1);
        qwen4exp_fp8::fn4_hcbi_flag().store(hcbi);
        qwen4exp_fp8::fn4_spser_flag().store(sps);
        qwen4exp_fp8::fn4_sproute_flag().store(hcp ? 512 | 8192 : 512);
        const auto pf = kit(b, dq, { pq }, ctx0);
        pf->b.positions_h = pf->pos.data();
        const auto v = run_passes(b, qwen4exp_fp8::step, { pf.get() }, rank, 4);
        qwen4exp_fp8::fn4_sproute_flag().store(0);
        qwen4exp_fp8::fn4_spser_flag().store(0);
        qwen4exp_fp8::fn4_hcbi_flag().store(0);
        qwen4exp_fp8::fn4_pair_flag().store(0);
        qwen4exp_fp8::fn4_sp_flag().store(0);
        rad_dev_free(m.pipe_cu_h, RAD_MEM_HOST_PINNED);
        m.pipe_cu_h = nullptr;
        m.pipe_cu_tried = false;
        CHECK_PASSES(b, v);
        const RadCtx& c = *v[0];
        CHECK(c.step_fail.empty());
        for (const RecIssue& i : c.issues) o.push_back({ i.op, i.n });
        return o;
    };
    /* the moves on -> off: every differing issue is a > 64-row read moved from op_read / op_read_kt to op_read_sp; returns
     * their count (-1 on any other difference); `left`: the on list's reads still outside op_read_sp at > 64 rows */
    auto moved = [](const List& off, const List& on, const Sets& s, int* left) -> int {
        if (off.size() != on.size()) return -1;
        int n = 0;
        if (left) *left = 0;
        for (size_t i = 0; i < off.size(); ++i) {
            if (left && s.other.count(on[i].first) && on[i].second > 64) ++*left;
            if (off[i] == on[i]) continue;
            if (off[i].second != on[i].second || on[i].second <= 64 || !s.other.count(off[i].first) || !s.sp.count(on[i].first))
                return -1;
            ++n;
        }
        return n;
    };
    Sets s;
    (void)run({}, 1170, 0, 0, 0, false, &s);
    REQUIRE(!s.sp.empty());
    REQUIRE(!s.other.empty());
    for (int hcbi : { 0, 5 }) {
        {   /* a two-piece step, its last piece 1,792 rows (PSP: SP, its parts read_kt(1,792) without the bit) */
            const List off = run({}, 2048 + 1792, 10240, hcbi, 0, false, nullptr), on = run({}, 2048 + 1792, 10240, hcbi, 0, true, nullptr);
            int left = -1;
            CHECK(moved(off, on, s, &left) > 0);
            CHECK_EQ(left, 0);
        }
        {   /* three pieces (2,048 + 2,048 + 300): the partial one pinned, the full ones keep their split (a moved handle only) */
            const List off = run({}, 4096 + 300, 10240, hcbi, 0, false, nullptr), on = run({}, 4096 + 300, 10240, hcbi, 0, true, nullptr);
            int left = -1;
            CHECK(moved(off, on, s, &left) > 0);
            CHECK_EQ(left, 0);
        }
        for (int sps : { 0, 1 }) {   /* a 267-row tail step at 14,080: whole, or SP-serial parts (hc_bi 5) */
            const List off = run({}, 267, 14080, hcbi, sps, false, nullptr), on = run({}, 267, 14080, hcbi, sps, true, nullptr);
            int left = -1;
            CHECK(moved(off, on, s, &left) > 0);
            CHECK_EQ(left, 0);
        }
        {   /* negative control: a prompt's first interval is never pinned */
            const List off = run({}, 1170, 0, hcbi, 1, false, nullptr), on = run({}, 1170, 0, hcbi, 1, true, nullptr);
            CHECK(on == off);
        }
        {   /* a mixed step: four decode sequences of 4 rows + a 500-row chunk at 4,096 */
            const List off = run({ 4, 4, 4, 4 }, 500, 4096, hcbi, 1, false, nullptr), on = run({ 4, 4, 4, 4 }, 500, 4096, hcbi, 1, true, nullptr);
            const int mv = moved(off, on, s, nullptr);
            if (hcbi == 5) CHECK(mv > 0);    /* its prefill segment's reads */
            else           CHECK_EQ(mv, 0);  /* one read over decode + prefill rows: never pinned */
        }
    }
    {   /* the bit off pins nothing: off == off */
        const List a = run({}, 267, 14080, 5, 1, false, nullptr), b2 = run({}, 267, 14080, 5, 1, false, nullptr);
        CHECK(a == b2);
    }
    unsetenv("RADIANCE_FN4_SPSERIAL");
    unsetenv("RADIANCE_FN4_SPHC");
    unsetenv("RADIANCE_FN4_P2X");
    unsetenv("RADIANCE_FN4_GATHER_INV");
}

/* qfn-on-ds lever LSK (Qwen loop round 27, QUEUE Q51; rows lane5 / lane6 / lanm1): with RADIANCE_FN4_SPSER_LANE=1 SP-serial's
 * steps (a MIXED step: four decode sequences of 4 rows + a 500-row chunk at 4,096; a lone 1,170-row serial prefill) issue every
 * reduce_scatter_rows / all_gather_rows through ops declaring lane_kind 1 -- libr4d then launches them with the lane form's
 * second pair -- while a pipelined step (2,048 + 1,792 at 10,240) issues none with it. Everything else is the same issue list
 * (op name, rows) as without the env, rank by rank. Negative control: without the env no op declares lane_kind (MIXED included). */
TEST(flashnext_lsk_sp_serial_collectives_declare_lane_kind_1_and_pipelined_do_not) {
    setenv("RADIANCE_FN4_SPHC", "1", 1);
    setenv("RADIANCE_FN4_P2X", "1", 1);
    setenv("RADIANCE_FN4_GATHER_INV", "1", 1);
    setenv("RADIANCE_FN4_SPSERIAL", "1", 1);
    MetaKV mk = q4_small();
    const RadModelMeta& meta = *mk.meta();
    struct Out { std::vector<std::pair<std::string, int64_t>> list; int coll = 0, lk1 = 0, spser = 0; bool fail = true; };
    auto run = [&](const std::vector<int>& dq, int pq, int32_t ctx0, bool lane, int rank) -> Out {
        Out o;
        if (lane) setenv("RADIANCE_FN4_SPSER_LANE", "1", 1); else unsetenv("RADIANCE_FN4_SPSER_LANE");
        RadBuilder b;
        b.encs = { { "draft_head", u2_head() } };
        RadBuildCtx ctx = q4_ctx(rank, 4);
        ctx.max_tok = 8192;
        ctx.max_mixed_tok = 2048;
        const int drc = stderr_of_rc([&] { return qwen4exp_fp8::declare(&b, &meta, &ctx); });
        unsetenv("RADIANCE_FN4_SPSER_LANE");
        CHECK_EQ(drc, RAD_OK);
        if (drc != RAD_OK) return o;
        qwen4exp_fp8::Model& m = qwen4exp_fp8::g_model[rank];
        CHECK(m.spser_ok);
        CHECK_EQ(m.ss_rs != 0, lane);
        CHECK_EQ(m.ss_ag != 0, lane);
        CHECK_EQ(m.ss_agh != 0, lane);
        qwen4exp_fp8::fn4_sp_flag().store(2);
        qwen4exp_fp8::fn4_pair_flag().store(1);
        qwen4exp_fp8::fn4_hcbi_flag().store(5);
        qwen4exp_fp8::fn4_spser_flag().store(1);
        qwen4exp_fp8::fn4_sproute_flag().store(512);
        const auto pf = kit(b, dq, { pq }, ctx0);
        pf->b.positions_h = pf->pos.data();
        const auto v = run_passes(b, qwen4exp_fp8::step, { pf.get() }, rank, 4);
        qwen4exp_fp8::fn4_sproute_flag().store(0);
        qwen4exp_fp8::fn4_spser_flag().store(0);
        qwen4exp_fp8::fn4_hcbi_flag().store(0);
        qwen4exp_fp8::fn4_pair_flag().store(0);
        qwen4exp_fp8::fn4_sp_flag().store(0);
        rad_dev_free(m.pipe_cu_h, RAD_MEM_HOST_PINNED);
        m.pipe_cu_h = nullptr;
        m.pipe_cu_tried = false;
        CHECK_PASSES(b, v);
        const RadCtx& c = *v[0];
        o.fail = !c.step_fail.empty();
        o.spser = m.spser_noted;   /* step_serial_sp ran (its run count), else 0 */
        for (const RecIssue& i : c.issues) {
            const RecOp* op = b.op_of(i.op);
            if (!op) continue;
            o.list.push_back({ op->op, i.n });
            if (op->op != "reduce_scatter_rows" && op->op != "all_gather_rows") continue;
            ++o.coll;
            for (const RecParam& q : op->p) if (q.key == "lane_kind" && q.ival == 1) ++o.lk1;
        }
        return o;
    };
    for (int rank = 0; rank < 4; ++rank) {
        /* a MIXED step and a lone 267-row serial prefill tail (at 14,080): SP-serial both; every rows collective through
         * lane_kind 1 with the env, none without */
        for (const auto& shape : { std::make_pair(std::vector<int>{ 4, 4, 4, 4 }, 500), std::make_pair(std::vector<int>{}, 267) }) {
            const int32_t at = shape.first.empty() ? 14080 : 4096;
            const Out off = run(shape.first, shape.second, at, false, rank), on = run(shape.first, shape.second, at, true, rank);
            CHECK(!off.fail);
            CHECK(!on.fail);
            CHECK_EQ(off.spser, 1);
            CHECK_EQ(on.spser, 1);
            CHECK(off.coll > 0);
            CHECK_EQ(off.lk1, 0);
            CHECK_EQ(on.coll, off.coll);
            CHECK_EQ(on.lk1, on.coll);
            CHECK(on.list == off.list);
        }
        {   /* a pipelined step: its collectives keep the first pair (no lane_kind), the same list with the env */
            const Out off = run({}, 2048 + 1792, 10240, false, rank), on = run({}, 2048 + 1792, 10240, true, rank);
            CHECK(!off.fail);
            CHECK(!on.fail);
            CHECK_EQ(on.spser, 0);
            CHECK(off.coll > 0);
            CHECK_EQ(on.coll, off.coll);
            CHECK_EQ(on.lk1, 0);
            CHECK(on.list == off.list);
        }
    }
    unsetenv("RADIANCE_FN4_SPSERIAL");
    unsetenv("RADIANCE_FN4_SPHC");
    unsetenv("RADIANCE_FN4_P2X");
    unsetenv("RADIANCE_FN4_GATHER_INV");
}

/* qfn-on-ds lever MX2 (Qwen loop round 85; sp_serial 3 / 4): a MIXED step of 4 x 4 decode rows + a 600-row chunk (616 rows):
 * sp_serial 2's fixed middle (308: rank 0 holds 16 decode + 61 prefill rows, a sliver) refuses its halves -> one run (the
 * negative control); 3 finds the split nearest the middle where both runs shard (324 + 292: rank 0's prefill part 65 rows,
 * run 1's parts 73) and runs two, every connection's rows collectives doubled; 4 issues 3's ops and nothing else (its NOWAIT
 * only moves lane joins). A
 * MIXED step whose middle shards (16 + 1,000) takes the middle under 3 = 2's ops word for word; a lone 1,000-row chunk keeps one
 * run under 3 / 4 = 1's ops word for word. */
TEST(flashnext_mx2_sp_serial_3_runs_a_mixed_step_in_two_and_a_lone_chunk_in_one) {
    setenv("RADIANCE_FN4_SPHC", "1", 1);
    setenv("RADIANCE_FN4_P2X", "1", 1);
    setenv("RADIANCE_FN4_GATHER_INV", "1", 1);
    setenv("RADIANCE_FN4_SPSERIAL", "1", 1);
    setenv("RADIANCE_FN4_SPSER_LANE", "1", 1);
    MetaKV mk = q4_small();
    const RadModelMeta& meta = *mk.meta();
    struct Out { std::vector<std::pair<std::string, int64_t>> list; int rs = 0, spser = 0; int64_t run0 = 0; bool fail = true; };
    auto run = [&](const std::vector<int>& dq, int pq, int32_t ctx0, int mode, int rank) -> Out {
        Out o;
        RadBuilder b;
        b.encs = { { "draft_head", u2_head() } };
        RadBuildCtx ctx = q4_ctx(rank, 4);
        ctx.max_tok = 8192;
        ctx.max_mixed_tok = 2048;
        const int drc = stderr_of_rc([&] { return qwen4exp_fp8::declare(&b, &meta, &ctx); });
        CHECK_EQ(drc, RAD_OK);
        if (drc != RAD_OK) return o;
        qwen4exp_fp8::Model& m = qwen4exp_fp8::g_model[rank];
        CHECK(m.spser_ok);
        CHECK(m.pipe_on);
        qwen4exp_fp8::fn4_sp_flag().store(2);
        qwen4exp_fp8::fn4_pair_flag().store(1);
        qwen4exp_fp8::fn4_hcbi_flag().store(5);
        qwen4exp_fp8::fn4_spser_flag().store(mode);
        qwen4exp_fp8::fn4_sproute_flag().store(512);
        const auto pf = kit(b, dq, { pq }, ctx0);
        pf->b.positions_h = pf->pos.data();
        m.spser_noted = 0;
        qwen4exp_fp8::SpSer sp;
        qwen4exp_fp8::bi_segments(m, &pf->b);
        if (qwen4exp_fp8::spser_plan(m, &pf->b, sp)) o.run0 = sp.nrun == 2 ? sp.run[0].n : 0;
        const auto v = run_passes(b, qwen4exp_fp8::step, { pf.get() }, rank, 4);
        qwen4exp_fp8::fn4_sproute_flag().store(0);
        qwen4exp_fp8::fn4_spser_flag().store(0);
        qwen4exp_fp8::fn4_hcbi_flag().store(0);
        qwen4exp_fp8::fn4_pair_flag().store(0);
        qwen4exp_fp8::fn4_sp_flag().store(0);
        rad_dev_free(m.pipe_cu_h, RAD_MEM_HOST_PINNED);
        m.pipe_cu_h = nullptr;
        m.pipe_cu_tried = false;
        CHECK_PASSES(b, v);
        const RadCtx& c = *v[0];
        o.fail = !c.step_fail.empty();
        o.spser = m.spser_noted;
        for (const RecIssue& i : c.issues) {
            const RecOp* op = b.op_of(i.op);
            if (!op) continue;
            o.list.push_back({ op->op, i.n });
            if (op->op == "reduce_scatter_rows") ++o.rs;
        }
        return o;
    };
    const std::vector<int> d4(4, 4);
    for (int rank = 0; rank < 4; ++rank) {
        /* the MIXED step sp_serial 2 refuses */
        const Out one = run(d4, 600, 4096, 1, rank), two = run(d4, 600, 4096, 2, rank);
        const Out mx = run(d4, 600, 4096, 3, rank), nw = run(d4, 600, 4096, 4, rank);
        CHECK(!one.fail); CHECK(!two.fail); CHECK(!mx.fail); CHECK(!nw.fail);
        CHECK_EQ(one.spser, 1);
        CHECK_EQ(two.spser, 1);              /* negative control: today's halves refuse this step */
        CHECK(two.list == one.list);
        CHECK_EQ(two.run0, 0);
        CHECK_EQ(mx.spser, 2);
        CHECK_EQ(mx.run0, 324);
        CHECK(one.rs > 0);
        CHECK(mx.rs >= 2 * one.rs);   /* each connection's twice (+ the layers before the PLE's: reduce-scatter + gather) */
        CHECK_EQ(nw.spser, 2);
        CHECK(nw.list == mx.list);
        /* a MIXED step whose middle shards: 3 = 2 word for word */
        const Out two2 = run(d4, 1000, 4096, 2, rank), mx2 = run(d4, 1000, 4096, 3, rank);
        CHECK_EQ(two2.spser, 2);
        CHECK_EQ(mx2.spser, 2);
        CHECK_EQ(mx2.run0, two2.run0);
        CHECK(mx2.list == two2.list);
        /* a lone chunk: 3 / 4 keep one run = 1 word for word (2 halves it) */
        const Out l1 = run({}, 1000, 14080, 1, rank), l2 = run({}, 1000, 14080, 2, rank);
        const Out l3 = run({}, 1000, 14080, 3, rank), l4 = run({}, 1000, 14080, 4, rank);
        CHECK_EQ(l1.spser, 1);
        CHECK_EQ(l2.spser, 2);
        CHECK_EQ(l3.spser, 1);
        CHECK_EQ(l4.spser, 1);
        CHECK(l3.list == l1.list);
        CHECK(l4.list == l1.list);
    }
    /* the switch: 0..4 accepted, 5 refused */
    CHECK_EQ(qwen4exp_fp8::fn4_switch_impl("sp_serial", 3), 1);
    CHECK_EQ(qwen4exp_fp8::fn4_spser_flag().load(), 3);
    CHECK_EQ(qwen4exp_fp8::fn4_switch_impl("sp_serial", 4), 1);
    CHECK_EQ(qwen4exp_fp8::fn4_switch_impl("sp_serial", 5), -1);
    CHECK_EQ(qwen4exp_fp8::fn4_spser_flag().load(), 4);
    qwen4exp_fp8::fn4_spser_flag().store(0);
    unsetenv("RADIANCE_FN4_SPSER_LANE");
    unsetenv("RADIANCE_FN4_SPSERIAL");
    unsetenv("RADIANCE_FN4_SPHC");
    unsetenv("RADIANCE_FN4_P2X");
    unsetenv("RADIANCE_FN4_GATHER_INV");
}

/* qfn-on-ds PF probe QSP (Qwen loop round 27; sp_route bit 16384, lever QRS's bound): a prefill step of more than 256 rows issues
 * every qsa_score / qsa_select pair twice, back to back with the same operands (the second rewrites the same bytes), and nothing
 * else changes; a step of <= 256 rows (a MIXED step of 4 x 4 decode rows + a 200-row chunk) is unchanged. Pipelined 2,048 + 1,792
 * at 10,240 (the windowed path) and a lone 1,170-row serial prefill (the plain path). Negative control: the bit off = today. */
TEST(flashnext_qsp_issues_a_prefill_steps_qsa_score_and_select_twice) {
    setenv("RADIANCE_FN4_SPHC", "1", 1);
    setenv("RADIANCE_FN4_P2X", "1", 1);
    setenv("RADIANCE_FN4_GATHER_INV", "1", 1);
    setenv("RADIANCE_FN4_SPSERIAL", "1", 1);
    MetaKV mk = q4_small();
    const RadModelMeta& meta = *mk.meta();
    struct Iss { std::string op; int64_t n; std::vector<RadOperand> a; };
    auto run = [&](const std::vector<int>& dq, int pq, int32_t ctx0, int sprv) -> std::vector<Iss> {
        const int rank = 2;
        std::vector<Iss> o;
        RadBuilder b;
        b.encs = { { "draft_head", u2_head() } };
        RadBuildCtx ctx = q4_ctx(rank, 4);
        ctx.max_tok = 8192;
        ctx.max_mixed_tok = 2048;
        const int drc = stderr_of_rc([&] { return qwen4exp_fp8::declare(&b, &meta, &ctx); });
        CHECK_EQ(drc, RAD_OK);
        if (drc != RAD_OK) return o;
        qwen4exp_fp8::Model& m = qwen4exp_fp8::g_model[rank];
        qwen4exp_fp8::fn4_sp_flag().store(2);
        qwen4exp_fp8::fn4_pair_flag().store(1);
        qwen4exp_fp8::fn4_hcbi_flag().store(5);
        qwen4exp_fp8::fn4_spser_flag().store(1);
        qwen4exp_fp8::fn4_sproute_flag().store(sprv);
        rad::arch::fn4_qsaprobe_flag().store((sprv & 16384) ? 1 : 0);   /* as the plugin's sp_route switch sets it */
        const auto pf = kit(b, dq, { pq }, ctx0);
        pf->b.positions_h = pf->pos.data();
        const auto v = run_passes(b, qwen4exp_fp8::step, { pf.get() }, rank, 4);
        rad::arch::fn4_qsaprobe_flag().store(0);
        qwen4exp_fp8::fn4_sproute_flag().store(0);
        qwen4exp_fp8::fn4_spser_flag().store(0);
        qwen4exp_fp8::fn4_hcbi_flag().store(0);
        qwen4exp_fp8::fn4_pair_flag().store(0);
        qwen4exp_fp8::fn4_sp_flag().store(0);
        rad_dev_free(m.pipe_cu_h, RAD_MEM_HOST_PINNED);
        m.pipe_cu_h = nullptr;
        m.pipe_cu_tried = false;
        CHECK_PASSES(b, v);
        const RadCtx& c = *v[0];
        CHECK(c.step_fail.empty());
        for (const RecIssue& i : c.issues) {
            const RecOp* op = b.op_of(i.op);
            if (op) o.push_back({ op->op, i.n, i.opd });
        }
        return o;
    };
    auto same_args = [](const std::vector<RadOperand>& x, const std::vector<RadOperand>& y) {   /* within one run */
        if (x.size() != y.size()) return false;
        for (size_t k = 0; k < x.size(); ++k) {
            const RadOperand &p = x[k], &q = y[k];
            if (p.kind != q.kind || p.dtype != q.dtype || p.handle != q.handle || p.raw != q.raw || p.offset != q.offset ||
                p.rows != q.rows || p.cols != q.cols)
                return false;
        }
        return true;
    };
    /* the probe list = the base list (op, rows) with every qsa_score / qsa_select pair repeated right after itself with the
     * first pair's operands (compared inside the probe run: batch pointers differ between runs) */
    auto doubled = [&](const std::vector<Iss>& base, const std::vector<Iss>& pr, int* pairs, int* singles) -> bool {
        size_t j = 0;
        *pairs = 0;
        *singles = 0;
        for (size_t i = 0; i < base.size(); ++i) {
            if (j >= pr.size() || pr[j].op != base[i].op || pr[j].n != base[i].n) return false;
            ++j;
            if (base[i].op == "qsa_select" && i > 0 && base[i - 1].op == "qsa_score") {
                const bool rep = j >= 2 && j + 1 < pr.size() && pr[j].op == "qsa_score" && pr[j + 1].op == "qsa_select" &&
                                 same_args(pr[j].a, pr[j - 2].a) && same_args(pr[j + 1].a, pr[j - 1].a);
                if (rep) { j += 2; ++*pairs; } else ++*singles;
            }
        }
        return j == pr.size();
    };
    const int base_bits = 512;   /* PSP on (BEST's sp_route carries it) */
    for (const auto& sh : { std::make_tuple(std::vector<int>{}, 2048 + 1792, 10240), std::make_tuple(std::vector<int>{}, 1170, 0) }) {
        const auto a = run(std::get<0>(sh), std::get<1>(sh), std::get<2>(sh), base_bits);
        const auto b2 = run(std::get<0>(sh), std::get<1>(sh), std::get<2>(sh), base_bits | 16384);
        const auto a2 = run(std::get<0>(sh), std::get<1>(sh), std::get<2>(sh), base_bits);
        int pairs = -1, singles = -1, p0 = -1, s0 = -1;
        CHECK(doubled(a, b2, &pairs, &singles));
        CHECK(pairs > 0);
        CHECK_EQ(singles, 0);
        CHECK_EQ(a.size() + 2 * (size_t)pairs, b2.size());
        CHECK(doubled(a, a2, &p0, &s0));   /* the bit off again = today */
        CHECK_EQ(p0, 0);
        CHECK_EQ(s0, pairs);
        CHECK_EQ(a.size(), a2.size());
    }
    {   /* a <= 256-row MIXED step: unchanged */
        const auto a = run({ 4, 4, 4, 4 }, 200, 4096, base_bits), b2 = run({ 4, 4, 4, 4 }, 200, 4096, base_bits | 16384);
        int pairs = -1, singles = -1;
        CHECK(doubled(a, b2, &pairs, &singles));
        CHECK_EQ(pairs, 0);
        CHECK(singles > 0);
        CHECK_EQ(a.size(), b2.size());
    }
    unsetenv("RADIANCE_FN4_SPSERIAL");
    unsetenv("RADIANCE_FN4_SPHC");
    unsetenv("RADIANCE_FN4_P2X");
    unsetenv("RADIANCE_FN4_GATHER_INV");
}

/* qfn-on-ds lever QRS (Qwen loop round 29, QUEUE Q53; sp_route bit 32768, RADIANCE_FN4_QRS=1 declares): in the windowed path (a
 * pipelined step wider than the 2,048-row score plane) rank r issues each window's qsa_score / qsa_select over ITS quarter only --
 * rows [w0 + r q, +q), q = 512, at those rows' query rows and positions, cu {0, q} = the step bounds' [4, 5] -- into the window's
 * staging slot, then on lane 1 behind lane 0 (a join 0 -> 1) three all_gather ops place the quarters into the window's sel / nsel /
 * sequ rows; lane 0 joins lane 1 before the attention. Checked on all four ranks for 2,048 + 1,792 (two windows, the second
 * overlapping at 1,792), 4 x 2,048 (four windows) and 2,048 + 1,791 (the overlapping window at 1,791 is not 16-byte aligned in
 * sel: today's whole window behind a join): the four quarters cover every window, the gathers pass libr4d's admission arithmetic
 * (y = 4 x numel(x), both ends 16-byte aligned), and every other issue is today's in today's order. Controls: the bit without the
 * declare = today; the bit off = today; a 1,170-row plain step and a <= 256-row MIXED step unchanged; mutation control: the
 * coverage check over rank 0's quarters taken for every rank fails. */
TEST(flashnext_qrs_scores_a_quarter_window_a_rank_and_gathers_the_selections) {
    setenv("RADIANCE_FN4_SPHC", "1", 1);
    setenv("RADIANCE_FN4_P2X", "1", 1);
    setenv("RADIANCE_FN4_GATHER_INV", "1", 1);
    setenv("RADIANCE_FN4_SPSERIAL", "1", 1);
    MetaKV mk = q4_small();
    const RadModelMeta& meta = *mk.meta();
    struct Iss { std::string op; int64_t n; std::vector<RadOperand> a; int lane; size_t idx; };
    struct Out { std::vector<Iss> list; std::vector<RecJoin> joins; const int32_t* pos = nullptr; rad_buf sel = 0, nsel = 0,
                 sequ = 0, qsel = 0, qnsel = 0, qsequ = 0, q = 0; int64_t lw = 0, qw = 0; bool fail = false; };
    auto run = [&](const std::vector<int>& dq, int pq, int32_t ctx0, int sprv, bool decl, int rank) -> Out {
        Out o;
        if (decl) setenv("RADIANCE_FN4_QRS", "1", 1); else unsetenv("RADIANCE_FN4_QRS");
        RadBuilder b;
        b.encs = { { "draft_head", u2_head() } };
        RadBuildCtx ctx = q4_ctx(rank, 4);
        ctx.max_tok = 8192;
        ctx.max_mixed_tok = 2048;
        const int drc = stderr_of_rc([&] { return qwen4exp_fp8::declare(&b, &meta, &ctx); });
        CHECK_EQ(drc, RAD_OK);
        if (drc != RAD_OK) { o.fail = true; return o; }
        qwen4exp_fp8::Model& m = qwen4exp_fp8::g_model[rank];
        o.sel = m.qsaw.sel; o.nsel = m.qsaw.nsel; o.sequ = m.qsaw.sequ;
        o.qsel = m.qsaw.qrs_sel; o.qnsel = m.qsaw.qrs_nsel; o.qsequ = m.qsaw.qrs_sequ; o.q = m.qsaw.q;
        o.lw = m.qsacfg.topk + 1;
        o.qw = m.qsacfg.heads * m.qsacfg.head_dim;
        qwen4exp_fp8::fn4_sp_flag().store(2);
        qwen4exp_fp8::fn4_pair_flag().store(1);
        qwen4exp_fp8::fn4_hcbi_flag().store(5);
        qwen4exp_fp8::fn4_spser_flag().store(1);
        qwen4exp_fp8::fn4_sproute_flag().store(sprv);
        rad::arch::fn4_qrs_flag().store((sprv & 32768) ? 1 : 0);   /* as the plugin's sp_route switch sets it */
        const auto pf = kit(b, dq, { pq }, ctx0);
        pf->b.positions_h = pf->pos.data();
        o.pos = pf->b.positions;
        const auto v = run_passes(b, qwen4exp_fp8::step, { pf.get() }, rank, 4);
        rad::arch::fn4_qrs_flag().store(0);
        qwen4exp_fp8::fn4_sproute_flag().store(0);
        qwen4exp_fp8::fn4_spser_flag().store(0);
        qwen4exp_fp8::fn4_hcbi_flag().store(0);
        qwen4exp_fp8::fn4_pair_flag().store(0);
        qwen4exp_fp8::fn4_sp_flag().store(0);
        rad_dev_free(m.pipe_cu_h, RAD_MEM_HOST_PINNED);
        m.pipe_cu_h = nullptr;
        m.pipe_cu_tried = false;
        CHECK_PASSES(b, v);
        const RadCtx& c = *v[0];
        o.fail = !c.step_fail.empty();
        for (size_t i = 0; i < c.issues.size(); ++i) {
            const RecOp* op = b.op_of(c.issues[i].op);
            if (op) o.list.push_back({ op->op, c.issues[i].n, c.issues[i].opd, c.issues[i].lane, i });
        }
        o.joins = c.joins;
        unsetenv("RADIANCE_FN4_QRS");
        return o;
    };
    auto names = [](const Out& o, bool drop_qsa) {
        std::vector<std::pair<std::string, int64_t>> l;
        for (const Iss& i : o.list)
            if (!drop_qsa || (i.op != "qsa_score" && i.op != "qsa_select" && i.op != "all_gather")) l.push_back({ i.op, i.n });
        return l;
    };
    auto has_join = [](const Out& o, size_t at, int from, int to) {
        for (const RecJoin& j : o.joins) if (j.at == at && j.from == from && j.to == to) return true;
        return false;
    };
    /* One rank's QRS windows read from its list: per window (in issue order) the first row of the rank's quarter, the window's
     * first row (the gather's y), or -1 for a whole window; false on any shape / lane / join / admission mismatch. */
    struct Win { int64_t m0 = -1, w0 = -1, whole = 0; };
    auto windows = [&](const Out& o, int rank, int64_t T, std::vector<Win>* ws) -> bool {
        const int64_t q = 512, PR = 2048;
        ws->clear();
        int64_t k = 0;
        for (size_t i = 0; i < o.list.size(); ++i) {
            const Iss& a = o.list[i];
            if (a.op != "qsa_score") continue;
            if (a.n == PR && T > PR) {   /* a whole window (or today's form) */
                if (i + 1 >= o.list.size() || o.list[i + 1].op != "qsa_select" || o.list[i + 1].n != PR) return false;
                Win w; w.whole = 1; w.w0 = a.a[0].offset / o.qw; ws->push_back(w);
                k = 0;   /* a whole window is its layer's last (only the overlapping last window can be unaligned) */
                continue;
            }
            if (a.n != q) continue;   /* another score (the MTP head's plain path etc.) */
            if (i + 4 >= o.list.size()) return false;
            const Iss &se = o.list[i + 1], &g0 = o.list[i + 2], &g1 = o.list[i + 3], &g2 = o.list[i + 4];
            if (se.op != "qsa_select" || se.n != q || g0.op != "all_gather" || g1.op != "all_gather" || g2.op != "all_gather")
                return false;
            if (a.lane != 0 || se.lane != 0 || g0.lane != 1 || g1.lane != 1 || g2.lane != 1) return false;
            if (!has_join(o, g0.idx, 0, 1)) return false;   /* behind lane 0's select */
            Win w;
            w.m0 = a.a[0].offset / o.qw;   /* the score's query rows */
            if (a.a[0].offset % o.qw || a.a[0].rows != q) return false;
            if ((w.m0 % q) != 0 && T % PR == 0) return false;
            /* the select: positions + m0, cu {0, q} (the bounds' [4, 5]), its outputs in staging slot k */
            if ((const int32_t*)se.a[3].raw - o.pos != w.m0) return false;
            if (se.a[5].handle != o.qsel || se.a[5].offset != k * q * o.lw || se.a[5].rows != q) return false;
            if (se.a[6].handle != o.qnsel || se.a[6].offset != k * q || se.a[7].handle != o.qsequ || se.a[7].offset != k * q)
                return false;
            /* the gathers: x = the slot, y = the window's rows; libr4d's admission (r4d_ar_gather_admit.h): numel(y) =
             * 4 numel(x), both ends 16-byte aligned (i32 words) */
            if (g0.a[0].handle != o.qsel || g0.a[0].offset != k * q * o.lw || g0.a[0].rows != q) return false;
            if (g0.a[1].handle != o.sel || g0.a[1].rows != PR || g0.a[1].offset % o.lw) return false;
            w.w0 = g0.a[1].offset / o.lw;
            if (w.m0 != w.w0 + rank * q) return false;
            if ((g0.a[1].offset * 4) % 16 || (g0.a[0].offset * 4) % 16) return false;
            if (g1.a[0].handle != o.qnsel || g1.a[0].offset != k * q || g1.a[1].handle != o.nsel || g1.a[1].offset != w.w0 ||
                g1.a[1].rows != PR)
                return false;
            if (g2.a[0].handle != o.qsequ || g2.a[0].offset != k * q || g2.a[1].handle != o.sequ || g2.a[1].offset != w.w0 ||
                g2.a[1].rows != PR)
                return false;
            if ((g1.a[1].offset * 4) % 16 || (g2.a[1].offset * 4) % 16) return false;
            /* lane 0 joins lane 1 before anything after the layer's last window reads sel */
            ws->push_back(w);
            ++k;
            const bool last = !(i + 5 < o.list.size() && o.list[i + 5].op == "qsa_score" &&
                                (o.list[i + 5].n == q || o.list[i + 5].n == PR));
            if (last) { if (!has_join(o, g2.idx + 1, 1, 0)) return false; k = 0; }
        }
        return true;
    };
    /* every quarter window's rows covered once by the four ranks (the windows in the same order on every rank) */
    auto covers = [](const std::vector<std::vector<Win>>& per_rank) -> bool {
        const size_t n = per_rank[0].size();
        for (const auto& w : per_rank) if (w.size() != n) return false;
        for (size_t i = 0; i < n; ++i) {
            if (per_rank[0][i].whole) { for (const auto& w : per_rank) if (!w[i].whole || w[i].w0 != per_rank[0][i].w0) return false; continue; }
            std::vector<int> hit(2048, 0);
            for (const auto& w : per_rank) {
                if (w[i].whole || w[i].w0 != per_rank[0][i].w0) return false;
                for (int64_t r = w[i].m0; r < w[i].m0 + 512; ++r) {
                    const int64_t at = r - w[i].w0;
                    if (at < 0 || at >= 2048) return false;
                    ++hit[(size_t)at];
                }
            }
            for (int h : hit) if (h != 1) return false;
        }
        return true;
    };
    const int base_bits = 512;   /* PSP on (BEST's sp_route carries it) */
    struct Shape { int pq; int32_t ctx0; int quarter_wins; int whole_wins; };
    for (const Shape& sh : { Shape{ 2048 + 1792, 10240, 2, 0 }, Shape{ 4 * 2048, 16384, 4, 0 }, Shape{ 2048 + 1791, 10240, 1, 1 } }) {
        std::vector<std::vector<Win>> per_rank(4), mutated(4);
        for (int rank = 0; rank < 4; ++rank) {
            const Out a = run({}, sh.pq, sh.ctx0, base_bits, true, rank);
            const Out qr = run({}, sh.pq, sh.ctx0, base_bits | 32768, true, rank);
            const Out nd = run({}, sh.pq, sh.ctx0, base_bits | 32768, false, rank);   /* the bit without the declare */
            const Out z = run({}, sh.pq, sh.ctx0, base_bits, false, rank);            /* today's declare, bit off */
            CHECK(!a.fail);
            CHECK(!qr.fail);
            CHECK(!nd.fail);
            CHECK(qr.qsel != 0);
            CHECK_EQ(nd.qsel, 0u);
            CHECK(names(nd, false) == names(z, false));   /* inert without the declare */
            CHECK(names(a, false) == names(z, false));    /* the declare alone issues today's list */
            CHECK(names(qr, true) == names(a, true));     /* every other issue: today's, in today's order */
            std::vector<Win> wa;
            CHECK(windows(a, rank, sh.pq, &wa));
            for (const Win& w : wa) CHECK(w.whole);       /* today: whole windows only */
            CHECK(windows(qr, rank, sh.pq, &per_rank[(size_t)rank]));
            int quarters = 0, wholes = 0;
            for (const Win& w : per_rank[(size_t)rank]) (w.whole ? wholes : quarters)++;
            CHECK(quarters > 0);
            CHECK_EQ(quarters % sh.quarter_wins, 0);       /* the trunk's QSA layers (+ the head's), quarter_wins each */
            CHECK_EQ(wholes * sh.quarter_wins, quarters * sh.whole_wins);
            /* the gathers are the step's only lane-1 issues beside today's (whose lane-1 issues are kept) */
            int g = 0;
            for (const Iss& i : qr.list) if (i.op == "all_gather") ++g;
            CHECK_EQ(g, 3 * quarters);
        }
        CHECK(covers(per_rank));
        for (int rank = 0; rank < 4; ++rank) mutated[(size_t)rank] = per_rank[0];
        CHECK(!covers(mutated));   /* mutation control: rank 0's quarters for every rank leave 3 / 4 of each window */
    }
    {   /* a 1,170-row plain step and a <= 256-row MIXED step: unchanged by the bit */
        for (const auto& sh : { std::make_tuple(std::vector<int>{}, 1170, 0), std::make_tuple(std::vector<int>{ 4, 4, 4, 4 }, 200, 4096) }) {
            const Out a = run(std::get<0>(sh), std::get<1>(sh), std::get<2>(sh), base_bits, true, 2);
            const Out qr = run(std::get<0>(sh), std::get<1>(sh), std::get<2>(sh), base_bits | 32768, true, 2);
            CHECK(!a.fail);
            CHECK(!qr.fail);
            CHECK(names(a, false) == names(qr, false));
            int g = 0;
            for (const Iss& i : qr.list) if (i.op == "all_gather") ++g;
            CHECK_EQ(g, 0);
        }
    }
    unsetenv("RADIANCE_FN4_SPSERIAL");
    unsetenv("RADIANCE_FN4_SPHC");
    unsetenv("RADIANCE_FN4_P2X");
    unsetenv("RADIANCE_FN4_GATHER_INV");
}

#include <sys/wait.h>
#include <unistd.h>

/* Qwen loop round 71 (FINDINGS DEV note 02:44): the Qwen EXL3 container is served by qwen4exp_x3.so, which exported its own hand-kept
 * switch table -- it lacked pf_hide / moe_sdf / role_split / vba_forms / gather_inv, so a POSTed pf_hide or moe_sdf moved only the
 * unserving qwen4exp_fp8.so's flag (the core dlopens plugins RTLD_LOCAL; the core counted the switch applied). Both shipped plugins
 * are loaded here as the engine loads them (RTLD_LOCAL, in a child process: the probe moves their flags) and asked every Qwen line
 * switch name at values on both sides of each range: x3 must answer exactly as qwen4exp_fp8 for every name but its own three exl3_*
 * (which qwen4exp_fp8 does not take), and take pf_hide / moe_sdf. Skipped (with a line) when the plugins are not built beside the
 * test binary or under $RADIANCE_HOME. Negative control: the pre-fix x3 export (its own table) fails 'pf_hide' and 'moe_sdf'. */
TEST(qwen_exl3_plugin_takes_every_switch_the_fp8_plugin_takes) {
    std::string home;
    if (const char* h = std::getenv("RADIANCE_HOME")) home = h;
    else {
        char exe[4096] = {};
        const ssize_t n = readlink("/proc/self/exe", exe, sizeof exe - 1);
        if (n > 0) { std::string e(exe, (size_t)n); home = e.substr(0, e.rfind('/')) + "/../radiance_home"; }
    }
    const std::string fp8 = home + "/architectures/qwen4exp_fp8.so", x3 = home + "/architectures/qwen4exp_x3.so";
    if (access(fp8.c_str(), R_OK) != 0 || access(x3.c_str(), R_OK) != 0) {
        std::printf("    skipped: %s / %s not built\n", fp8.c_str(), x3.c_str());
        return;
    }
    static const char* const kNames[] = { "moe_pair", "moe_sdf", "pf_hide", "gnq8", "arw_rows", "vba_forms", "role_split", "kvs_bi",
        "qsa_split", "att_bi", "bi_wide", "bi_seg", "hc_bi", "sp_serial", "hc_spprobe", "mtp_flat", "mtp_dec", "sp_ple", "sp_route",
        "hc_sp", "gather_inv", "exl3_dual", "exl3_mapshare", "exl3_gd", "kvs_flat", "kvs_fix", "chain_rows", "aql_waitk",
        "not_a_switch" };
    static const int kVals[] = { -1, 0, 1, 2, 3, 4, 5, 7, 8, 15, 16, 31, 32, 4096, 4097, 32768, 65535, 65536 };
    int fd[2];
    REQUIRE_EQ(pipe(fd), 0);
    const pid_t pid = fork();
    REQUIRE(pid >= 0);
    if (pid == 0) {   /* the child: load both, ask, write one line a name, exit */
        close(fd[0]);
        void* hf = dlopen(fp8.c_str(), RTLD_LAZY | RTLD_LOCAL);
        void* hx = dlopen(x3.c_str(), RTLD_LAZY | RTLD_LOCAL);
        using Sw = int (*)(const char*, int);
        const Sw sf = hf ? (Sw)dlsym(hf, "rad_fn4_switch") : nullptr, sx = hx ? (Sw)dlsym(hx, "rad_fn4_switch") : nullptr;
        std::string out;
        if (!sf || !sx) out = std::string("LOADFAIL ") + (dlerror() ? dlerror() : "?") + "\n";
        else
            for (const char* nm : kNames) {
                std::string a = std::string(nm) + " fp8", b = " x3";
                for (int v : kVals) { a += " " + std::to_string(sf(nm, v)); b += " " + std::to_string(sx(nm, v)); }
                sf(nm, 0); sx(nm, 0);
                out += a + b + "\n";
            }
        if (write(fd[1], out.data(), out.size()) < 0) _exit(3);
        close(fd[1]);
        _exit(0);
    }
    close(fd[1]);
    std::string got;
    char buf[4096];
    for (ssize_t n; (n = read(fd[0], buf, sizeof buf)) > 0;) got.append(buf, (size_t)n);
    close(fd[0]);
    int st = 0;
    waitpid(pid, &st, 0);
    CHECK(WIFEXITED(st) && WEXITSTATUS(st) == 0);
    CHECK(got.find("LOADFAIL") == std::string::npos);
    if (got.find("LOADFAIL") != std::string::npos) std::printf("    %s", got.c_str());
    std::istringstream in(got);
    std::string line;
    int names = 0, own = 0;
    bool pfh = false, sdf = false;
    while (std::getline(in, line)) {
        const size_t xs = line.find(" x3");
        if (xs == std::string::npos) continue;
        const std::string nm = line.substr(0, line.find(' '));
        const std::string a = line.substr(line.find(" fp8") + 4, xs - line.find(" fp8") - 4), b = line.substr(xs + 3);
        ++names;
        if (nm.rfind("exl3_", 0) == 0) {   /* x3's own: qwen4exp_fp8 does not take them */
            ++own;
            CHECK(a.find(" 1") == std::string::npos);
            CHECK(b.find(" 1") != std::string::npos);
            continue;
        }
        if (a != b) std::printf("    %s: fp8%s | x3%s\n", nm.c_str(), a.c_str(), b.c_str());
        CHECK(a == b);
        if (nm == "pf_hide") pfh = b.find(" 1") != std::string::npos;
        if (nm == "moe_sdf") sdf = b.find(" 1") != std::string::npos;
    }
    CHECK_EQ(names, (int)(sizeof kNames / sizeof kNames[0]));
    CHECK_EQ(own, 3);
    CHECK(pfh);
    CHECK(sdf);
}

/* qfn-on-ds lever QRD (Qwen loop round 71, QUEUE Q138; qsa_split bit 4, RADIANCE_FN4_QRD=1 beside RADIANCE_FN4_QSA_SPLIT=1
 * declares; arch/common/rad_qsa.h): a decode-height step's QSA score + selection split across the four ranks BY ROWS. Rank r
 * issues each trunk QSA layer's qsa_score / qsa_select over its own rows [r q, r q + mine) (q = ceil(T / 16) x 4, mine =
 * min(q, T - r q)) at those query rows and positions, over whole histories, with the bounds the model made once before the first
 * layer (rank 0: the batch's own cu; rank r > 0: iota 0..r q then sub_i32(cu, row r q) into qsa_qrd_cu), into its staging rows;
 * then three all_gather ops (x = q staging rows, y = 4 q rows of sel / nsel / sequ at row 0: rank-major = the step's row order).
 * Checked on all four ranks for a uniform 12 x 4 decode step (48 rows), a mixed-depth 14-sequence step (52 rows, slices crossing
 * sequences), a 37-row step (slices 12 / 12 / 12 / 1) and a 52-row MIXED step (10 decode sequences + a 12-row prefill piece):
 * every row of the step owned once, the gathers pass libr4d's admission arithmetic (numel(y) = 4 numel(x), 16-byte words), one
 * QRD layer a trunk full-attention layer, and every other issue is today's (qsa_split 1) in today's order. The bounds' meaning
 * is checked on the host as the kernels use them: every row of a slice is bracketed by exactly the sequence its absolute row is
 * in (qsa_select's per-row bracket) and qsa_score_mx's tile walk never meets an unbracketed row before the slice's end.
 * Controls: bit 4 without RADIANCE_FN4_QRD = today; the declare alone (bit 1) = today; a 20-row step (3 q >= T) and a 12-row step
 * keep today's issue; mutation controls: rank 0's slice for every rank fails the coverage, and the bounds less r q + 1 fail the
 * bracket check. */
TEST(flashnext_qrd_scores_a_quarter_of_the_decode_rows_a_rank_and_gathers_the_selections) {
    MetaKV mk = q4_small();
    const RadModelMeta& meta = *mk.meta();
    struct Iss { std::string op; int64_t n; std::vector<RadOperand> a; int lane; };
    struct Out { std::vector<Iss> list; const int32_t* pos = nullptr; const int32_t* cu = nullptr; std::vector<int32_t> cuv;
                 rad_buf sel = 0, nsel = 0, sequ = 0, qsel = 0, qnsel = 0, qsequ = 0, qcu = 0, qiota = 0, q = 0, qpart = 0;
                 int64_t lw = 0, qw = 0, qd = 0; int full = 0; bool fail = false; };
    auto run = [&](const std::vector<int>& dq, const std::vector<int>& pq, int32_t pctx, int flag, bool qrd_decl,
                   int rank) -> Out {
        Out o;
        setenv("RADIANCE_FN4_QSA_SPLIT", "1", 1);
        if (qrd_decl) setenv("RADIANCE_FN4_QRD", "1", 1); else unsetenv("RADIANCE_FN4_QRD");
        RadBuilder b;
        b.encs = { { "draft_head", u2_head() } };
        RadBuildCtx ctx = q4_ctx(rank, 4, 16);
        const int drc = stderr_of_rc([&] { return qwen4exp_fp8::declare(&b, &meta, &ctx); });
        CHECK_EQ(drc, RAD_OK);
        if (drc != RAD_OK) { o.fail = true; return o; }
        qwen4exp_fp8::Model& m = qwen4exp_fp8::g_model[rank];
        o.sel = m.qsaw.sel; o.nsel = m.qsaw.nsel; o.sequ = m.qsaw.sequ; o.q = m.qsaw.q; o.qpart = m.qsaw.qpart;
        o.qsel = m.qsaw.qrd_sel; o.qnsel = m.qsaw.qrd_nsel; o.qsequ = m.qsaw.qrd_sequ; o.qcu = m.qsaw.qrd_cu;
        o.qiota = m.qsaw.qrd_iota; o.qd = m.qsacfg.qrd_rows;
        o.lw = m.qsacfg.topk + 1;
        o.qw = m.qsacfg.heads * m.qsacfg.head_dim;
        for (const auto& l : m.layers) o.full += l.full ? 1 : 0;
        rad::arch::fn4_qsasplit_flag().store(flag);
        const auto k = kit(b, dq, pq, pctx);
        k->b.positions_h = k->pos.data();
        o.pos = k->b.positions;
        o.cu = k->b.cu_seqlens;
        o.cuv = k->cu;
        const auto v = run_passes(b, qwen4exp_fp8::step, { k.get() }, rank, 4);
        rad::arch::fn4_qsasplit_flag().store(0);
        CHECK_PASSES(b, v);
        const RadCtx& c = *v[0];
        o.fail = !c.step_fail.empty();
        for (size_t i = 0; i < c.issues.size(); ++i) {
            const RecOp* op = b.op_of(c.issues[i].op);
            if (op) o.list.push_back({ op->op, c.issues[i].n, c.issues[i].opd, c.issues[i].lane });
        }
        unsetenv("RADIANCE_FN4_QRD");
        unsetenv("RADIANCE_FN4_QSA_SPLIT");
        return o;
    };
    /* the list without the QSA selection's own issues (today's split forms and QRD's) */
    auto rest = [](const Out& o) {
        std::vector<std::pair<std::string, int64_t>> l;
        for (const Iss& i : o.list) {
            if (i.op == "qsa_score" || i.op == "qsa_select" || i.op == "qsa_score_part" || i.op == "qsa_select_part" ||
                i.op == "qsa_select_merge")
                continue;
            if (i.op == "all_gather" && !i.a.empty() &&
                (i.a[0].handle == o.qsel || i.a[0].handle == o.qnsel || i.a[0].handle == o.qsequ ||
                 (o.qpart && i.a[0].handle == o.qpart)))
                continue;
            if ((i.op == "iota" || i.op == "sub_i32") && !i.a.empty() &&
                (i.a.back().handle == o.qiota || i.a.back().handle == o.qcu) && (o.qiota || o.qcu))
                continue;
            l.push_back({ i.op, i.n });
        }
        return l;
    };
    auto names = [](const Out& o) {
        std::vector<std::pair<std::string, int64_t>> l;
        for (const Iss& i : o.list) l.push_back({ i.op, i.n });
        return l;
    };
    auto qrd_gathers = [](const Out& o) {
        int g = 0;
        for (const Iss& i : o.list)
            if (i.op == "all_gather" && !i.a.empty() && o.qsel && (i.a[0].handle == o.qsel || i.a[0].handle == o.qnsel ||
                                                                  i.a[0].handle == o.qsequ))
                ++g;
        return g;
    };
    /* the sequence a row of the bounds `cu` belongs to, as the kernels find it (the lowest i with cu[i] <= m < cu[i + 1]) */
    auto bracket = [](const std::vector<int32_t>& cu, int64_t m) -> int {
        for (size_t i = 0; i + 1 < cu.size(); ++i)
            if (m >= cu[i] && m < cu[i + 1]) return (int)i;
        return -1;
    };
    /* rows [0, mine) of a slice at `base` under the bounds less `sub`: each row's bracket = its absolute row's sequence, and
     * qsa_score_mx's walk of each 16-row tile meets no unbracketed row before the slice's end */
    auto bounds_ok = [&](const std::vector<int32_t>& cu, int64_t base, int64_t mine, int64_t sub) -> bool {
        std::vector<int32_t> cs(cu);
        for (int32_t& x : cs) x -= (int32_t)sub;
        for (int64_t m = 0; m < mine; ++m)
            if (bracket(cs, m) != bracket(cu, base + m) || bracket(cs, m) < 0) return false;
        for (int64_t m0 = 0; m0 < mine; m0 += 16) {
            const int64_t mlim = std::min<int64_t>(m0 + 16, mine);
            for (int64_t m = m0; m < mlim;) {
                const int s = bracket(cs, m);
                if (s < 0) return false;
                m = std::min<int64_t>(cs[(size_t)s + 1], mlim);
            }
        }
        return true;
    };
    /* one rank's QRD issues: the prep, then per trunk QSA layer [score, select] over its rows and the three gathers */
    auto check_rank = [&](const Out& o, int rank, int64_t T, int64_t S, int64_t* base_out, int64_t* mine_out) -> int {
        const int64_t q = ((T + 15) / 16) * 4, base = rank * q;
        const int64_t mine = T - base <= 0 ? 0 : std::min<int64_t>(q, T - base);
        *base_out = base; *mine_out = mine;
        int iota = 0, sub = 0, layers = 0;
        size_t first_score = SIZE_MAX, prep_at = SIZE_MAX;
        for (size_t i = 0; i < o.list.size(); ++i) {
            const Iss& a = o.list[i];
            if (a.op == "qsa_score" && first_score == SIZE_MAX) first_score = i;
            if (a.op == "iota" && a.a.size() == 1 && a.a[0].handle == o.qiota) {
                ++iota;
                if (a.n != base + 1 || a.a[0].rows != base + 1 || a.lane != 0) return -1;
            }
            if (a.op == "sub_i32" && a.a.size() == 3 && a.a[2].handle == o.qcu) {
                ++sub; prep_at = i;
                if (a.n != S + 1 || (const int32_t*)a.a[0].raw != o.cu || a.a[0].rows != S + 1) return -2;
                if (a.a[1].handle != o.qiota || a.a[1].offset != base || a.a[1].rows != 1 || a.a[2].rows != S + 1) return -3;
            }
        }
        if (rank == 0 ? (iota != 0 || sub != 0) : (iota != 1 || sub != 1 || prep_at > first_score)) return -4;
        for (size_t i = 0; i < o.list.size(); ++i) {
            const Iss& g0 = o.list[i];
            if (g0.op != "all_gather" || g0.a.size() != 2 || g0.a[0].handle != o.qsel) continue;
            if (i + 2 >= o.list.size() || i < 2) return -5;
            const Iss &g1 = o.list[i + 1], &g2 = o.list[i + 2], &sc = o.list[i - 2], &se = o.list[i - 1];
            /* the gathers: x = the q staging rows, y = 4 q rows at row 0; numel(y) = 4 numel(x), 16-byte words */
            if (g0.a[0].offset != 0 || g0.a[0].rows != q || g0.a[1].handle != o.sel || g0.a[1].offset != 0 ||
                g0.a[1].rows != 4 * q || (q * o.lw * 4) % 16 || q > o.qd || g0.lane != 0)
                return -6;
            if (g1.op != "all_gather" || g1.a[0].handle != o.qnsel || g1.a[0].rows != q || g1.a[1].handle != o.nsel ||
                g1.a[1].offset != 0 || g1.a[1].rows != 4 * q || (q * 4) % 16 || g1.lane != 0)
                return -7;
            if (g2.op != "all_gather" || g2.a[0].handle != o.qsequ || g2.a[0].rows != q || g2.a[1].handle != o.sequ ||
                g2.a[1].offset != 0 || g2.a[1].rows != 4 * q || g2.lane != 0)
                return -8;
            /* the score + select over the rank's rows, at its bounds */
            if (sc.op != "qsa_score" || sc.n != mine || sc.a[0].handle != o.q || sc.a[0].offset != base * o.qw ||
                sc.a[0].rows != mine || sc.a[5].rows != mine)
                return -9;
            const bool cu_ok = rank == 0 ? ((const int32_t*)sc.a[3].raw == o.cu && sc.a[3].rows == S + 1)
                                         : (sc.a[3].handle == o.qcu && sc.a[3].rows == S + 1 && sc.a[3].offset == 0);
            if (!cu_ok) return -10;
            if (se.op != "qsa_select" || se.n != mine || (const int32_t*)se.a[3].raw != o.pos + base || se.a[3].rows != mine)
                return -11;
            if (se.a[4].handle != sc.a[3].handle || se.a[4].raw != sc.a[3].raw || se.a[4].rows != S + 1) return -12;
            if (se.a[5].handle != o.qsel || se.a[5].offset != 0 || se.a[5].rows != mine || se.a[6].handle != o.qnsel ||
                se.a[6].rows != mine || se.a[7].handle != o.qsequ || se.a[7].rows != mine)
                return -13;
            ++layers;
        }
        return layers;
    };
    struct Shape { std::vector<int> dq, pq; int32_t pctx; };
    const std::vector<Shape> shapes = {
        { std::vector<int>(12, 4), {}, 0 },                                     /* 48 rows, uniform */
        { { 4, 3, 4, 4, 3, 4, 4, 3, 4, 4, 4, 4, 4, 3 }, {}, 0 },              /* 52 rows, slices cross sequences */
        { { 4, 4, 4, 4, 4, 4, 4, 4, 3, 2 }, {}, 0 },                          /* 37 rows: 12 / 12 / 12 / 1 */
        { std::vector<int>(10, 4), { 12 }, 3000 },                             /* 52 rows MIXED */
    };
    for (const Shape& sh : shapes) {
        int64_t T = 0;
        for (int x : sh.dq) T += x;
        for (int x : sh.pq) T += x;
        const int64_t S = (int64_t)(sh.dq.size() + sh.pq.size());
        std::vector<int> owned((size_t)T, 0), mutated((size_t)T, 0);
        int64_t base0 = 0, mine0 = 0;
        for (int rank = 0; rank < 4; ++rank) {
            const Out today = run(sh.dq, sh.pq, sh.pctx, 1, false, rank);
            const Out decl  = run(sh.dq, sh.pq, sh.pctx, 1, true, rank);    /* the declare alone */
            const Out nd    = run(sh.dq, sh.pq, sh.pctx, 5, false, rank);   /* bit 4 without the declare */
            const Out qr    = run(sh.dq, sh.pq, sh.pctx, 5, true, rank);
            CHECK(!today.fail);
            CHECK(!decl.fail);
            CHECK(!nd.fail);
            CHECK(!qr.fail);
            CHECK(qr.qsel != 0 && qr.qcu != 0 && qr.qd == 16);
            CHECK_EQ(nd.qsel, 0u);
            CHECK(names(nd) == names(today));      /* inert without the declare */
            CHECK(names(decl) == names(today));    /* the declare alone issues today's list */
            CHECK(rest(qr) == rest(today));        /* every other issue: today's, in today's order */
            CHECK(names(qr) != names(today));
            int64_t base = 0, mine = 0;
            const int layers = check_rank(qr, rank, T, S, &base, &mine);
            CHECK_EQ(layers, qr.full);             /* one QRD layer a trunk full-attention layer */
            CHECK_EQ(qrd_gathers(qr), 3 * qr.full);
            CHECK(mine > 0);
            CHECK(bounds_ok(qr.cuv, base, mine, base));
            if (rank > 0) CHECK(!bounds_ok(qr.cuv, base, mine, base + 1));   /* mutation control: the bounds one row off */
            for (int64_t r = base; r < base + mine; ++r) ++owned[(size_t)r];
            if (rank == 0) { base0 = base; mine0 = mine; }
            for (int64_t r = base0; r < base0 + mine0; ++r) ++mutated[(size_t)r];   /* rank 0's slice for every rank */
        }
        bool once = true, mut_once = true;
        for (int h : owned) once = once && h == 1;
        for (int h : mutated) mut_once = mut_once && h == 1;
        CHECK(once);
        CHECK(!mut_once);   /* mutation control */
    }
    {   /* a 20-row step (3 q >= T: rank 3 would own nothing) and a 12-row step: today's issue under bit 4 */
        for (const std::vector<int>& dq : { std::vector<int>(5, 4), std::vector<int>(3, 4) }) {
            const Out today = run(dq, {}, 0, 1, true, 3);
            const Out qr = run(dq, {}, 0, 5, true, 3);
            CHECK(!today.fail);
            CHECK(!qr.fail);
            CHECK(names(qr) == names(today));
            CHECK_EQ(qrd_gathers(qr), 0);
        }
    }
}

/* Qwen tp8 step S1 (Qwen loop round 29, COORD 15:05, FINDINGS DEV note 15:28): arch/qwen4exp_fp8/qfn_layers.h -- a node's trunk-layer
 * ranges (RADIANCE_FN4_LAYERS / _MODE), host arithmetic only: the parse (merged adjacent ranges, every layer = the published engine,
 * malformed / overlapping / out-of-range refused), the leader (holds the last layer), a strict node's pair W(h, t) with the PLE layer
 * below h (refused when the crossing would need token ids), and the crossing's row bytes (Flash-Next: 20,480 B + the hc_ss scales). */
TEST(flashnext_layers_ranges_parse_pairs_and_crossing_bytes) {
    namespace L = rad::arch::qfnlayers;
    const int n = 48, ple = 1;   /* Flash-Next: 48 trunk layers, the PLE table at layer 1 (0-based; qwen4exp ple_layer) */
    L::Spec s;
    std::string err;
    CHECK_EQ(L::parse(nullptr, nullptr, n, &s, &err), 0);
    CHECK(!s.on);
    CHECK(s.held(0) && s.held(47));
    CHECK_EQ(L::parse("0:48", "proxy", n, &s, &err), 0);   /* every layer = the published engine */
    CHECK(!s.on);
    CHECK_EQ(L::parse("0:24,24:48", nullptr, n, &s, &err), 0);   /* adjacent ranges merge: every layer */
    CHECK(!s.on);
    CHECK_EQ(L::parse("0:2,26:48", "strict", n, &s, &err), 0);
    CHECK(s.on && s.strict && s.leader);
    CHECK_EQ(s.n_own, 24);
    CHECK(s.text == "0:2,26:48");
    CHECK(s.held(0) && s.held(1) && !s.held(2) && !s.held(25) && s.held(26) && s.held(47));
    int h = -1, t = -1;
    CHECK_EQ(L::pair_of(s, n, ple, &h, &t, &err), 0);
    CHECK_EQ(h, 2);
    CHECK_EQ(t, 26);
    CHECK_EQ(L::parse("2:26", "strict", n, &s, &err), 0);
    CHECK(s.on && !s.leader && s.first == 2 && s.last == 25);
    CHECK_EQ(L::pair_of(s, n, ple, &h, &t, &err), 0);
    CHECK_EQ(h, 2);
    CHECK_EQ(t, 26);
    /* negative controls: the PLE layer past the cut, a leader without layer 0, a two-range follower, a proxy spec */
    CHECK_EQ(L::parse("0:1,26:48", "strict", n, &s, &err), 0);
    CHECK_EQ(L::pair_of(s, n, ple, &h, &t, &err), -1);
    CHECK(err.find("PLE layer 1") != std::string::npos);
    CHECK_EQ(L::parse("1:2,26:48", "strict", n, &s, &err), 0);
    CHECK_EQ(L::pair_of(s, n, ple, &h, &t, &err), -1);
    CHECK_EQ(L::parse("2:10,12:20", "strict", n, &s, &err), 0);
    CHECK_EQ(L::pair_of(s, n, ple, &h, &t, &err), -1);
    CHECK_EQ(L::parse("24:48", nullptr, n, &s, &err), 0);
    CHECK(s.on && !s.strict && s.leader);
    CHECK_EQ(L::pair_of(s, n, ple, &h, &t, &err), -1);
    /* malformed / overlapping / out of range */
    for (const char* bad : { "0:49", "5:5", "10:2", "0:10,5:20", "0:10,", "a:b", "0-10", "0:10;20:30", ":4" }) {
        err.clear();
        CHECK_EQ(L::parse(bad, nullptr, n, &s, &err), -1);
        CHECK(!err.empty());
    }
    CHECK_EQ(L::parse("0:24", "fast", n, &s, &err), -1);
    /* the crossing row: 4 streams x 2,560 bf16 = 20,480 B; with the hc_ss scales + 16 B */
    CHECK_EQ(L::crossing_row_bytes(4, 2560, false), (int64_t)20480);
    CHECK_EQ(L::crossing_row_bytes(4, 2560, true), (int64_t)20512);   /* + the hc_ss row, [T, 8] f32 */
}

/* Qwen tp8 S2 (Qwen loop round 30): this test binary links no core, so the pipeline's weak entry points are faked here -- off
 * (one machine: rad_pp_query answers nodes 1) unless a case turns them on; the crossings a declare names are recorded. */
namespace {
struct FakePp { bool on = false; RadPpInfo info{}; int64_t row[RAD_PP_N_RINGS] = {}; int parts[RAD_PP_N_RINGS] = {};
                std::vector<int32_t> segs; int seg_calls = 0; };
FakePp& fake_pp() { static FakePp f; return f; }
}  /* namespace */
extern "C" int rad_pp_info(RadPpInfo* out) {
    if (!fake_pp().on) return -1;
    *out = fake_pp().info;
    return 0;
}
extern "C" void rad_pp_crossing(int ring, int64_t row_bytes, int parts) {
    if (ring >= 0 && ring < RAD_PP_N_RINGS) { fake_pp().row[ring] = row_bytes; fake_pp().parts[ring] = parts; }
}
/* Qwen tp8 S6 (round 32): the segment boundaries a declare names (the last call wins, as the core's) */
extern "C" void rad_pp_segments(const int32_t* bounds, int n) {
    fake_pp().segs.assign(bounds, bounds + (n > 0 ? n : 0));
    ++fake_pp().seg_calls;
}

/* Qwen tp8 S2: a node of the two-node pipeline (--pp-nodes 2 --pp-rank r --pp-cut h,t; here the fake rad_pp_info) declares its
 * strict part of W(2, 6) on the eight-layer fixture (PLE at layer 1, attention at 3 and 7) at four ranks: the leader the weights /
 * KV binds of layers 0, 1, 6, 7, the embedding, lm_head and the MTP head (blk.8), stage_send X1 + stage_recv X2; the follower
 * layers 2..5 only, no embedding / head / drafter / PLE, stage_recv X1 + stage_send X2; both name the crossings at 20,480 B a
 * row and 1 part with and without RADIANCE_FN4_HC_SS=1 (S3a: the scales do not cross); without the core's rings a pass fails. Controls: the fake
 * off = the published declare (graph fingerprint); refusals: a cut with the PLE layer at h (W(1, 6)), the last layer on the
 * follower (W(2, 8)), RADIANCE_FN4_LAYERS beside --pp-nodes 2. S5 prerequisite (round 31): both nodes declare the same KV groups
 * in the same order with the same geometry (= the one-machine list; the follower's PLE state groups bound to layer 1, not zero). */
TEST(flashnext_pp_nodes_declare_their_part_and_the_crossings) {
    MetaKV mk = q4_small();
    const RadModelMeta& meta = *mk.meta();
    const int NL = 8;
    auto layer_of = [](const std::string& name) { return name.rfind("blk.", 0) == 0 ? std::atoi(name.c_str() + 4) : -1; };
    auto declare = [&](int node, int h, int t, int rank, RadBuilder& b) {
        FakePp& f = fake_pp();
        f = FakePp{};
        f.on = node >= 0;
        f.info.nodes = 2; f.info.rank = node; f.info.cut_h = h; f.info.cut_t = t; f.info.lanes = 1;
        b.encs = { { "draft_head", u2_head() } };
        RadBuildCtx ctx = q4_ctx(rank, 4);
        const int rc = stderr_of_rc([&] { return qwen4exp_fp8::declare(&b, &meta, &ctx); });
        f.on = false;
        return rc;
    };
    for (int ss : { 0, 1 }) {
        if (ss) setenv("RADIANCE_FN4_HC_SS", "1", 1); else unsetenv("RADIANCE_FN4_HC_SS");
        for (int rank = 0; rank < 4; ++rank) {
            RadBuilder b0;
            REQUIRE_EQ(declare(-1, 0, 0, rank, b0), RAD_OK);   /* control: one machine */
            CHECK(!qwen4exp_fp8::g_model[rank].pp);
            const uint64_t g0 = graph_hash(b0);
            RadBuilder b0b;
            REQUIRE_EQ(declare(-1, 2, 6, rank, b0b), RAD_OK);
            CHECK_EQ(graph_hash(b0b), g0);
            /* S5 prerequisite (round 31): both nodes' KV groups by position -- name, kind, geometry, zero (the engine indexes them
             * by position on both nodes); the one-machine control's list is the leader's */
            auto kv_list = [](const RadBuilder& x) {
                std::vector<std::string> v;
                for (const RecKV& k : x.kv_groups)
                    v.push_back(k.name + " " + std::to_string((int)k.d.kind) + " " + std::to_string((int)k.d.dtype) + " " +
                                std::to_string((long long)k.d.conv_width) + " " + std::to_string((long long)k.d.n_head_kv) + " " +
                                std::to_string((long long)k.d.head_dim) + " " + std::to_string((long long)k.d.window) +
                                (k.zero ? " zero" : ""));
                return v;
            };
            std::vector<std::string> kvn[2];
            for (int node : { 0, 1 }) {
                RadBuilder b;
                REQUIRE_EQ(declare(node, 2, 6, rank, b), RAD_OK);
                kvn[node] = kv_list(b);
                const qwen4exp_fp8::Model& m = qwen4exp_fp8::g_model[rank];
                CHECK(m.pp && m.lr.on && m.lr.strict);
                CHECK_EQ(m.pp_rank, node);
                CHECK_EQ(m.lr.leader, node == 0);
                std::set<int> want;
                for (int l = 0; l < NL; ++l) if ((l >= 2 && l < 6) == (node == 1)) want.insert(l);
                std::set<int> wl, kl;
                bool tok = false, head = false, mtp = false;
                for (const RecWeight& w : b.weights) {
                    const int l = layer_of(w.name);
                    if (l >= 0 && l < NL) wl.insert(l);
                    mtp = mtp || l == NL;
                    tok = tok || w.name == "token_embd.weight";
                    head = head || w.name == "output.weight";
                }
                for (const auto& bd : b.binds) if (bd.first < NL) kl.insert(bd.first);
                CHECK(wl == want);
                /* the follower binds the PLE layer (1) to its two state groups too (S5 prerequisite, pp_ple_groups) */
                std::set<int> wantk = want;
                if (node == 1) wantk.insert(1);
                CHECK(kl == wantk);
                int ple_groups = 0;
                for (const auto& bd : b.binds)
                    if (bd.first == 1 && bd.second >= 1 && bd.second <= b.kv_groups.size() &&
                        b.kv_groups[bd.second - 1].name.find("kv_ple_") != std::string::npos) ++ple_groups;
                CHECK_EQ(ple_groups, 2);
                CHECK_EQ(tok, node == 0);
                CHECK_EQ(head, node == 0);
                CHECK_EQ(mtp, node == 0);
                CHECK_EQ((int)b.drafter.kind, node == 0 ? (int)RAD_DRAFT_SERIAL : 0);
                CHECK_EQ(m.ple_layer, node == 0 ? (int64_t)1 : (int64_t)-1);
                int send0 = 0, recv0 = 0, send1 = 0, recv1 = 0, embed = 0, logits = 0;
                for (const RecOp& o : b.ops) {
                    int ring = -1, parts = -1;
                    for (const RecParam& q : o.p) { if (q.key == "ring") ring = (int)q.ival; if (q.key == "parts") parts = (int)q.ival; }
                    if (o.op == "stage_send" || o.op == "stage_recv") {
                        CHECK_EQ(parts, 1);   /* the stream alone (S3a: the hc_ss scales do not cross) */
                        CHECK_EQ(o.op == "stage_send" ? (int)o.reads.size() : (int)o.writes.size(), 1);
                    }
                    send0 += o.op == "stage_send" && ring == RAD_PP_X1;
                    recv0 += o.op == "stage_recv" && ring == RAD_PP_X1;
                    send1 += o.op == "stage_send" && ring == RAD_PP_X2;
                    recv1 += o.op == "stage_recv" && ring == RAD_PP_X2;
                    embed += o.op == "embed_lookup";
                    logits += o.op == "logits_gemm";
                }
                CHECK_EQ(send0, node == 0 ? 1 : 0);
                CHECK_EQ(recv0, node == 1 ? 1 : 0);
                CHECK_EQ(send1, node == 1 ? 1 : 0);
                CHECK_EQ(recv1, node == 0 ? 1 : 0);
                CHECK_EQ(embed > 0, node == 0);
                CHECK_EQ(logits > 0, node == 0);
                CHECK_EQ(fake_pp().row[RAD_PP_X1], (int64_t)(4 * 2560 * 2));
                CHECK_EQ(fake_pp().row[RAD_PP_X2], (int64_t)(4 * 2560 * 2));
                CHECK_EQ(fake_pp().parts[RAD_PP_X1], 1);
                CHECK_EQ(fake_pp().parts[RAD_PP_X2], 1);
                /* without the core's rings a pass fails at its first crossing (S3a: flashnext_pp_parts_* runs them) */
                const auto dc = kit(b, { 1, 1 }, {});
                const auto v = run_passes(b, qwen4exp_fp8::step, { dc.get() }, rank, 4);
                CHECK(!v[0]->step_fail.empty());
            }
            CHECK(kvn[0] == kv_list(b0));
            CHECK(kvn[1] == kvn[0]);
            if (kvn[1] != kvn[0] && rank == 0)
                for (int node : { 0, 1 })
                    for (const std::string& k : kvn[node]) fprintf(stderr, "    node %d: %s\n", node, k.c_str());
            RadBuilder r1, r2, r3;
            CHECK_EQ(declare(0, 1, 6, rank, r1), RAD_E_UNSUPPORTED);   /* the PLE layer (1) at the cut: X1 would need the ids */
            CHECK_EQ(declare(1, 1, 6, rank, r1), RAD_E_UNSUPPORTED);
            CHECK_EQ(declare(1, 2, 8, rank, r2), RAD_E_INVAL);          /* the follower would hold the last layer */
            setenv("RADIANCE_FN4_LAYERS", "2:6", 1);
            CHECK_EQ(declare(1, 2, 6, rank, r3), RAD_E_INVAL);          /* two names for the layers */
            unsetenv("RADIANCE_FN4_LAYERS");
        }
    }
    unsetenv("RADIANCE_FN4_HC_SS");
    fake_pp() = FakePp{};
}

/* Qwen tp8 S3a / S3b (Qwen loop round 30): a pipeline node's serial and pipelined passes by part, W(2, 6) on the eight-layer fixture at four
 * ranks with the hc_ss handoff declared (it does not cross: 1 part), fake rings: the leader's WHOLE pass = embedding, layers 0-1, X1's send, X2's
 * receive, layers 6-7, the mixer and the head; its HEAD part ends with X1's send (no layer past 1, no head); its TAIL part starts
 * at X2's receive (no embedding, no layer below 6) and ends with the head; the follower's pass = X1's receive first, layers 2-5,
 * X2's send last (no embedding, no head). Each stage op carries the step's rows of h_wide. Decode, a two-prompt
 * prefill and a MIXED step; every pass lints clean and fails nothing; the leader's verify + MTP history + round run, a drafter
 * pass on the follower is refused. S3b: the same parts of a 3,840-row pipelined prefill in a spanned start with the published SP
 * switches (the blocks' all-reduces on lane 1, the stage ops on lane 0). S3b-SP (round 31): those passes run SP-hc (hc_sp 2 + P2S
 * + PSP) and a MIXED step runs SP-serial (one run, and sp_serial 2's two halves on lane 1) on every part; a sending node gathers
 * the wide stream's rows (all_gather_rows over h_wide) after its last layer and before its send, lane 0 joined behind lane 1's
 * gathers; without an SP form no gather precedes a send. S3c (round 31): a node's decode pass has a pass key. */
TEST(flashnext_pp_parts_issue_the_crossings_at_the_cut) {
    setenv("RADIANCE_FN4_HC_SS", "1", 1);
    MetaKV mk = q4_small();
    const RadModelMeta& meta = *mk.meta();
    const int NL = 8;
    static RadPpRing rings[RAD_PP_N_RINGS];
    auto layer_of = [](const std::string& name) { return name.rfind("blk.", 0) == 0 ? std::atoi(name.c_str() + 4) : -1; };
    /* the issue sequence of one pass against its part: stage ops (ring), layers of weight-reading ops, the embedding, the head */
    /* sp_form (round 31, S3b-SP): the pass ran an SP form (SP-hc pieces or SP-serial runs), so every rank holds only its rows of
     * the wide stream after a layer's write: a sending node gathers them (all_gather_rows over h_wide) after its last layer's
     * ops and before its send, and lane 0 waits for lane 1 in between where the gathers went to lane 1. Without an SP form
     * no such gather precedes a send. */
    auto check_pass = [&](const RadBuilder& b, const RadCtx& c, int arm, int64_t T, bool* lane1_ar, rad_buf hb, bool sp_form) {
        int i_send1 = -1, i_recv1 = -1, i_send2 = -1, i_recv2 = -1, i_embed = -1, i_logits = -1, n_stage = 0;
        int first_layer_at = -1, last_layer_at = -1, lo_max = -1, hi_min = 1 << 30;
        std::vector<int> agh;   /* the wide stream's gathers, by issue */
        std::set<int> layers;
        *lane1_ar = false;
        for (size_t i = 0; i < c.issues.size(); ++i) {
            const RecOp* o = b.op_of(c.issues[i].op);
            if (!o) continue;
            int ring = -1;
            for (const RecParam& q : o->p) if (q.key == "ring") ring = (int)q.ival;
            /* a collective on the second lane (the SP forms reduce-scatter and gather in place of the all-reduce) */
            if ((o->op == "all_reduce" || o->op == "reduce_scatter_rows" || o->op == "all_gather_rows") && c.issues[i].lane == 1)
                *lane1_ar = true;
            if (o->op == "all_gather_rows" && std::find(o->reads.begin(), o->reads.end(), hb) != o->reads.end())
                agh.push_back((int)i);
            if (o->op == "stage_send" || o->op == "stage_recv") {
                ++n_stage;
                int& at = o->op == "stage_send" ? (ring == RAD_PP_X1 ? i_send1 : i_send2) : (ring == RAD_PP_X1 ? i_recv1 : i_recv2);
                CHECK_EQ(at, -1);
                at = (int)i;
                CHECK_EQ(c.issues[i].lane, 0);
                CHECK_EQ((int)c.issues[i].opd.size(), 2);   /* the ring + h_wide (the hc_ss scales do not cross) */
                CHECK_EQ(c.issues[i].opd[1].rows, T);
            }
            if (o->op == "embed_lookup" && i_embed < 0) i_embed = (int)i;
            if (o->op == "logits_gemm") i_logits = (int)i;
            for (rad_weight w : o->w)
                if (w && w <= b.weights.size()) {
                    const int l = layer_of(b.weights[w - 1].name);
                    if (l < 0 || l >= NL) continue;
                    layers.insert(l);
                    if (first_layer_at < 0) first_layer_at = (int)i;
                    last_layer_at = (int)i;
                    if (l < 2) lo_max = std::max(lo_max, (int)i);
                    if (l >= 6) hi_min = std::min(hi_min, (int)i);
                }
        }
        const int nis = (int)c.issues.size();
        /* the gathers between the sending node's last layer op (lo_max: layer h - 1 on the leader; last_layer_at on the
         * follower) and its send */
        auto gathers_before = [&](int from, int send) {
            if (send < 0) return;
            int n = 0, last = -1;
            for (int i : agh) if (i > from && i < send) { ++n; last = i; }
            CHECK_EQ(n > 0, sp_form);
            if (n == 0 || c.issues[(size_t)last].lane != 1) return;
            bool joined = false;   /* lane 0 waits for lane 1 after the last gather, before the send */
            for (const RecJoin& j : c.joins) if (j.from == 1 && j.to == 0 && (int)j.at > last && (int)j.at <= send) joined = true;
            CHECK(joined);
        };
        if (arm == 0 || arm == 1) gathers_before(lo_max, i_send1);
        if (arm == 3) gathers_before(last_layer_at, i_send2);
        if (arm == 0) {
            CHECK_EQ(n_stage, 2);
            CHECK(i_embed >= 0 && i_embed < first_layer_at);
            CHECK(lo_max < i_send1 && i_send1 < i_recv2 && i_recv2 < hi_min);
            CHECK(i_logits > i_recv2);
            CHECK(layers == (std::set<int>{ 0, 1, 6, 7 }));
        } else if (arm == 1) {
            CHECK_EQ(n_stage, 1);
            CHECK_EQ(i_send1, nis - 1);
            CHECK_EQ(i_logits, -1);
            CHECK(layers == (std::set<int>{ 0, 1 }));
        } else if (arm == 2) {
            CHECK_EQ(n_stage, 1);
            CHECK_EQ(i_embed, -1);
            CHECK(i_recv2 >= 0 && i_recv2 < first_layer_at);
            CHECK(i_logits > last_layer_at);
            CHECK(layers == (std::set<int>{ 6, 7 }));
        } else {
            CHECK_EQ(n_stage, 2);
            CHECK_EQ(i_embed, -1);
            CHECK_EQ(i_logits, -1);
            CHECK(i_recv1 >= 0 && i_recv1 < first_layer_at);
            CHECK_EQ(i_send2, nis - 1);
            CHECK(layers == (std::set<int>{ 2, 3, 4, 5 }));
        }
    };
    for (int span : { 0, 1 })   /* 0: serial steps (S3a); 1: a spanned start's pipelined prefill (S3b), the published SP switches on */
    for (int rank = 0; rank < 4; ++rank)
        for (int arm : { 0, 1, 2, 3 }) {   /* 0: leader WHOLE, 1: leader HEAD, 2: leader TAIL, 3: follower */
            const int node = arm == 3 ? 1 : 0;
            if (span) {
                setenv("RADIANCE_FN4_SPHC", "1", 1);
                setenv("RADIANCE_FN4_P2X", "1", 1);
                setenv("RADIANCE_FN4_GATHER_INV", "1", 1);
                setenv("RADIANCE_FN4_SPSERIAL", "1", 1);
            }
            FakePp& f = fake_pp();
            f = FakePp{};
            f.on = true;
            f.info.nodes = 2; f.info.rank = node; f.info.cut_h = 2; f.info.cut_t = 6; f.info.lanes = arm == 1 || arm == 2 ? 2 : 1;
            f.info.part = arm == 1 ? RAD_PP_PART_HEAD : arm == 2 ? RAD_PP_PART_TAIL : RAD_PP_PART_WHOLE;
            for (int k = 0; k < RAD_PP_N_RINGS; ++k) f.info.ring[k] = &rings[k];
            RadBuilder b;
            b.encs = { { "draft_head", u2_head() } };
            RadBuildCtx ctx = q4_ctx(rank, 4);
            if (span) { ctx.max_tok = 8192; ctx.max_mixed_tok = 2048; }
            REQUIRE_EQ(stderr_of_rc([&] { return qwen4exp_fp8::declare(&b, &meta, &ctx); }), RAD_OK);
            qwen4exp_fp8::Model& m = qwen4exp_fp8::g_model[rank];
            REQUIRE(m.pp);
            REQUIRE(m.op_x1 && m.op_x2);
            if (span) {
                CHECK(m.pipe_on);
                qwen4exp_fp8::fn4_sp_flag().store(2);
                qwen4exp_fp8::fn4_pair_flag().store(1);
                qwen4exp_fp8::fn4_hcbi_flag().store(5);
                qwen4exp_fp8::fn4_spser_flag().store(1);
                qwen4exp_fp8::fn4_sproute_flag().store(512);
            }
            std::vector<std::pair<std::vector<int>, std::vector<int>>> shapes;
            /* span: the pipelined prefill (SP-hc pieces under hc_sp 2 + P2S + PSP, round 31) and a MIXED step (SP-serial) */
            if (span) shapes = { { {}, { 2048 + 1792 } }, { { 4, 4, 4, 4 }, { 500 } } };
            else      shapes = { { { 1, 1, 1, 1 }, {} }, { {}, { 64, 64 } }, { { 4, 4 }, { 100 } } };
            for (const auto& dq_pq : shapes) {
                const bool pf = dq_pq.first.empty();
                const auto k = kit(b, dq_pq.first, dq_pq.second, dq_pq.second.empty() ? 0 : (span ? (pf ? 10240 : 4096) : 9000));
                k->b.positions_h = k->pos.data();
                m.spser_noted = 0;
                const auto v = run_passes(b, qwen4exp_fp8::step, { k.get() }, rank, 4);
                CHECK_PASSES(b, v);
                CHECK(v[0]->step_fail.empty());
                bool lane1 = false;
                {   /* S4 lane safety (round 31): a part reads no buffer it did not write first -- the transients by the lint's
                     * 'unwritten', the PERSIST / DERIVED / concurrent ones here -- so another lane's parts issued between this
                     * lane's head and tail (engine_lanes.cpp) cannot change what the tail reads (b_h: X2's receive rewrites it) */
                    std::set<rad_buf> wr;
                    std::vector<std::string> early;
                    for (const RecIssue& is : v[0]->issues) {
                        const RecOp* o = b.op_of(is.op);
                        if (!o) continue;
                        for (rad_buf h : o->reads)
                            if (h && h <= b.bufs.size() && !wr.count(h) && b.bufs[h - 1].d.kind != RAD_BUF_TRANSIENT)
                                early.push_back(b.bufs[h - 1].name + " by " + o->op);
                        for (rad_buf h : o->writes) wr.insert(h);
                    }
                    CHECK(early.empty());
                    if (!early.empty() && rank == 0) fprintf(stderr, "    arm %d T %lld reads first: %s\n", arm, (long long)k->b.n_tok, early[0].c_str());
                }
                check_pass(b, *v[0], arm, k->b.n_tok, &lane1, m.b_h, span == 1);
                CHECK_EQ(lane1, span == 1 && pf);   /* the pipelined form: the blocks' collectives on the second lane */
                if (span && !pf) CHECK_EQ(m.spser_noted, 1);   /* the MIXED step ran SP-serial (one run) on this part */
            }
            if (span) {   /* SP-serial's two halves (sp_serial 2: every collective on the second lane) */
                qwen4exp_fp8::fn4_spser_flag().store(2);
                const auto k = kit(b, { 4, 4, 4, 4 }, { 1000 }, 4096);   /* both halves' parts > 64 rows a rank */
                k->b.positions_h = k->pos.data();
                m.spser_noted = 0;
                const auto v = run_passes(b, qwen4exp_fp8::step, { k.get() }, rank, 4);
                CHECK_PASSES(b, v);
                CHECK(v[0]->step_fail.empty());
                bool lane1 = false;
                check_pass(b, *v[0], arm, k->b.n_tok, &lane1, m.b_h, true);
                CHECK(lane1);
                CHECK_EQ(m.spser_noted, 2);
                qwen4exp_fp8::fn4_spser_flag().store(1);
            }
            /* S3c (round 31): a node's decode pass is recorded, keyed by shape as one machine's (the core mixes the part); was 0
             * on a node since S3a */
            if (!span) {
                const auto dk = kit(b, { 1 }, {});
                std::vector<int32_t> used(64, 4096);
                RadCtx kc{};
                kc.rank = rank; kc.world = 4;
                CHECK(qwen4exp_fp8::pass_key(&kc, &dk->b, used.data()) != 0);
            }
            if (span) {
                qwen4exp_fp8::fn4_sproute_flag().store(0);
                qwen4exp_fp8::fn4_spser_flag().store(0);
                qwen4exp_fp8::fn4_hcbi_flag().store(0);
                qwen4exp_fp8::fn4_pair_flag().store(0);
                qwen4exp_fp8::fn4_sp_flag().store(0);
                rad_dev_free(m.pipe_cu_h, RAD_MEM_HOST_PINNED);
                m.pipe_cu_h = nullptr;
                m.pipe_cu_tried = false;
                unsetenv("RADIANCE_FN4_SPSERIAL");
                unsetenv("RADIANCE_FN4_SPHC");
                unsetenv("RADIANCE_FN4_P2X");
                unsetenv("RADIANCE_FN4_GATHER_INV");
            }
            if (arm == 0 && !span) {   /* the leader's verify, the MTP head's history pass and a round */
                const auto ver = kit(b, std::vector<int>(4, 4), {});
                const auto his = history_pass(b, *ver);
                const auto r2 = round_pass(b, 4, 2);
                const auto v = run_passes(b, qwen4exp_fp8::step, { ver.get(), his.get(), r2.get() }, rank, 4);
                CHECK_PASSES(b, v);
            }
            if (arm == 3 && !span) {   /* no drafter pass on the follower */
                const auto r2 = round_pass(b, 4, 2);
                const auto v = run_passes(b, qwen4exp_fp8::step, { r2.get() }, rank, 4);
                CHECK(!v[0]->step_fail.empty());
            }
            f.on = false;
        }
    unsetenv("RADIANCE_FN4_HC_SS");
    fake_pp() = FakePp{};
}

/* qfn-on-ds Qwen tp8 S7b (Qwen loop round 43; RADIANCE_PP_HEAD_SNAP=1, core Engine::head_stage): the engine names a chunk-end
 * snapshot in a leader's HEAD part with rad_tip_set row -1; the HEAD part (serial steps and a spanned start's pipelined prefill,
 * the published SP switches on) then hands every head layer's state rows -- kv_state + kv_conv of each delta-net layer below
 * h, and the PLE layer's two windows when it lies there -- to the callback exactly once each, right before X1's send (the
 * callback sees the issue count of the send). Negative controls: unnamed -> no call;
 * the TAIL part and the follower -> no call; row -1 on the follower is refused. */
namespace hst {
struct St { int group, layer; size_t at; };
std::vector<St> st;
int cb(void*, int g, int l, void* s) { st.push_back({ g, l, ((RadCtx*)s)->issues.size() }); return 0; }
}  // namespace hst
TEST(flashnext_pp_head_snap_stages_the_head_layers_before_x1) {
    setenv("RADIANCE_FN4_HC_SS", "1", 1);
    MetaKV mk = q4_small();
    const RadModelMeta& meta = *mk.meta();
    static RadPpRing rings[RAD_PP_N_RINGS];
    int named_calls = 0, passes_named = 0;
    for (int span : { 0, 1 })
        for (int arm : { 0, 1, 2, 3 }) {   /* 0: leader HEAD unnamed (control), 1: leader HEAD named, 2: leader TAIL named, 3: follower */
            const int rank = 1, node = arm == 3 ? 1 : 0;
            if (span) {
                setenv("RADIANCE_FN4_SPHC", "1", 1);
                setenv("RADIANCE_FN4_P2X", "1", 1);
                setenv("RADIANCE_FN4_GATHER_INV", "1", 1);
                setenv("RADIANCE_FN4_SPSERIAL", "1", 1);
            }
            FakePp& f = fake_pp();
            f = FakePp{};
            f.on = true;
            f.info.nodes = 2; f.info.rank = node; f.info.cut_h = 2; f.info.cut_t = 6; f.info.lanes = node == 0 ? 2 : 1;
            f.info.part = arm == 2 ? RAD_PP_PART_TAIL : node == 0 ? RAD_PP_PART_HEAD : RAD_PP_PART_WHOLE;
            for (int k = 0; k < RAD_PP_N_RINGS; ++k) f.info.ring[k] = &rings[k];
            RadBuilder b;
            b.encs = { { "draft_head", u2_head() } };
            RadBuildCtx ctx = q4_ctx(rank, 4);
            if (span) { ctx.max_tok = 8192; ctx.max_mixed_tok = 2048; }
            REQUIRE_EQ(stderr_of_rc([&] { return qwen4exp_fp8::declare(&b, &meta, &ctx); }), RAD_OK);
            qwen4exp_fp8::Model& m = qwen4exp_fp8::g_model[rank];
            REQUIRE(m.pp);
            if (span) {
                qwen4exp_fp8::fn4_sp_flag().store(2);
                qwen4exp_fp8::fn4_pair_flag().store(1);
                qwen4exp_fp8::fn4_hcbi_flag().store(5);
                qwen4exp_fp8::fn4_spser_flag().store(1);
                qwen4exp_fp8::fn4_sproute_flag().store(512);
            }
            const bool named = arm >= 1;
            if (named) {
                const int got = qwen4exp_fp8::tip_set(rank, -1, &hst::cb, nullptr);
                CHECK_EQ(got, node == 0 ? 1 : -1);   /* the follower refuses: its head is the leader's */
            }
            /* the state rows the head part must stage: every delta-net layer below h, and the PLE layer's two windows there */
            std::set<std::pair<int, int>> want;
            for (int64_t l = 0; l < 2; ++l)
                if (!m.layers[(size_t)l].full) { want.insert({ (int)m.kv_state, (int)l }); want.insert({ (int)m.kv_conv, (int)l }); }
            if (m.ple_layer >= 0 && m.ple_layer < 2) {
                want.insert({ (int)m.ple.kv_tok, (int)m.ple_layer });
                want.insert({ (int)m.ple.kv_conv, (int)m.ple_layer });
            }
            CHECK(!want.empty());
            std::vector<std::pair<std::vector<int>, std::vector<int>>> shapes;
            if (span) shapes = { { {}, { 2048 + 1792 } }, { { 4, 4, 4, 4 }, { 500 } } };
            else      shapes = { { {}, { 64, 64 } }, { { 4, 4 }, { 100 } } };
            for (const auto& dq_pq : shapes) {
                const bool pf = dq_pq.first.empty();
                const auto k = kit(b, dq_pq.first, dq_pq.second, span ? (pf ? 10240 : 4096) : 9000);
                k->b.positions_h = k->pos.data();
                hst::st.clear();
                const auto v = run_passes(b, qwen4exp_fp8::step, { k.get() }, rank, 4);
                CHECK_PASSES(b, v);
                CHECK(v[0]->step_fail.empty());
                const RadCtx& c = *v[0];
                int i_send1 = -1;
                for (size_t i = 0; i < c.issues.size(); ++i) {
                    const RecOp* o = b.op_of(c.issues[i].op);
                    if (!o || o->op != "stage_send") continue;
                    int ring = -1;
                    for (const RecParam& q : o->p) if (q.key == "ring") ring = (int)q.ival;
                    if (ring == RAD_PP_X1) i_send1 = (int)i;
                }
                if (arm == 1) {
                    REQUIRE(i_send1 >= 0);
                    std::set<std::pair<int, int>> got;
                    for (const hst::St& x : hst::st) {
                        CHECK(got.insert({ x.group, x.layer }).second);   /* each row once */
                        CHECK_EQ(x.at, (size_t)i_send1);                   /* right before X1's send */
                    }
                    CHECK(got == want);
                    named_calls += (int)hst::st.size();
                    ++passes_named;
                } else {
                    CHECK(hst::st.empty());   /* unnamed, the TAIL part, the follower: nothing staged */
                }
            }
            (void)qwen4exp_fp8::tip_set(rank, 0, nullptr, nullptr);   /* clears the head snapshot's callback */
            qwen4exp_fp8::fn4_sproute_flag().store(0);
            qwen4exp_fp8::fn4_spser_flag().store(0);
            qwen4exp_fp8::fn4_hcbi_flag().store(0);
            qwen4exp_fp8::fn4_pair_flag().store(0);
            qwen4exp_fp8::fn4_sp_flag().store(0);
            if (span) {
                unsetenv("RADIANCE_FN4_SPHC");
                unsetenv("RADIANCE_FN4_P2X");
                unsetenv("RADIANCE_FN4_GATHER_INV");
                unsetenv("RADIANCE_FN4_SPSERIAL");
                rad_dev_free(m.pipe_cu_h, RAD_MEM_HOST_PINNED);
                m.pipe_cu_h = nullptr;
                m.pipe_cu_tried = false;
            }
            f.on = false;
        }
    CHECK_EQ(passes_named, 4);
    CHECK(named_calls > 0);
    fprintf(stderr, "    S7b: %d named head passes staged %d state rows, each right before X1's send\n", passes_named, named_calls);
    unsetenv("RADIANCE_FN4_HC_SS");
    fake_pp() = FakePp{};
}

/* Qwen tp8 S6 (Qwen loop round 32; the DS line's tp8 dev M4): RADIANCE_PP_SEG_LAYERS=k on the follower of W(2, 6) (the
 * eight-layer fixture, four ranks, --pp-lanes 2 in the fake): k 1 declares the boundaries 3, 4, 5 and k 2 the boundary 4
 * (rad_pp_segments; a PERSIST ring buffer a rank = the loop-mode header + 20,480 B x max_tok + the trailer; a save and a
 * restore a boundary in loop mode); the leader with the same env and a one-lane follower declare none. Every form a follower
 * pass takes -- serial (decode, two prompts, MIXED), a spanned start's pipelined 3,840-row prefill (SP-hc under hc_sp 2 + P2S +
 * PSP) and MIXED SP-serial (one run, two halves) -- issued as its segments [2, s1) .. [sn, 6): each segment runs only its
 * layers; X1's receive is the first issue of the first segment only, X2's send the last issue of the last only; a later
 * segment's first issue is its boundary's restore and an earlier one's last issue its boundary's save (loop mode, lane 0, the
 * ring buffer + the step's rows of h_wide); no all_gather of h_wide before a save (each rank its own bytes); every segment
 * lints clean and reads no PERSIST / DERIVED buffer it did not write first but the ring its restore reads (lane safety:
 * other lanes' passes run between two segments); and the segments together issue the weight-reading ops of the whole pass,
 * each as often (op, weights, operand rows), so no layer's work is lost or doubled at a boundary. A segment of an undeclared
 * boundary and a leader segment are refused. */
TEST(flashnext_pp_segments_save_and_restore_the_stream) {
    setenv("RADIANCE_FN4_HC_SS", "1", 1);
    MetaKV mk = q4_small();
    const RadModelMeta& meta = *mk.meta();
    const int NL = 8;
    static RadPpRing rings[RAD_PP_N_RINGS];
    auto layer_of = [](const std::string& name) { return name.rfind("blk.", 0) == 0 ? std::atoi(name.c_str() + 4) : -1; };
    auto param = [](const RecOp* o, const char* key) -> long long {
        for (const RecParam& q : o->p) if (q.key == key) return q.ival;
        return -1;
    };
    /* the weight-reading issues of a pass as (op, weights, operand rows) keys, counted */
    auto wkeys = [&](const RadBuilder& b, const RadCtx& c, std::map<std::string, int>* acc) {
        for (const RecIssue& is : c.issues) {
            const RecOp* o = b.op_of(is.op);
            if (!o || o->w.empty()) continue;
            std::string key = o->op;
            for (rad_weight w : o->w) key += "|" + std::to_string((long long)w);
            /* (a connection read's last operand is the write's handed norm scales, `ss`: a read after a boundary's restore
             * computes them itself -- the same bits, docs/OPS.md `ss` -- so the key leaves that operand out) */
            const size_t nopd = o->op.rfind("hc_read", 0) == 0 && !is.opd.empty() ? is.opd.size() - 1 : is.opd.size();
            for (size_t j = 0; j < nopd; ++j) key += "/" + std::to_string((long long)is.opd[j].offset) + ":" +
                                                    std::to_string((long long)is.opd[j].rows);
            ++(*acc)[key];
        }
    };
    for (int span : { 0, 1 })
        for (int k : { 1, 2 })
            for (int rank = 0; rank < 4; ++rank) {
                if (span) {
                    setenv("RADIANCE_FN4_SPHC", "1", 1);
                    setenv("RADIANCE_FN4_P2X", "1", 1);
                    setenv("RADIANCE_FN4_GATHER_INV", "1", 1);
                    setenv("RADIANCE_FN4_SPSERIAL", "1", 1);
                }
                setenv("RADIANCE_PP_SEG_LAYERS", k == 1 ? "1" : "2", 1);
                const std::vector<int32_t> want = k == 1 ? std::vector<int32_t>{ 3, 4, 5 } : std::vector<int32_t>{ 4 };
                FakePp& f = fake_pp();
                f = FakePp{};
                f.on = true;
                f.info.nodes = 2; f.info.rank = 1; f.info.cut_h = 2; f.info.cut_t = 6; f.info.lanes = 2;
                f.info.part = RAD_PP_PART_WHOLE;
                for (int x = 0; x < RAD_PP_N_RINGS; ++x) f.info.ring[x] = &rings[x];
                RadBuilder b;
                b.encs = { { "draft_head", u2_head() } };
                RadBuildCtx ctx = q4_ctx(rank, 4);
                if (span) { ctx.max_tok = 8192; ctx.max_mixed_tok = 2048; }
                REQUIRE_EQ(stderr_of_rc([&] { return qwen4exp_fp8::declare(&b, &meta, &ctx); }), RAD_OK);
                qwen4exp_fp8::Model& m = qwen4exp_fp8::g_model[rank];
                REQUIRE(m.pp && m.pp_rank == 1);
                CHECK(m.seg_b == want);
                CHECK(f.segs == want);
                REQUIRE(m.seg_ring != 0);
                CHECK_EQ(b.bufs[m.seg_ring - 1].d.kind, (int)RAD_BUF_PERSIST);
                CHECK_EQ(m.seg_ring_bytes, (int64_t)(RAD_PP_RING_HDR + ctx.max_tok * 20480 + RAD_PP_TRAILER));
                REQUIRE_EQ(m.seg_save.size(), want.size());
                for (size_t i = 0; i < want.size(); ++i) {
                    REQUIRE(m.seg_save[i] && m.seg_load[i]);
                    const RecOp* so = b.op_of(m.seg_save[i]);
                    const RecOp* lo = b.op_of(m.seg_load[i]);
                    CHECK(so->op == "stage_send" && lo->op == "stage_recv");
                    CHECK_EQ(param(so, "loop"), 1LL);
                    CHECK_EQ(param(lo, "loop"), 1LL);
                    CHECK_EQ(param(so, "ring"), 2LL);
                    CHECK(std::find(so->reads.begin(), so->reads.end(), m.b_h) != so->reads.end());
                    CHECK(std::find(lo->writes.begin(), lo->writes.end(), m.b_h) != lo->writes.end());
                }
                if (span) {
                    REQUIRE(m.pipe_on);
                    qwen4exp_fp8::fn4_sp_flag().store(2);
                    qwen4exp_fp8::fn4_pair_flag().store(1);
                    qwen4exp_fp8::fn4_hcbi_flag().store(5);
                    qwen4exp_fp8::fn4_spser_flag().store(1);
                    qwen4exp_fp8::fn4_sproute_flag().store(512);
                }
                /* the segments of W(2, 6) at the declared boundaries, and (k 1) at a subset of them (the core's pp_seg_set,
                 * tp8 loop D33: a segment then spans a boundary it does not stop at) */
                std::vector<std::vector<std::pair<int, int>>> segsets;
                for (const std::vector<int32_t>& cut : k == 1 ? std::vector<std::vector<int32_t>>{ want, { 4 } }
                                                              : std::vector<std::vector<int32_t>>{ want }) {
                    std::vector<std::pair<int, int>> segs;
                    int a = 2;
                    for (int32_t x : cut) { segs.emplace_back(a, x); a = x; }
                    segs.emplace_back(a, 6);
                    segsets.push_back(segs);
                }
                struct Shape { std::vector<int> dq, pq; int ctxv; int spser; };
                std::vector<Shape> shapes;
                if (span) shapes = { { {}, { 2048 + 1792 }, 10240, 1 }, { { 4, 4, 4, 4 }, { 500 }, 4096, 1 },
                                     { { 4, 4, 4, 4 }, { 1000 }, 4096, 2 } };
                else      shapes = { { { 1, 1, 1, 1 }, {}, 0, 0 }, { {}, { 64, 64 }, 9000, 0 }, { { 4, 4 }, { 100 }, 9000, 0 } };
                for (const Shape& sh : shapes) {
                    if (span) qwen4exp_fp8::fn4_spser_flag().store(sh.spser);
                    const auto kt = kit(b, sh.dq, sh.pq, sh.pq.empty() ? 0 : sh.ctxv);
                    kt->b.positions_h = kt->pos.data();
                    const int64_t T = kt->b.n_tok;
                    /* the whole pass */
                    f.info.part = RAD_PP_PART_WHOLE; f.info.seg_l0 = 0; f.info.seg_l1 = 0;
                    m.spser_noted = 0;
                    std::map<std::string, int> whole;
                    {
                        const auto v = run_passes(b, qwen4exp_fp8::step, { kt.get() }, rank, 4);
                        CHECK_PASSES(b, v);
                        wkeys(b, *v[0], &whole);
                        if (span && !sh.dq.empty()) CHECK_EQ(m.spser_noted, sh.spser);   /* the MIXED step ran SP-serial */
                    }
                    for (const std::vector<std::pair<int, int>>& segs : segsets) {
                    std::map<std::string, int> parts;
                    for (size_t si = 0; si < segs.size(); ++si) {
                        const int s0 = segs[si].first, s1 = segs[si].second;
                        f.info.part = RAD_PP_PART_SEG; f.info.seg_l0 = s0; f.info.seg_l1 = s1;
                        m.spser_noted = 0;
                        const auto v = run_passes(b, qwen4exp_fp8::step, { kt.get() }, rank, 4);
                        CHECK_PASSES(b, v);
                        CHECK(v[0]->step_fail.empty());
                        const RadCtx& c = *v[0];
                        wkeys(b, c, &parts);
                        std::set<int> layers;
                        int first_stage = -1, last_stage = -1, n_x1 = 0, n_x2 = 0, n_load = 0, n_save = 0, agh_before_save = 0;
                        for (size_t i = 0; i < c.issues.size(); ++i) {
                            const RecOp* o = b.op_of(c.issues[i].op);
                            if (!o) continue;
                            for (rad_weight w : o->w)
                                if (w && w <= b.weights.size()) {
                                    const int l = layer_of(b.weights[w - 1].name);
                                    if (l >= 0 && l < NL) layers.insert(l);
                                }
                            if (o->op == "all_gather_rows" && std::find(o->reads.begin(), o->reads.end(), m.b_h) != o->reads.end())
                                ++agh_before_save;
                            if (o->op != "stage_send" && o->op != "stage_recv") continue;
                            if (first_stage < 0) first_stage = (int)i;
                            last_stage = (int)i;
                            CHECK_EQ(c.issues[i].lane, 0);
                            const long long ring = param(o, "ring"), loop = param(o, "loop");
                            if (loop == 1) {
                                CHECK_EQ(ring, 2LL);
                                CHECK_EQ((int)c.issues[i].opd.size(), 2);   /* the ring buffer + h_wide's step rows */
                                if (c.issues[i].opd.size() == 2) {
                                    CHECK_EQ(c.issues[i].opd[0].handle, (uint32_t)m.seg_ring);
                                    CHECK_EQ(c.issues[i].opd[1].rows, T);
                                }
                                if (o->op == "stage_recv") { ++n_load; CHECK_EQ(i, (size_t)0); }   /* the restore goes first */
                                else { ++n_save; CHECK_EQ(i, c.issues.size() - 1); }                 /* the save last */
                            } else if (o->op == "stage_recv") {
                                CHECK_EQ(ring, (long long)RAD_PP_X1);
                                ++n_x1;
                            } else {
                                CHECK_EQ(ring, (long long)RAD_PP_X2);
                                ++n_x2;
                                CHECK_EQ(i, c.issues.size() - 1);
                            }
                        }
                        std::set<int> want_l;
                        for (int l = s0; l < s1; ++l) want_l.insert(l);
                        CHECK(layers == want_l);
                        CHECK_EQ(n_x1, s0 == 2 ? 1 : 0);
                        CHECK_EQ(n_load, s0 == 2 ? 0 : 1);
                        CHECK_EQ(n_x2, s1 == 6 ? 1 : 0);
                        CHECK_EQ(n_save, s1 == 6 ? 0 : 1);
                        if (s1 < 6) CHECK_EQ(agh_before_save, 0);   /* each rank saves its own rows: no gather at a boundary */
                        CHECK(first_stage >= 0 && last_stage >= first_stage);
                        /* lane safety: nothing PERSIST / DERIVED read before this segment wrote it, but the ring its restore reads */
                        std::set<rad_buf> wr;
                        std::vector<std::string> early;
                        for (size_t i = 0; i < c.issues.size(); ++i) {
                            const RecOp* o = b.op_of(c.issues[i].op);
                            if (!o) continue;
                            for (rad_buf h : o->reads)
                                if (h && h <= b.bufs.size() && !wr.count(h) && b.bufs[h - 1].d.kind != RAD_BUF_TRANSIENT &&
                                    !(h == m.seg_ring && o->op == "stage_recv" && i == 0))
                                    early.push_back(b.bufs[h - 1].name + " by " + o->op);
                            for (rad_buf h : o->writes) wr.insert(h);
                        }
                        CHECK(early.empty());
                        if (!early.empty() && rank == 0)
                            fprintf(stderr, "    k %d span %d [%d, %d) T %lld reads first: %s\n", k, span, s0, s1, (long long)T,
                                    early[0].c_str());
                    }
                    CHECK(parts == whole);   /* every layer's work once, at the same rows */
                    if (parts != whole && rank == 0) {
                        int shown = 0;
                        for (const auto& kv : whole)
                            if (parts[kv.first] != kv.second && shown++ < 4)
                                fprintf(stderr, "    k %d span %d T %lld: whole %d x vs segments %d x %s\n", k, span, (long long)T,
                                        kv.second, parts[kv.first], kv.first.c_str());
                        for (const auto& kv : parts)
                            if (!whole.count(kv.first) && shown++ < 8)
                                fprintf(stderr, "    k %d span %d T %lld: segments only %d x %s\n", k, span, (long long)T, kv.second,
                                        kv.first.c_str());
                    }
                    }   /* segsets */
                }
                /* a segment the follower did not declare, and a leader segment: refused */
                {
                    const auto kt = kit(b, { 4, 4 }, { 100 }, 9000);
                    kt->b.positions_h = kt->pos.data();
                    /* (k 1: past t; k 2: layer 3 is no boundary. A segment may span several boundaries: the core's
                     * pp_seg_set picks a subset, tp8 loop D33) */
                    f.info.part = RAD_PP_PART_SEG; f.info.seg_l0 = k == 1 ? 3 : 2; f.info.seg_l1 = k == 1 ? 7 : 3;
                    const auto v = run_passes(b, qwen4exp_fp8::step, { kt.get() }, rank, 4);
                    CHECK(!v[0]->step_fail.empty());
                }
                if (span) {
                    qwen4exp_fp8::fn4_sproute_flag().store(0);
                    qwen4exp_fp8::fn4_spser_flag().store(0);
                    qwen4exp_fp8::fn4_hcbi_flag().store(0);
                    qwen4exp_fp8::fn4_pair_flag().store(0);
                    qwen4exp_fp8::fn4_sp_flag().store(0);
                    rad_dev_free(m.pipe_cu_h, RAD_MEM_HOST_PINNED);
                    m.pipe_cu_h = nullptr;
                    m.pipe_cu_tried = false;
                    unsetenv("RADIANCE_FN4_SPSERIAL");
                    unsetenv("RADIANCE_FN4_SPHC");
                    unsetenv("RADIANCE_FN4_P2X");
                    unsetenv("RADIANCE_FN4_GATHER_INV");
                }
                f.on = false;
            }
    /* controls: the leader with the env, and a follower of one lane, declare no boundary (and name none) */
    for (int arm : { 0, 1 }) {
        FakePp& f = fake_pp();
        f = FakePp{};
        f.on = true;
        f.info.nodes = 2; f.info.rank = arm == 0 ? 0 : 1; f.info.cut_h = 2; f.info.cut_t = 6; f.info.lanes = arm == 0 ? 2 : 1;
        for (int x = 0; x < RAD_PP_N_RINGS; ++x) f.info.ring[x] = &rings[x];
        RadBuilder b;
        b.encs = { { "draft_head", u2_head() } };
        RadBuildCtx ctx = q4_ctx(0, 4);
        REQUIRE_EQ(stderr_of_rc([&] { return qwen4exp_fp8::declare(&b, &meta, &ctx); }), RAD_OK);
        qwen4exp_fp8::Model& m = qwen4exp_fp8::g_model[0];
        CHECK(m.seg_b.empty());
        CHECK(m.seg_ring == 0);
        CHECK_EQ(f.seg_calls, 0);
        if (arm == 0) {   /* a leader segment (the DS line's M9) is not built: refused */
            const auto kt = kit(b, { 4, 4 }, { 100 }, 9000);
            kt->b.positions_h = kt->pos.data();
            f.info.part = RAD_PP_PART_HEAD; f.info.seg_l0 = 0; f.info.seg_l1 = 1;
            const auto v = run_passes(b, qwen4exp_fp8::step, { kt.get() }, 0, 4);
            CHECK(!v[0]->step_fail.empty());
        }
        f.on = false;
    }
    unsetenv("RADIANCE_PP_SEG_LAYERS");
    unsetenv("RADIANCE_FN4_HC_SS");
    fake_pp() = FakePp{};
}

/* Qwen tp8 S1 (Qwen loop round 30): the layer-range proxy in qwen4exp_fp8 (RADIANCE_FN4_LAYERS, proxy mode). On the eight-layer
 * fixture (attention at 3 and 7, the PLE at layer 1) at four ranks with the published start's SP forms (SP-hc 2 + P2S + PSP,
 * SP-serial, hc_bi 5): a node declares weights and KV binds for its layers only (the n-gram embedding only where layer 1 is
 * held), and every pass -- decode, a MIXED step (SP-serial), a pipelined 2,048 + 1,792-row prefill (SP-hc), a verify with the
 * MTP head's history pass and round -- lints clean, fails nothing and issues ops of exactly its layers (+ the shell). Ranges:
 * 4:8 (no PLE, the leader's tail), 0:4 (layer 0 + the PLE), 1:3,5:8 (the PLE as the first layer, a gap 3..4). Controls:
 * unset issues all eight layers (the detector is not vacuous); 0:8 = every layer = the published declare (graph and issue
 * fingerprints equal unset's); refusals: a node without a delta-net layer (3:4), strict mode (S2), a range past the trunk. */
TEST(flashnext_layers_proxy_declares_and_runs_only_its_layers) {
    setenv("RADIANCE_FN4_SPHC", "1", 1);
    setenv("RADIANCE_FN4_P2X", "1", 1);
    setenv("RADIANCE_FN4_GATHER_INV", "1", 1);
    setenv("RADIANCE_FN4_SPSERIAL", "1", 1);
    MetaKV mk = q4_small();
    const RadModelMeta& meta = *mk.meta();
    const int NL = 8;
    auto layer_of = [](const std::string& name) {   /* blk.N.* -> N (the trunk's and the MTP head's), else -1 */
        if (name.rfind("blk.", 0) != 0) return -1;
        return std::atoi(name.c_str() + 4);
    };
    auto declare = [&](const char* spec, int rank, RadBuilder& b) {
        if (spec) setenv("RADIANCE_FN4_LAYERS", spec, 1); else unsetenv("RADIANCE_FN4_LAYERS");
        b.encs = { { "draft_head", u2_head() } };
        RadBuildCtx ctx = q4_ctx(rank, 4);
        ctx.max_tok = 8192;
        ctx.max_mixed_tok = 2048;
        const int rc = stderr_of_rc([&] { return qwen4exp_fp8::declare(&b, &meta, &ctx); });
        unsetenv("RADIANCE_FN4_LAYERS");
        return rc;
    };
    /* the trunk layers (< NL) whose weights an issued op reads, over the passes */
    auto issued_layers = [&](const RadBuilder& b, const std::vector<std::unique_ptr<RadCtx>>& v) {
        std::set<int> s;
        for (const auto& c : v)
            for (const RecIssue& i : c->issues)
                if (const RecOp* o = b.op_of(i.op))
                    for (rad_weight w : o->w)
                        if (w && w <= b.weights.size()) {
                            const int l = layer_of(b.weights[w - 1].name);
                            if (l >= 0 && l < NL) s.insert(l);
                        }
        return s;
    };
    auto run_all = [&](RadBuilder& b, int rank, std::set<int>* layers, uint64_t* ih) {
        qwen4exp_fp8::Model& m = qwen4exp_fp8::g_model[rank];
        qwen4exp_fp8::fn4_sp_flag().store(2);
        qwen4exp_fp8::fn4_pair_flag().store(1);
        qwen4exp_fp8::fn4_hcbi_flag().store(5);
        qwen4exp_fp8::fn4_spser_flag().store(1);
        qwen4exp_fp8::fn4_sproute_flag().store(512);
        std::vector<std::unique_ptr<RadCtx>> all;
        std::vector<const Kit*> kits;
        const auto dc = kit(b, { 1, 1, 1, 1 }, {});
        const auto mx = kit(b, { 4, 4, 4, 4 }, { 500 }, 4096);
        mx->b.positions_h = mx->pos.data();
        const auto pf = kit(b, {}, { 2048 + 1792 }, 10240);
        pf->b.positions_h = pf->pos.data();
        int spser = 0;
        for (const Kit* k : { dc.get(), mx.get(), pf.get() }) {
            m.spser_noted = 0;
            auto v = run_passes(b, qwen4exp_fp8::step, { k }, rank, 4);
            CHECK_PASSES(b, v);
            if (k == mx.get()) spser = m.spser_noted;
            for (auto& c : v) all.push_back(std::move(c));
            kits.push_back(k);
        }
        CHECK_EQ(spser, 1);   /* the MIXED step ran SP-serial */
        const auto ver = kit(b, std::vector<int>(4, 4), {});
        const auto his = history_pass(b, *ver);
        const auto r2 = round_pass(b, 4, 2);
        auto v = run_passes(b, qwen4exp_fp8::step, { ver.get(), his.get(), r2.get() }, rank, 4);
        CHECK_PASSES(b, v);
        for (auto& c : v) all.push_back(std::move(c));
        kits.push_back(ver.get()); kits.push_back(his.get()); kits.push_back(r2.get());
        qwen4exp_fp8::fn4_sproute_flag().store(0);
        qwen4exp_fp8::fn4_spser_flag().store(0);
        qwen4exp_fp8::fn4_hcbi_flag().store(0);
        qwen4exp_fp8::fn4_pair_flag().store(0);
        qwen4exp_fp8::fn4_sp_flag().store(0);
        rad_dev_free(m.pipe_cu_h, RAD_MEM_HOST_PINNED);
        m.pipe_cu_h = nullptr;
        m.pipe_cu_tried = false;
        for (const auto& c : all) CHECK(c->step_fail.empty());
        *layers = issued_layers(b, all);
        *ih = issue_hash(b, all, kits);
    };
    for (int rank = 0; rank < 4; ++rank) {
        /* controls: unset (every layer issued) and 0:8 (every layer = the published declare and steps) */
        RadBuilder b0, b8;
        REQUIRE_EQ(declare(nullptr, rank, b0), RAD_OK);
        const uint64_t g0 = graph_hash(b0);
        std::set<int> l0;
        uint64_t i0 = 0;
        run_all(b0, rank, &l0, &i0);
        CHECK_EQ((int)l0.size(), NL);
        CHECK_EQ(qwen4exp_fp8::g_model[rank].ple_layer, (int64_t)1);
        REQUIRE_EQ(declare("0:8", rank, b8), RAD_OK);
        CHECK(!qwen4exp_fp8::g_model[rank].lr.on);
        CHECK_EQ(graph_hash(b8), g0);
        std::set<int> l8;
        uint64_t i8 = 0;
        run_all(b8, rank, &l8, &i8);
        CHECK_EQ(i8, i0);
        for (const char* spec : { "4:8", "0:4", "1:3,5:8" }) {
            namespace L = rad::arch::qfnlayers;
            L::Spec s;
            std::string err;
            REQUIRE_EQ(L::parse(spec, nullptr, NL, &s, &err), 0);
            RadBuilder b;
            REQUIRE_EQ(declare(spec, rank, b), RAD_OK);
            const qwen4exp_fp8::Model& m = qwen4exp_fp8::g_model[rank];
            CHECK(m.lr.on && !m.lr.strict);
            CHECK_EQ(m.ple_layer, s.held(1) ? (int64_t)1 : (int64_t)-1);
            CHECK(graph_hash(b) != g0);
            /* weights and KV binds: the held layers', each held layer some (blk.NL = the MTP head, the shell) */
            std::set<int> wl, kl;
            for (const RecWeight& w : b.weights) { const int l = layer_of(w.name); if (l >= 0 && l < NL) wl.insert(l); }
            for (const auto& bd : b.binds) if (bd.first < NL) kl.insert(bd.first);
            std::set<int> held;
            for (int l = 0; l < NL; ++l) if (s.held(l)) held.insert(l);
            CHECK(wl == held);
            CHECK(kl == held);
            CHECK(std::find_if(b.weights.begin(), b.weights.end(),
                               [&](const RecWeight& w) { return layer_of(w.name) == NL; }) != b.weights.end());
            std::set<int> li;
            uint64_t ih = 0;
            run_all(b, rank, &li, &ih);
            CHECK(li == held);
            CHECK(ih != i0);
        }
        /* refusals */
        RadBuilder r1, r2, r3;
        CHECK_EQ(declare("3:4", rank, r1), RAD_E_UNSUPPORTED);   /* only an attention layer: no delta net to read the format */
        setenv("RADIANCE_FN4_LAYERS_MODE", "strict", 1);
        CHECK_EQ(declare("2:6", rank, r2), RAD_E_UNSUPPORTED);   /* strict = S2, not built */
        unsetenv("RADIANCE_FN4_LAYERS_MODE");
        CHECK_EQ(declare("0:9", rank, r3), RAD_E_INVAL);
    }
    unsetenv("RADIANCE_FN4_SPSERIAL");
    unsetenv("RADIANCE_FN4_SPHC");
    unsetenv("RADIANCE_FN4_P2X");
    unsetenv("RADIANCE_FN4_GATHER_INV");
}

/* qfn-on-ds lever MSP (Qwen loop round 20): a prompt's mid-chunk MTP history pass of four read pieces (8,192 rows at a 2,048-row
 * read piece, no drafting rows) under RADIANCE_FN4_MSP=1 and sp_route bit 1024 runs the head's per-row work on this rank's piece
 * only -- the gather of the trunk's rows and mtp_enter at 2,048 rows over rows [r x 2,048, + 2,048), the attention connection's
 * read once there -- then ONE all_gather_rows over the block input's 8,192 rows and its codes a piece at a time (four hc_codes);
 * the embedding, its all-reduce and the K / V store stay whole; with bit 2048 too (3072) the embedding's all-reduce is one raw
 * reduce_scatter_rows over the 8,192 rows instead. Control arms keep today's pass (gather + mtp_enter over 8,192
 * rows, four piece reads, no gather of x): the bit off; the bit on with drafting rows in the pass; the bit on without the
 * declare (RADIANCE_FN4_MSP unset: nothing declared). Every operand fits and no step fails. */
TEST(flashnext_msp_runs_a_mid_chunk_history_pass_a_piece_a_rank) {
    setenv("RADIANCE_FN4_SPHC", "1", 1);
    setenv("RADIANCE_FN4_SPSERIAL", "1", 1);
    MetaKV mk = q4_small();
    const RadModelMeta& meta = *mk.meta();
    /* 0: bit off; 1: MSP; 2: bit on, drafting rows; 3: bit on, not declared; 4: MSP + 2048; 5: MSP on a model with a media path
     * (Flash-Next declares a vision tower: line 74 read a no-op while the condition refused such a model); 6: bit on, media rows
     * in the pass (today's path) */
    for (int arm : { 0, 1, 2, 3, 4, 5, 6 }) {
        if (arm == 3) unsetenv("RADIANCE_FN4_MSP"); else setenv("RADIANCE_FN4_MSP", "1", 1);
        for (int rank = 0; rank < 4; ++rank) {
            RadBuilder b;
            b.encs = { { "draft_head", u2_head() } };
            RadBuildCtx ctx = q4_ctx(rank, 4);
            ctx.max_tok = 8192;
            ctx.max_mixed_tok = 2048;
            REQUIRE_EQ(stderr_of_rc([&] { return qwen4exp_fp8::declare(&b, &meta, &ctx); }), RAD_OK);
            qwen4exp_fp8::Model& m = qwen4exp_fp8::g_model[rank];
            REQUIRE(m.have_mtp);
            CHECK_EQ(m.mtp.msp_ag != 0, arm != 3);
            CHECK_EQ(m.mtp.msp_rows, arm != 3 ? (int64_t)2048 : (int64_t)0);
            CHECK_EQ(m.mtp.msp_rs != 0, arm != 3);
            const int64_t HN = m.hccfg.hc * m.g.n_embd, D = m.g.n_embd;
            if (arm == 5) m.mtp.media = true;
            qwen4exp_fp8::fn4_sp_flag().store(2);
            qwen4exp_fp8::fn4_sproute_flag().store(arm == 0 ? 0 : arm == 4 ? 3072 : 1024);
            const auto pf = kit(b, {}, { 8192 }, 2048);
            auto his = history_pass(b, *pf);
            if (arm != 2) { his->b.n_draft_out = 0; his->b.draft_out_ids = nullptr; }
            static const int32_t mm_row0 = 0;
            if (arm == 6) { his->b.n_mm_rows = 1; his->b.mm_rows = &mm_row0; }
            const auto v = run_passes(b, qwen4exp_fp8::step, { pf.get(), his.get() }, rank, 4);
            qwen4exp_fp8::fn4_sproute_flag().store(0);
            qwen4exp_fp8::fn4_sp_flag().store(0);
            CHECK_PASSES(b, v);
            const RadCtx& c = *v[1];
            CHECK(c.step_fail.empty());
            int64_t enter_n = 0, enter_at = -1, gath_n = 0, gath_at = -1, rd_attn = 0, rd_at = -1, ag = 0, codes = 0, kv = 0;
            int64_t e_ar = 0, e_rs = 0;
            for (const RecIssue& i : c.issues) {
                const RecOp* o = b.op_of(i.op);
                if (!o) continue;
                const int64_t nn = i.n == RAD_N_BATCH ? his->b.n_tok : i.n;   /* RAD_ISSUE: the batch's rows */
                if (i.op == m.mtp.op_enter) { enter_n += nn; enter_at = i.opd.back().offset; }
                if (i.op == m.mtp.op_gather) { gath_n += nn; gath_at = i.opd.back().offset; }
                if (i.op == m.mtp.hc_attn.op_read) { ++rd_attn; rd_at = i.opd[0].offset; }
                if (o->op == "all_gather_rows") { ++ag; CHECK_EQ(i.n, (int64_t)8192 * D); }
                if (m.mtp.hc_attn.op_codes && i.op == m.mtp.hc_attn.op_codes) ++codes;
                if (m.mtp.op_embed_ar && i.op == m.mtp.op_embed_ar) ++e_ar;
                if (m.mtp.msp_rs && i.op == m.mtp.msp_rs) { ++e_rs; CHECK_EQ(i.n, (int64_t)8192 * D); }
                if (o->op == "kv_store" || o->op == "qk_norm_rope_gate_kv_store") ++kv;
            }
            rad_dev_free(m.pipe_cu_h, RAD_MEM_HOST_PINNED);
            m.pipe_cu_h = nullptr;
            m.pipe_cu_tried = false;
            CHECK(kv > 0);
            CHECK_EQ(e_ar + e_rs, (int64_t)1);   /* the embedding's one collective: the reduce-scatter at 3072 only */
            CHECK_EQ(e_rs, arm == 4 ? (int64_t)1 : (int64_t)0);
            m.mtp.media = false;
            if (arm == 1 || arm == 4 || arm == 5) {
                CHECK_EQ(enter_n, (int64_t)2048);
                CHECK_EQ(enter_at, (int64_t)rank * 2048 * HN);
                CHECK_EQ(gath_n, (int64_t)2048);
                CHECK_EQ(gath_at, (int64_t)rank * 2048 * HN);
                CHECK_EQ(rd_attn, (int64_t)1);
                CHECK_EQ(rd_at, (int64_t)rank * 2048 * HN);
                CHECK_EQ(ag, (int64_t)1);
                CHECK_EQ(codes, m.hccfg.quant ? (int64_t)4 : (int64_t)0);
            } else {
                CHECK_EQ(enter_n, (int64_t)8192);
                CHECK_EQ(gath_n, (int64_t)8192);
                CHECK_EQ(rd_attn, (int64_t)4);
                CHECK_EQ(ag, (int64_t)0);
                CHECK_EQ(codes, (int64_t)0);
            }
        }
    }
    unsetenv("RADIANCE_FN4_MSP");
    unsetenv("RADIANCE_FN4_SPSERIAL");
    unsetenv("RADIANCE_FN4_SPHC");
}

/* qfn-on-ds lever MSP2 (Qwen loop round 93, QUEUE Q191 (b); RADIANCE_FN4_MSP2=1 with RADIANCE_FN4_MSP=1): MSP's history pass also at
 * TWO read pieces -- the served start's 4,096-row chunk (--max-num-batched-tokens 4096 / span 2), where MSP's four pieces never fit.
 * Four ranks, a 4,096-row prefill + its history pass:
 *  0: MSP2 unset -> MSP not declared at max_tok 4096 (today): the replicated pass (mtp_enter / gather 4096 rows, 2 reads, no gather);
 *  1: MSP2 + bit 1024 -> rank r runs piece r / 2: mtp_enter / gather over 2,048 rows at row (r / 2) x 2048, ONE connection read there
 *     (the launch the replicated pass runs for that piece), one raw all-gather of 4,096 rows (owner quarters of 1,024 rows lie inside
 *     the owner's piece), codes redone a read piece at a time (2), the embedding's all-reduce kept;
 *  2: MSP2 declared, bit 1024 off -> the replicated pass (the switch picks in process);
 *  3: MSP2 + bits 1024 | 2048 -> as 1: the embedding's reduce-scatter is MSP's four-piece form only (all-reduce, no reduce-scatter);
 *  4: MSP2 + bit 1024 at max_tok 8192 on an 8,192-row chunk -> MSP's four-piece pass unchanged (piece r at row r x 2048). */
TEST(flashnext_msp2_runs_a_two_piece_history_pass_a_piece_two_ranks) {
    setenv("RADIANCE_FN4_SPHC", "1", 1);
    setenv("RADIANCE_FN4_SPSERIAL", "1", 1);
    setenv("RADIANCE_FN4_MSP", "1", 1);
    MetaKV mk = q4_small();
    const RadModelMeta& meta = *mk.meta();
    for (int arm : { 0, 1, 2, 3, 4 }) {
        if (arm == 0) unsetenv("RADIANCE_FN4_MSP2"); else setenv("RADIANCE_FN4_MSP2", "1", 1);
        const int64_t TT = arm == 4 ? 8192 : 4096;
        for (int rank = 0; rank < 4; ++rank) {
            RadBuilder b;
            b.encs = { { "draft_head", u2_head() } };
            RadBuildCtx ctx = q4_ctx(rank, 4);
            ctx.max_tok = TT;
            ctx.max_mixed_tok = 2048;
            REQUIRE_EQ(stderr_of_rc([&] { return qwen4exp_fp8::declare(&b, &meta, &ctx); }), RAD_OK);
            qwen4exp_fp8::Model& m = qwen4exp_fp8::g_model[rank];
            REQUIRE(m.have_mtp);
            CHECK_EQ(m.mtp.msp_ag != 0, arm != 0);
            CHECK_EQ(m.mtp.msp_two, arm != 0);
            const int64_t HN = m.hccfg.hc * m.g.n_embd, D = m.g.n_embd;
            qwen4exp_fp8::fn4_sp_flag().store(2);
            qwen4exp_fp8::fn4_sproute_flag().store(arm == 2 ? 0 : arm == 3 ? 3072 : 1024);
            const auto pf = kit(b, {}, { (int)TT }, 2048);
            auto his = history_pass(b, *pf);
            his->b.n_draft_out = 0; his->b.draft_out_ids = nullptr;
            const auto v = run_passes(b, qwen4exp_fp8::step, { pf.get(), his.get() }, rank, 4);
            qwen4exp_fp8::fn4_sproute_flag().store(0);
            qwen4exp_fp8::fn4_sp_flag().store(0);
            CHECK_PASSES(b, v);
            const RadCtx& c = *v[1];
            CHECK(c.step_fail.empty());
            int64_t enter_n = 0, enter_at = -1, gath_n = 0, gath_at = -1, rd_attn = 0, rd_at = -1, ag = 0, ag_n = 0, codes = 0, kv = 0;
            int64_t e_ar = 0, e_rs = 0;
            for (const RecIssue& i : c.issues) {
                const RecOp* o = b.op_of(i.op);
                if (!o) continue;
                const int64_t nn = i.n == RAD_N_BATCH ? his->b.n_tok : i.n;
                if (i.op == m.mtp.op_enter) { enter_n += nn; enter_at = i.opd.back().offset; }
                if (i.op == m.mtp.op_gather) { gath_n += nn; gath_at = i.opd.back().offset; }
                if (i.op == m.mtp.hc_attn.op_read) { ++rd_attn; rd_at = i.opd[0].offset; }
                if (o->op == "all_gather_rows") { ++ag; ag_n = i.n; }
                if (m.mtp.hc_attn.op_codes && i.op == m.mtp.hc_attn.op_codes) ++codes;
                if (m.mtp.op_embed_ar && i.op == m.mtp.op_embed_ar) ++e_ar;
                if (m.mtp.msp_rs && i.op == m.mtp.msp_rs) ++e_rs;
                if (o->op == "kv_store" || o->op == "qk_norm_rope_gate_kv_store") ++kv;
            }
            rad_dev_free(m.pipe_cu_h, RAD_MEM_HOST_PINNED);
            m.pipe_cu_h = nullptr;
            m.pipe_cu_tried = false;
            CHECK(kv > 0);
            CHECK_EQ(e_ar + e_rs, (int64_t)1);
            CHECK_EQ(e_rs, (int64_t)0);   /* the reduce-scatter only in MSP's four-piece form, never asked here at 3072 x two pieces */
            if (arm == 1 || arm == 3 || arm == 4) {
                const int64_t piece = arm == 4 ? rank : rank / 2;
                CHECK_EQ(enter_n, (int64_t)2048);
                CHECK_EQ(enter_at, piece * 2048 * HN);
                CHECK_EQ(gath_n, (int64_t)2048);
                CHECK_EQ(gath_at, piece * 2048 * HN);
                CHECK_EQ(rd_attn, (int64_t)1);
                CHECK_EQ(rd_at, piece * 2048 * HN);
                CHECK_EQ(ag, (int64_t)1);
                CHECK_EQ(ag_n, TT * D);
                CHECK_EQ(codes, m.hccfg.quant ? TT / 2048 : (int64_t)0);
            } else {
                CHECK_EQ(enter_n, TT);
                CHECK_EQ(gath_n, TT);
                CHECK_EQ(rd_attn, TT / 2048);
                CHECK_EQ(ag, (int64_t)0);
                CHECK_EQ(codes, (int64_t)0);
            }
        }
    }
    unsetenv("RADIANCE_FN4_MSP2");
    unsetenv("RADIANCE_FN4_MSP");
    unsetenv("RADIANCE_FN4_SPSERIAL");
    unsetenv("RADIANCE_FN4_SPHC");
}

/* qfn-on-ds lever OMS (Qwen loop round 93, QUEUE Q190; pf_hide bit 16): a trunk prefill step with no logits row skips the output
 * mixer's read (nothing reads its x: the MTP head gathers the wide stream). Four ranks, a 4,096-row pipelined prefill (SP-hc), each
 * case against the same step at pf_hide 0: n_out 0 at bit 16 -> no read of m.mixer, every other issue = pf_hide 0's in order;
 * n_out 1 (the chunk's last row) at bit 16 -> today's list exactly; n_out 0 at pf_hide 0 twice -> the same list (control). */
TEST(flashnext_oms_skips_the_output_mixer_read_without_a_logits_row) {
    setenv("RADIANCE_FN4_SPHC", "1", 1);
    setenv("RADIANCE_FN4_SPSERIAL", "1", 1);
    MetaKV mk = q4_small();
    const RadModelMeta& meta = *mk.meta();
    for (int rank = 0; rank < 4; ++rank) {
        RadBuilder b;
        RadBuildCtx ctx = q4_ctx(rank, 4);
        ctx.max_tok = 4096;
        ctx.max_mixed_tok = 2048;
        REQUIRE_EQ(stderr_of_rc([&] { return qwen4exp_fp8::declare(&b, &meta, &ctx); }), RAD_OK);
        qwen4exp_fp8::Model& m = qwen4exp_fp8::g_model[rank];
        auto mixer_read = [&](rad_op op) { return op && (op == m.mixer.op_read || op == m.mixer.op_read_sp); };
        auto run = [&](int pfh, bool logits) {
            qwen4exp_fp8::fn4_sp_flag().store(2);
            qwen4exp_fp8::fn4_pfh_flag().store(pfh);
            auto pf = kit(b, {}, { 4096 }, 2048);
            if (!logits) { pf->b.n_out = 0; pf->b.out_ids = nullptr; }
            const auto v = run_passes(b, qwen4exp_fp8::step, { pf.get() }, rank, 4);
            qwen4exp_fp8::fn4_pfh_flag().store(0);
            qwen4exp_fp8::fn4_sp_flag().store(0);
            CHECK_PASSES(b, v);
            CHECK(v[0]->step_fail.empty());
            std::vector<std::pair<rad_op, int64_t>> lst;
            for (const RecIssue& i : v[0]->issues) lst.emplace_back(i.op, i.n);
            rad_dev_free(m.pipe_cu_h, RAD_MEM_HOST_PINNED);
            m.pipe_cu_h = nullptr;
            m.pipe_cu_tried = false;
            return lst;
        };
        const auto a0 = run(0, false), a1 = run(0, false), o0 = run(16, false), l0 = run(0, true), l1 = run(16, true);
        CHECK(a0 == a1);   /* control */
        CHECK(l0 == l1);   /* a logits row: bit 16 changes nothing */
        /* o0 = a0 with the output mixer's read pieces taken out: o0 a subsequence of a0, and every issue it lacks a mixer read
         * (the connections share op handles, so the check is by position, not by counting a handle) */
        size_t j = 0;
        std::vector<std::pair<rad_op, int64_t>> gone;
        for (const auto& x : a0) { if (j < o0.size() && x == o0[j]) ++j; else gone.push_back(x); }
        CHECK_EQ(j, o0.size());
        CHECK(gone.size() >= 2);           /* the output mixer's two read pieces today */
        for (const auto& x : gone) CHECK(mixer_read(x.first));
        CHECK(a0.size() == o0.size() + gone.size());
    }
    unsetenv("RADIANCE_FN4_SPSERIAL");
    unsetenv("RADIANCE_FN4_SPHC");
}

/* qfn-on-ds lever GTO (Qwen loop round 94, QUEUE Q190; RADIANCE_FN4_GTO=1 declares, pf_hide bit 32): a prompt's mid chunk of four
 * 2,048-row SP pieces (8,192 rows, no logits row) with OMS (bit 16) and MSP (sp_route 1024) ends with ONE transpose of the wide
 * stream (sp_agt: all_gather_rows pieces 4 over the 8,192 rows) instead of four all-gathers of a piece (sp_agh, 2,048 rows each);
 * MSP's history pass over the same rows then reads piece r on rank r with no gather of its own. Four ranks, each arm against the
 * same pair at pf_hide 16 (OMS only):
 *  G  pf_hide 48: the trunk's list = pf_hide 16's with its four tail sp_agh replaced by ONE sp_agt (8,192 x HN) at the first's place;
 *     the history pass = pf_hide 16's history pass word for word (MSP's piece r, no sp_agh);
 *  F  pf_hide 48, the history pass with drafting rows (MSP refuses it: the replicated pass reads every row) -> FALLBACK: the head
 *     first issues the four sp_agh (2,048 rows at p x 2,048), then pf_hide 16's pass word for word;
 *  S  pf_hide 48, MSP's pass but carrying another step's number -> the same fallback (the partial stream is tied to its chunk);
 *  NEGATIVE: L pf_hide 48 with a logits row (n_out 1: no OMS, no GTO) = pf_hide 16's trunk with a logits row; X pf_hide 32 without
 *     OMS = pf_hide 0's trunk; U RADIANCE_FN4_GTO unset: no sp_agt declared, pf_hide 48 = pf_hide 16 for both passes. No step fails. */
TEST(flashnext_gto_transposes_the_wide_stream_for_msp_and_falls_back_whole) {
    setenv("RADIANCE_FN4_SPHC", "1", 1);
    setenv("RADIANCE_FN4_SPSERIAL", "1", 1);
    setenv("RADIANCE_FN4_MSP", "1", 1);
    MetaKV mk = q4_small();
    const RadModelMeta& meta = *mk.meta();
    using L = std::vector<std::pair<rad_op, int64_t>>;
    for (int decl : { 1, 0 })
        for (int rank = 0; rank < 4; ++rank) {
            if (decl) setenv("RADIANCE_FN4_GTO", "1", 1); else unsetenv("RADIANCE_FN4_GTO");
            RadBuilder b;
            b.encs = { { "draft_head", u2_head() } };
            RadBuildCtx ctx = q4_ctx(rank, 4);
            ctx.max_tok = 8192;
            ctx.max_mixed_tok = 2048;
            REQUIRE_EQ(stderr_of_rc([&] { return qwen4exp_fp8::declare(&b, &meta, &ctx); }), RAD_OK);
            qwen4exp_fp8::Model& m = qwen4exp_fp8::g_model[rank];
            REQUIRE(m.have_mtp);
            REQUIRE(m.mtp.msp_ag != 0);
            REQUIRE_EQ(m.pass_rows, (int64_t)2048);
            CHECK_EQ(m.sp_agt != 0, decl == 1);
            const int64_t HN = m.hccfg.hc * m.g.n_embd;
            /* one trunk + history pair: (trunk list, history list, history's sp_agh offsets in order) */
            struct Out { L t, h; std::vector<int64_t> h_agh; int64_t t_agt = 0, t_agh = 0; };
            auto run = [&](int pfh, bool logits, bool drafting, bool other_step = false) {
                Out o;
                qwen4exp_fp8::fn4_sp_flag().store(2);
                qwen4exp_fp8::fn4_pfh_flag().store(pfh);
                qwen4exp_fp8::fn4_sproute_flag().store(1024);
                auto pf = kit(b, {}, { 8192 }, 2048);
                auto his = history_pass(b, *pf);
                if (!logits) { pf->b.n_out = 0; pf->b.out_ids = nullptr; }
                if (!drafting) { his->b.n_draft_out = 0; his->b.draft_out_ids = nullptr; }
                if (other_step) his->b.step = pf->b.step + 1;   /* a head pass of another step than the transposed chunk's */
                const auto v = run_passes(b, qwen4exp_fp8::step, { pf.get(), his.get() }, rank, 4);
                qwen4exp_fp8::fn4_sproute_flag().store(0);
                qwen4exp_fp8::fn4_pfh_flag().store(0);
                qwen4exp_fp8::fn4_sp_flag().store(0);
                CHECK_PASSES(b, v);
                CHECK(v[0]->step_fail.empty());
                CHECK(v[1]->step_fail.empty());
                for (const RecIssue& i : v[0]->issues) {
                    o.t.emplace_back(i.op, i.n);
                    if (m.sp_agt && i.op == m.sp_agt) { ++o.t_agt; CHECK_EQ(i.n, (int64_t)8192 * HN); }
                    if (i.op == m.sp_agh) ++o.t_agh;
                }
                for (const RecIssue& i : v[1]->issues) {
                    o.h.emplace_back(i.op, i.n);
                    if (i.op == m.sp_agh) { o.h_agh.push_back(i.opd.empty() ? -1 : i.opd[0].offset); CHECK_EQ(i.n, (int64_t)2048 * HN); }
                }
                rad_dev_free(m.pipe_cu_h, RAD_MEM_HOST_PINNED);
                m.pipe_cu_h = nullptr;
                m.pipe_cu_tried = false;
                return o;
            };
            const Out o16 = run(16, false, false), g = run(48, false, false), o16d = run(16, false, true), f = run(48, false, true);
            const Out l16 = run(16, true, false), l48 = run(48, true, false), x0 = run(0, false, false), x32 = run(32, false, false);
            const Out s48 = run(48, false, false, true), s16 = run(16, false, false, true);
            CHECK_EQ(o16.t_agt, (int64_t)0);
            CHECK_EQ(o16.t_agh, (int64_t)4);            /* today: four gathers of a piece at the trunk's end */
            CHECK(o16.h_agh.empty());
            CHECK(l48.t == l16.t);                       /* a logits row: GTO not taken */
            CHECK(x32.t == x0.t);                        /* GTO without OMS: not taken */
            CHECK(l48.h == l16.h);
            CHECK(x32.h == x0.h);
            if (!decl) {                                 /* U: nothing declared, the bit a no-op */
                CHECK(g.t == o16.t);
                CHECK(g.h == o16.h);
                CHECK(f.h == o16d.h);
                CHECK(s48.h == s16.h);
                continue;
            }
            /* S: MSP's pass, but of another step's number -> the fallback gathers too */
            CHECK_EQ(s48.h_agh.size(), (size_t)4);
            {
                L rest;
                for (const auto& x : s48.h) if (x.first != m.sp_agh) rest.push_back(x);
                CHECK(rest == s16.h);
            }
            /* G: the trunk = o16's with the four sp_agh -> one sp_agt at the first's place */
            CHECK_EQ(g.t_agt, (int64_t)1);
            CHECK_EQ(g.t_agh, (int64_t)0);
            {
                L want;
                bool put = false;
                for (const auto& x : o16.t) {
                    if (x.first == m.sp_agh) { if (!put) { want.emplace_back(m.sp_agt, (int64_t)8192 * HN); put = true; } continue; }
                    want.push_back(x);
                }
                CHECK(g.t == want);
            }
            CHECK(g.h == o16.h);                         /* MSP's pass reads piece r: no gather of its own */
            CHECK(g.h_agh.empty());
            /* F: the replicated pass after a transposed chunk gathers every piece first, then runs as today */
            CHECK(f.t == g.t);
            REQUIRE_EQ(f.h_agh.size(), (size_t)4);
            for (int64_t p = 0; p < 4; ++p) CHECK_EQ(f.h_agh[(size_t)p], p * 2048 * HN);
            {
                L rest;
                size_t first_agh = f.h.size(), first_other = f.h.size();
                for (size_t x = 0; x < f.h.size(); ++x) {
                    if (f.h[x].first == m.sp_agh) { if (first_agh == f.h.size()) first_agh = x; continue; }
                    if (first_other == f.h.size() && x > first_agh) first_other = x;
                    rest.push_back(f.h[x]);
                }
                CHECK(rest == o16d.h);                   /* the gathers inserted, nothing else moved */
                CHECK(first_agh < first_other);          /* ... before the head's own pass reads the wide stream */
                CHECK(first_agh <= 2);                   /* right at the head step's start (after its cos / sin rows) */
            }
            fprintf(stderr, "    gto: rank %d: trunk %zu issues (4 x sp_agh -> 1 x sp_agt), MSP history pass %zu issues unchanged, "
                            "fallback +4 gathers before a %zu-issue replicated pass\n", rank, g.t.size(), g.h.size(), o16d.h.size());
        }
    unsetenv("RADIANCE_FN4_GTO");
    unsetenv("RADIANCE_FN4_MSP");
    unsetenv("RADIANCE_FN4_SPSERIAL");
    unsetenv("RADIANCE_FN4_SPHC");
}

/* qfn-on-ds lever MTD (Qwen loop round 45, QUEUE Q85; fn4 switch mtp_dec 0..3, RADIANCE_FN4_MTP_DEC): the MTP head's draft passes
 * in the trunk's decode forms. Flash-Next with E4M3 mixing and EXL3 experts, RADIANCE_FN4_BIDEC=1 and RADIANCE_FN4_X3GD_HI=32 at
 * declare, exl3_gd 1, four ranks: a 20-sequence decode step (one row each) with its history pass (20 rows, round 1 on every
 * row) and round 2 (20 rows), and a 20 x 4-row verify with its history pass (80 rows, round 1 on 20). Under each mask:
 *  - bit 1: the head's MoE issues its fused chain (op_x3gd, moe_exl3_gate_up_down) at 20 drafting rows instead of the split
 *    gate_up + down (off: the split pair, today: 20 rows > 16 with the step's qmax unset) -- its 20 > 16 rows are only
 *    reachable through the head's qmax, so the check fails without the set_qmax line;
 *  - bit 2: the head's attention and feed-forward connections issue op_read_bd over the pass's rows (from row 0, in the
 *    twin's pieces) where the rows fit its declared bd_rows, op_read otherwise; the final read (mixer) keeps op_read;
 *  - nothing else moves: with the substituted handles mapped back, every pass's (op, rows) list = mask 0's, and every trunk
 *    pass = mask 0's handle for handle. Mask 0 a second time = the first (the flag is the only state). */
/* qfn-on-ds (Qwen loop round 95, cell q9st): the STEP-EDGE STACK -- levers OMS (pf_hide 16), GTO (RADIANCE_FN4_GTO=1 + pf_hide 32),
 * PSPU (sp_route 1048576) and, on the served form, MSP2 (RADIANCE_FN4_MSP2=1 + sp_route 1024) -- ON TOGETHER across a cold prompt's
 * last two chunks, against today's flags on the same declare. Four ranks, the stack's own values (pf_hide 7 + 16 [+ 32], sp_route
 * 44544 [+ 1048576]), hc_sp 2, moe_pair 1, a mid chunk (no logits row) + its MSP history pass, then the last chunk (2,048 + 1,839 =
 * the 64k cold prompt's) with its logits row + its replicated history pass (round 1 on the last row):
 *  B (MNBT 8192 / span 4, MSP + GTO declared): mid chunk 8,192 rows -> ONE sp_agt and no sp_agh in the trunk, no gather in the history
 *    pass; last chunk -> PSPU's one joint routed pass a layer (3,887 rows), the tail's two piece gathers (2,048 + 1,839 rows x HN);
 *  F (MNBT 4096 / span 2, MSP + MSP2 declared): mid chunk 4,096 rows -> no output-mixer read (OMS), MSP2's two-piece history pass
 *    (2,048 rows from piece rank / 2); the last chunk as on B.
 * Today's flags on the same passes: four sp_agh (B) / the mixer read (F) in the mid chunk, two routed passes a layer in the last.
 * Every pass of both flag sets: no step failure and a clean lint (CHECK_PASSES). */
TEST(flashnext_edge_stack_takes_oms_gto_pspu_msp2_together_across_a_prompts_last_chunks) {
    setenv("RADIANCE_FN4_SPHC", "1", 1);
    setenv("RADIANCE_FN4_SPSERIAL", "1", 1);
    setenv("RADIANCE_FN4_P2X", "1", 1);
    setenv("RADIANCE_FN4_GATHER_INV", "1", 1);
    setenv("RADIANCE_FN4_MSP", "1", 1);
    MetaKV mk = q4_small();
    const RadModelMeta& meta = *mk.meta();
    for (int form : { 0, 1 }) {   /* 0 = B (8,192-row chunks, GTO), 1 = F (4,096-row chunks, MSP2) */
        if (form == 0) { setenv("RADIANCE_FN4_GTO", "1", 1); unsetenv("RADIANCE_FN4_MSP2"); }
        else           { unsetenv("RADIANCE_FN4_GTO"); setenv("RADIANCE_FN4_MSP2", "1", 1); }
        const int64_t TT = form == 0 ? 8192 : 4096, TL = 3887, R = 2048, P = TL - R;
        for (int rank = 0; rank < 4; ++rank) {
            RadBuilder b;
            b.encs = { { "draft_head", u2_head() } };
            RadBuildCtx ctx = q4_ctx(rank, 4);
            ctx.max_tok = TT;
            ctx.max_mixed_tok = 2048;
            REQUIRE_EQ(stderr_of_rc([&] { return qwen4exp_fp8::declare(&b, &meta, &ctx); }), RAD_OK);
            qwen4exp_fp8::Model& m = qwen4exp_fp8::g_model[rank];
            REQUIRE(m.have_mtp);
            REQUIRE(m.mtp.msp_ag != 0);
            REQUIRE_EQ(m.pass_rows, R);
            CHECK_EQ(m.sp_agt != 0, form == 0);
            CHECK_EQ(m.mtp.msp_two, form == 1);
            const int64_t HN = m.hccfg.hc * m.g.n_embd;
            struct Out { int64_t agt = 0, agh = 0, h_agh = 0, mix = 0, enter_n = 0, enter_at = -1, joint = 0, part = 0, full = 0;
                         std::vector<int64_t> agh_n; };
            /* one chunk + its history pass under (pfh, sr); last = the prompt's last chunk (a logits row, drafting history) */
            auto run = [&](int pfh, int sr, bool last) {
                Out o;
                qwen4exp_fp8::fn4_sp_flag().store(2);
                qwen4exp_fp8::fn4_pair_flag().store(1);
                qwen4exp_fp8::fn4_pfh_flag().store(pfh);
                qwen4exp_fp8::fn4_sproute_flag().store(sr);
                auto pf = kit(b, {}, { (int)(last ? TL : TT) }, last ? (int32_t)(R + TT) : (int32_t)R);
                auto his = history_pass(b, *pf);
                if (!last) {
                    pf->b.n_out = 0; pf->b.out_ids = nullptr;
                    his->b.n_draft_out = 0; his->b.draft_out_ids = nullptr;
                }
                const auto v = run_passes(b, qwen4exp_fp8::step, { pf.get(), his.get() }, rank, 4);
                qwen4exp_fp8::fn4_sproute_flag().store(0);
                qwen4exp_fp8::fn4_pfh_flag().store(0);
                qwen4exp_fp8::fn4_pair_flag().store(0);
                qwen4exp_fp8::fn4_sp_flag().store(0);
                CHECK_PASSES(b, v);
                const int64_t T = last ? TL : TT;
                for (const RecIssue& i : v[0]->issues) {
                    const RecOp* op = b.op_of(i.op);
                    if (m.sp_agt && i.op == m.sp_agt) ++o.agt;
                    if (i.op == m.sp_agh) { ++o.agh; o.agh_n.push_back(i.n / HN); }
                    if (i.op && (i.op == m.mixer.op_read || i.op == m.mixer.op_read_sp)) ++o.mix;
                    if (!op) continue;
                    const bool routed = op->op.rfind("moe_gemm", 0) == 0 || op->op.rfind("moe_exl3", 0) == 0;
                    if (routed && op->op.find("shexp") == std::string::npos) {
                        if (i.n == T) ++o.joint; else if (i.n == P) ++o.part; else if (i.n == R) ++o.full;
                    }
                }
                for (const RecIssue& i : v[1]->issues) {
                    if (i.op == m.sp_agh) ++o.h_agh;
                    if (i.op == m.mtp.op_enter) { o.enter_n += i.n == RAD_N_BATCH ? his->b.n_tok : i.n; o.enter_at = i.opd.back().offset; }
                }
                rad_dev_free(m.pipe_cu_h, RAD_MEM_HOST_PINNED);
                m.pipe_cu_h = nullptr;
                m.pipe_cu_tried = false;
                return o;
            };
            /* today = q9st's arm A: the stack's sp_route on B; on F with MSP's bits off (41472: the replicated history pass) */
            const int pf_today = 7, pf_stack = form == 0 ? 55 : 23, sr_today = form == 0 ? 44544 : 41472, sr_stack = 44544 + 1048576;
            const Out am = run(pf_today, sr_today, false), sm = run(pf_stack, sr_stack, false);
            const Out al = run(pf_today, sr_today, true), sl = run(pf_stack, sr_stack, true);
            if (form == 0) {
                CHECK_EQ(am.agt, (int64_t)0);
                CHECK_EQ(am.agh, (int64_t)4);              /* today: four piece gathers at the mid chunk's end */
                CHECK_EQ(sm.agt, (int64_t)1);              /* GTO: one transpose */
                CHECK_EQ(sm.agh, (int64_t)0);
                CHECK_EQ(sm.h_agh, (int64_t)0);            /* MSP's pass reads piece r: no gather of its own */
            } else {
                CHECK(am.mix >= 2);                        /* today: the output mixer's read on a step with no logits row */
                CHECK_EQ(sm.mix, (int64_t)0);              /* OMS */
                CHECK_EQ(sm.enter_n, R);                   /* MSP2: a piece of 2,048 rows ... */
                CHECK_EQ(sm.enter_at, (int64_t)(rank / 2) * R * HN);   /* ... piece rank / 2 */
                CHECK_EQ(am.enter_n, TT);                  /* today (41472): the replicated pass over every row */
            }
            if (form == 0) {
                CHECK_EQ(sm.enter_n, R);                   /* MSP's four-piece pass: piece r on rank r */
                CHECK_EQ(sm.enter_at, (int64_t)rank * R * HN);
            }
            CHECK_EQ(sm.joint, am.joint);                  /* a mid chunk's routed passes as today (P2S's pairs) */
            CHECK_EQ(sm.full, am.full);
            CHECK_EQ(al.enter_n, TL);                      /* the last chunk's history pass (drafting rows): replicated, every row */
            CHECK_EQ(sl.enter_n, TL);
            /* the last chunk: a logits row (no OMS / GTO), PSPU's one joint routed pass a layer vs today's two */
            CHECK_EQ(al.joint, (int64_t)0);
            CHECK(al.part > 0);
            CHECK_EQ(al.part, al.full);
            CHECK_EQ(sl.part, (int64_t)0);
            CHECK_EQ(sl.full, (int64_t)0);
            CHECK_EQ(sl.joint, al.part);
            CHECK(sl.mix >= 1);                            /* the logits row's mixer read stays */
            CHECK_EQ(sl.agt, (int64_t)0);
            REQUIRE_EQ(sl.agh_n.size(), (size_t)2);        /* the tail gathers the wide stream whole for the head: 2,048 + 1,839 rows */
            CHECK_EQ(sl.agh_n[0], R);
            CHECK_EQ(sl.agh_n[1], P);
            /* today the 1,839-row piece runs whole on every rank (its stream already whole): the tail gathers the full piece only;
             * under PSPU its quarters are gathered too (+1,839 rows x HN on the link: ~1.3 ms at arm B, inside PSPU's labelled net) */
            REQUIRE_EQ(al.agh_n.size(), (size_t)1);
            CHECK_EQ(al.agh_n[0], R);
            fprintf(stderr, "    edge stack %s: rank %d: mid chunk %lld agt / %lld agh / %lld mixer reads (today %lld / %lld / %lld), history enter "
                            "%lld rows; last chunk %lld joint routed passes (today %lld + %lld), tail gathers %lld + %lld rows\n",
                    form == 0 ? "B" : "F", rank, (long long)sm.agt, (long long)sm.agh, (long long)sm.mix, (long long)am.agt,
                    (long long)am.agh, (long long)am.mix, (long long)sm.enter_n, (long long)sl.joint, (long long)al.full,
                    (long long)al.part, (long long)sl.agh_n[0], (long long)sl.agh_n[1]);
        }
    }
    unsetenv("RADIANCE_FN4_GTO");
    unsetenv("RADIANCE_FN4_MSP2");
    unsetenv("RADIANCE_FN4_MSP");
    unsetenv("RADIANCE_FN4_GATHER_INV");
    unsetenv("RADIANCE_FN4_P2X");
    unsetenv("RADIANCE_FN4_SPSERIAL");
    unsetenv("RADIANCE_FN4_SPHC");
}

TEST(flashnext_mtd_draft_passes_take_the_trunks_decode_forms) {
    using namespace rad::arch;
    setenv("RADIANCE_FN4_BIDEC", "1", 1);
    setenv("RADIANCE_FN4_X3GD_HI", "32", 1);
    RadEncoding gu{}, dn{};
    REQUIRE_EQ(exl3_encoding_make(4, EXL3_CB_MUL1, 1, &gu), RAD_OK);
    REQUIRE_EQ(exl3_encoding_make(4, EXL3_CB_MUL1, 0, &dn), RAD_OK);
    const RadEncoding row8 = rad_enc_affine(RAD_F8E4M3, RAD_F32, 1, 128);
    MetaKV mk = q4_small();
    const RadModelMeta& meta = *mk.meta();
    struct Iss { rad_op op; int64_t n; };
    const int gd0 = fn4_exl3_gd_flag().load(), mtd0 = fn4_mtpdec_flag().load();
    for (int rank = 0; rank < 4; rank += 3) {
        RadBuilder b;
        b.encs = { { "draft_head", u2_head() }, { "_hc_down.weight", row8 }, { "_hc_up.weight", row8 },
                   { "ffn_gate_up_exps", gu }, { "ffn_down_exps", dn } };
        RadBuildCtx ctx = q4_ctx(rank, 4, 32);
        REQUIRE_EQ(stderr_of_rc([&] { return qwen4exp_fp8::declare(&b, &meta, &ctx); }), RAD_OK);
        qwen4exp_fp8::Model& m = qwen4exp_fp8::g_model[rank];
        REQUIRE(m.have_mtp);
        const MoeFP8& hm = m.mtp.mlp;
        REQUIRE_EQ(hm.c.expert_exl3, 1);
        REQUIRE(hm.op_x3gd != 0u);
        CHECK_EQ(hm.x3gd_hi, (int64_t)32);
        CHECK_EQ(hm.x3gd_hi16, (int64_t)16);
        REQUIRE(m.mtp.hc_attn.op_read_bd != 0u && m.mtp.hc_mlp.op_read_bd != 0u);
        CHECK(m.mtp.hc_attn.mix_e4m3 && m.mtp.hc_mlp.mix_e4m3);
        const int64_t bdr = m.mtp.hc_attn.bd_rows;
        fn4_exl3_gd_flag().store(1);
        /* each pass's (op, rows): passes 0-2 = decode, its history pass, round 2; 3-4 = verify, its history pass */
        auto run = [&](int mask) {
            fn4_mtpdec_flag().store(mask);
            const auto dec = kit(b, std::vector<int>(20, 1), {});
            const auto his = history_pass(b, *dec);
            const auto r2 = round_pass(b, 20, 2);
            const auto ver = kit(b, std::vector<int>(20, 4), {});
            const auto hv = history_pass(b, *ver);
            const auto v = run_passes(b, qwen4exp_fp8::step, { dec.get(), his.get(), r2.get(), ver.get(), hv.get() }, rank, 4);
            CHECK_PASSES(b, v);
            std::vector<std::vector<Iss>> o;
            const int64_t nt[5] = { dec->b.n_tok, his->b.n_tok, r2->b.n_tok, ver->b.n_tok, hv->b.n_tok };
            for (size_t p = 0; p < v.size(); ++p) {
                CHECK(v[p]->step_fail.empty());
                o.emplace_back();
                for (const RecIssue& i : v[p]->issues) o.back().push_back({ i.op, i.n == RAD_N_BATCH ? nt[p] : i.n });
            }
            rad_dev_free(m.pipe_cu_h, RAD_MEM_HOST_PINNED);
            m.pipe_cu_h = nullptr;
            m.pipe_cu_tried = false;
            return o;
        };
        const auto base = run(0);
        REQUIRE_EQ(base.size(), (size_t)5);
        const int64_t prows[5] = { 20, 20, 20, 80, 80 };   /* the head's attention read rows (passes 1, 2, 4) */
        for (int mask : { 1, 2, 3, 0 }) {
            const auto got = run(mask);
            REQUIRE_EQ(got.size(), base.size());
            for (size_t p = 0; p < got.size(); ++p) {
                const bool head = p == 1 || p == 2 || p == 4;
                int64_t x3gd = 0, split = 0, rbd_a = 0, rbd_m = 0, rd_a = 0, rd_m = 0, rd_out = 0;
                std::vector<Iss> mapped;
                for (const Iss& i : got[p]) {
                    Iss q = i;
                    if (i.op == hm.op_x3gd) { ++x3gd; CHECK_EQ(i.n, (int64_t)20); continue; }   /* stands in for gate_up + down */
                    if (i.op == hm.op_gu || i.op == hm.op_dn) ++split;
                    if (i.op == m.mtp.hc_attn.op_read_bd) { ++rbd_a; q.op = m.mtp.hc_attn.op_read; }
                    if (i.op == m.mtp.hc_mlp.op_read_bd) { ++rbd_m; q.op = m.mtp.hc_mlp.op_read; }
                    if (i.op == m.mtp.hc_attn.op_read) ++rd_a;
                    if (i.op == m.mtp.hc_mlp.op_read) ++rd_m;
                    if (i.op == m.mtp.mixer.op_read) ++rd_out;
                    mapped.push_back(q);
                }
                if (!head) {   /* a trunk pass: handle for handle */
                    CHECK_EQ(got[p].size(), base[p].size());
                    for (size_t k = 0; k < std::min(got[p].size(), base[p].size()); ++k) {
                        CHECK_EQ(got[p][k].op, base[p][k].op);
                        CHECK_EQ(got[p][k].n, base[p][k].n);
                    }
                    continue;
                }
                const bool chain = (mask & 1) != 0;
                const bool bd = (mask & 2) != 0 && prows[p] <= bdr;
                CHECK_EQ(x3gd, chain ? (int64_t)1 : (int64_t)0);
                CHECK_EQ(split, chain ? (int64_t)0 : (int64_t)2);
                CHECK_EQ(rbd_a, bd ? (int64_t)1 : (int64_t)0);
                CHECK_EQ(rd_a, bd ? (int64_t)0 : (int64_t)1);
                CHECK_EQ(rbd_m, (mask & 2) ? (int64_t)1 : (int64_t)0);   /* 20 drafting rows: always within the twin */
                CHECK_EQ(rd_m, (mask & 2) ? (int64_t)0 : (int64_t)1);
                CHECK_EQ(rd_out, (int64_t)1);
                /* with the chain mapped back to the split pair at its place, the list = mask 0's */
                std::vector<Iss> want;
                for (const Iss& i : base[p]) want.push_back(i);
                if (chain) {   /* mask 0's list without its head gate_up / down = the mapped list */
                    std::vector<Iss> w2;
                    for (const Iss& i : want) if (i.op != hm.op_gu && i.op != hm.op_dn) w2.push_back(i);
                    want.swap(w2);
                }
                CHECK_EQ(mapped.size(), want.size());
                for (size_t k = 0; k < std::min(mapped.size(), want.size()); ++k) {
                    CHECK_EQ(mapped[k].op, want[k].op);
                    CHECK_EQ(mapped[k].n, want[k].n);
                }
            }
            if (mask == 0)   /* the flag is the only state: mask 0 again = the first */
                for (size_t p = 0; p < got.size(); ++p) CHECK_EQ(got[p].size(), base[p].size());
        }
        CHECK_EQ(hm.step_qmax, INT32_MAX);   /* the last run was mask 0 */
    }
    fn4_exl3_gd_flag().store(gd0);
    fn4_mtpdec_flag().store(mtd0);
    unsetenv("RADIANCE_FN4_X3GD_HI");
    unsetenv("RADIANCE_FN4_BIDEC");
}

/* ============================ unlimitedocr: the DeepEncoder batch ============================= */

namespace {

const char* k_uocr_keys[] = {
    "n_routed_experts", "num_experts_per_tok", "moe_intermediate_size", "n_shared_experts",
    "first_k_dense_replace", "scoring_func", "routed_scaling_factor", "topk_group", "n_group",
    "use_mla", "norm_topk_prob", "sliding_window_size",
};
const char* k_uocr_vals[] = { "64", "6", "896", "2", "1", "softmax", "1.0", "1", "1", "0", "0",
                              "128" };

RadModelMeta uocr_meta() {
    RadModelMeta m{};
    m.arch_id     = "unlimitedocr";
    m.name        = "test-unlimitedocr";
    m.quant       = "bf16";
    m.n_layers    = 12;
    m.n_embd      = 1280;
    m.n_head      = 10;
    m.n_head_kv   = 10;
    m.head_dim    = 128;
    m.n_ff        = 6848;
    m.n_vocab     = 129280;
    m.n_ctx_train = 32768;
    m.rms_eps     = 1e-6f;
    m.rope_theta  = 10000.0f;
    m.n_kv        = (int)(sizeof(k_uocr_keys) / sizeof(k_uocr_keys[0]));
    m.kv_key      = k_uocr_keys;
    m.kv_val      = k_uocr_vals;
    return m;
}

}  /* namespace */

/* One encode pass of two 640 tile lines (four tiles): the tower batches every GEMM over the whole
 * pass, and the segment-bounded ops carry one cu entry a tile. */
TEST(unlimitedocr_batches_the_tower_across_tile_segments) {
    RadBuilder b;
    const RadEncoding plain = rad_enc_plain(RAD_BF16);
    b.encs = { { "ffn_gate_up_exps", plain }, { "ffn_down_exps", plain } };
    RadModelMeta meta = uocr_meta();
    RadBuildCtx ctx = build_ctx();
    ctx.max_enc_patches = 16384;
    CHECK_OK(unlimitedocr_bf16::declare(&b, &meta, &ctx));
    /* A pass runs one of the two towers, so the core must not mix grids in one. */
    CHECK_EQ(b.encoder.modalities, (uint32_t)RAD_MM_IMAGE);
    CHECK_EQ(b.encoder.one_grid, 1);

    const int64_t q = 40, nseg = 2, n_patch = nseg * (2 * q + 4) * q;   /* two lines of two tiles */
    std::vector<int32_t> sh((size_t)nseg, (int32_t)q), sw((size_t)nseg, (int32_t)(2 * q + 4));
    std::vector<int32_t> cu = { 0, (int32_t)((2 * q + 4) * q), (int32_t)n_patch };
    std::vector<uint16_t> pix((size_t)n_patch * 768, 0);
    RadBatch batch{};
    batch.enc         = RAD_MM_IMAGE;
    batch.enc_n_patch = n_patch;
    batch.enc_pixels  = pix.data();
    batch.enc_n_seg   = nseg;
    batch.enc_cu      = cu.data();
    batch.enc_seg_h   = sh.data();
    batch.enc_seg_w   = sw.data();
    batch.enc_max_seg = (2 * q + 4) * q;
    RadCtx c{ .b = &b, .batch = &batch };
    unlimitedocr_bf16::step(&c, &batch);
    CHECK(c.step_fail.empty());
    CHECK_LINT(b, &c);

    /* The batch bound is the pass bound over this grid's tokens, capped at 8 (10 tiles at 40,
     * 4 at 64 for 16384 patches). */
    const auto& enc = unlimitedocr_bf16::g_model[0].enc;
    CHECK_EQ(enc.t40.Bmax, 8);
    CHECK_EQ(enc.t64.Bmax, 4);

    constexpr int64_t kTok40 = 1600, kTokP40 = 1764, kClip40 = 101;
    /* One patch-embed GEMM over all four tiles, not four of one. */
    const RecIssue* patch = issue_of(b, c, "gemm_nt_bias");
    REQUIRE(patch != nullptr);
    CHECK_EQ(patch->n, 4 * kTok40);
    /* SAM's first attention is layer 0's windowed path over the padded grid. */
    const RecIssue* sat = issue_of(b, c, "sam_attn");
    REQUIRE(sat != nullptr);
    CHECK_EQ(sat->n, 4 * kTokP40);
    REQUIRE(sat->opd.size() > 4);
    CHECK_EQ(sat->opd[3].rows, 5);
    /* Layer 2 is the first global block: no padding, four kSamTok-row segments. */
    const RecIssue* satg = issue_of(b, c, "sam_attn", 2);
    REQUIRE(satg != nullptr);
    CHECK_EQ(satg->n, 4 * kTok40);
    CHECK_EQ(satg->opd[3].rows, 5);
    /* CLIP's attention is one dense call over four kClipTok-row segments. */
    const RecIssue* cat = issue_of(b, c, "attn_dense");
    REQUIRE(cat != nullptr);
    CHECK_EQ(cat->n, 4 * kClip40);
    REQUIRE(cat->opd.size() > 4);
    CHECK_EQ(cat->opd[3].rows, 5);
    /* The unfold sees the four tiles as four kGrid-row segments. */
    const RecIssue* unf = issue_of(b, c, "conv2d_unfold");
    REQUIRE(unf != nullptr);
    CHECK_EQ(unf->opd[0].rows, 4 * q);

    /* The class row, the map cast, the fuse and the newline stay per tile: 4 / 4 / 4 / 2. */
    int cls = 0, cmap = 0, fuse = 0, nl = 0;
    for (const RecIssue& i : c.issues) {
        if (i.op == enc.t40.op_cls) ++cls;
        else if (i.op == enc.t40.op_cmap) ++cmap;
        else if (i.op == enc.t40.op_fuse_clip) ++fuse;
        else if (i.op == enc.t40.op_newline) ++nl;
    }
    CHECK_EQ(cls, 4);
    CHECK_EQ(cmap, 4);
    CHECK_EQ(fuse, 4);
    CHECK_EQ(nl, nseg);

    /* A one-tile pass is the same graph at B = 1. */
    std::vector<int32_t> sh1 = { (int32_t)q }, sw1 = { (int32_t)(q + 4) };
    std::vector<int32_t> cu1 = { 0, (int32_t)((q + 4) * q) };
    std::vector<uint16_t> pix1((size_t)((q + 4) * q) * 768, 0);
    RadBatch one{};
    one.enc         = RAD_MM_IMAGE;
    one.enc_n_patch = (q + 4) * q;
    one.enc_pixels  = pix1.data();
    one.enc_n_seg   = 1;
    one.enc_cu      = cu1.data();
    one.enc_seg_h   = sh1.data();
    one.enc_seg_w   = sw1.data();
    one.enc_max_seg = (q + 4) * q;
    RadCtx c1{ .b = &b, .batch = &one };
    unlimitedocr_bf16::step(&c1, &one);
    CHECK(c1.step_fail.empty());
    CHECK_LINT(b, &c1);
    const RecIssue* p1 = issue_of(b, c1, "gemm_nt_bias");
    REQUIRE(p1 != nullptr);
    CHECK_EQ(p1->n, kTok40);
    const RecIssue* s1 = issue_of(b, c1, "sam_attn");
    REQUIRE(s1 != nullptr);
    CHECK_EQ(s1->n, kTokP40);
    REQUIRE(s1->opd.size() > 4);
    CHECK_EQ(s1->opd[3].rows, 2);
    const RecIssue* c_1 = issue_of(b, c1, "attn_dense");
    REQUIRE(c_1 != nullptr);
    CHECK_EQ(c_1->n, kClip40);
}

/* ==================================================================== krea2 */

namespace {

/* Krea 2 with every network cut: a 36-layer conditioning language model of 256 (the last tap is
 * after layer 35), a one-block text fusion and DiT of 128-wide heads, and Wan 2.1's VAE. */
MetaKV krea2_meta() {
    RadModelMeta m{};
    m.arch_id = "krea2"; m.name = "test-krea2"; m.quant = "";
    m.n_layers = 36; m.n_embd = 256; m.n_head = 2; m.n_head_kv = 1; m.head_dim = 128;
    m.n_ff = 512; m.n_vocab = 151936; m.n_ctx_train = 32768;
    m.rms_eps = 1e-6f; m.rope_theta = 5e6f; m.rope_scale = 1.0f;
    MetaKV k(m);
    std::string mean, sd;
    for (int i = 0; i < 16; ++i) {
        mean += (i ? " " : "") + std::to_string(0.01 * i);
        sd += (i ? " " : "") + std::to_string(1.0 + 0.01 * i);
    }
    k.set("pipeline._class_name", "Krea2Pipeline")
     .set("transformer.text_hidden_dim", "256")
     .set("transformer.text_num_attention_heads", "2")
     .set("transformer.text_intermediate_size", "512")
     .set("transformer.num_layerwise_text_blocks", "1")
     .set("transformer.num_refiner_text_blocks", "1")
     .set("transformer.num_layers", "1")
     .set("transformer.attention_head_dim", "128")
     .set("transformer.num_attention_heads", "2")
     .set("transformer.num_key_value_heads", "2")
     .set("transformer.intermediate_size", "512")
     .set("transformer.axes_dims_rope", "32 48 48")
     .set("vae.latents_mean", mean.c_str())
     .set("vae.latents_std", sd.c_str());
    return k;
}

}  /* namespace */

/* `rebalance` (RAD_GEN_COND_REBALANCE, declared in the generator's cond_opts with its presets):
 * each of the twelve taps is scaled into te.h2 by its preset's gain (row 0 ComfyUI's
 * ConditioningKrea2Rebalance at its defaults, multiplier 4 times 1, 1, 1, 1, 1, 1, 1, 2.5, 5, 1.1,
 * 4, 1; rows 1 to 3 balanced, detail, subtle), f32 and rounded once, and the tap's scatter reads
 * te.h2. Without it, or with a preset row the plugin does not know, the pass issues no scale and
 * scatters te.x. */
TEST(krea2_rebalance_scales_each_tap_and_is_off_without_the_option) {
    MetaKV mk = krea2_meta();
    /* RAD_GEN_COND_REBALANCE_PRESET rows 0 (the default), 1 balanced, 2 detail, 3 subtle */
    const double gains[4][12] = {
        { 4, 4, 4, 4, 4, 4, 4, 10, 20, 4.4, 16, 4 },
        { 0.44109, 0.44109, 0.44109, 0.44109, 0.44109, 0.44109, 0.44109, 1.1027, 2.2055, 0.4852,
          1.7644, 0.44109 },
        { 0.28562, 0.28562, 0.32132, 0.32132, 0.35702, 0.35702, 0.42842, 1.0711, 2.1421, 0.53553,
          1.7851, 0.42842 },
        { 0.84759, 0.84759, 0.84759, 0.84759, 0.84759, 0.84759, 0.84759, 1.2714, 1.6952, 0.84759,
          1.2714, 0.84759 },
    };
    RadArchProbe probe{};
    REQUIRE_EQ(krea2::probe(mk.meta(), &probe), RAD_OK);
    CHECK_EQ(probe.gen_rows, (int64_t)2 * (16384 + 512));
    for (int world : { 1, 2 })
        for (int rank = 0; rank < world; ++rank) {
            RadBuilder b;
            RadBuildCtx ctx = qimg_ctx(rank, world);
            REQUIRE_EQ(stderr_of_rc([&] { return krea2::declare(&b, mk.meta(), &ctx); }), RAD_OK);
            CHECK_EQ(b.generator.cond_opts,
                     (uint32_t)(RAD_GEN_COND_REBALANCE | RAD_GEN_COND_REBALANCE_PRESET));
            const RecBuf* bx = find_b(b, "te.x");
            const RecBuf* bh = find_b(b, "te.h2");
            const RecBuf* bt = find_b(b, "te.taps");
            REQUIRE(bx && bh && bt);
            const rad_buf x = (rad_buf)(bx - b.bufs.data() + 1);
            const rad_buf h2 = (rad_buf)(bh - b.bufs.data() + 1);
            const rad_buf taps = (rad_buf)(bt - b.bufs.data() + 1);
            /* -1: no option; 0 to 3 the presets; 4 a row the plugin does not know */
            for (int preset : { -1, 0, 1, 2, 3, 4 }) {
                const bool rebalance = preset >= 0 && preset < 4;
                auto k = gen_pass(b, RAD_GEN_PASS_COND, 12);
                k->g.cond_opts = preset >= 0 ? RAD_GEN_COND_REBALANCE |
                                                   (preset << RAD_GEN_COND_REBALANCE_PRESET_SHIFT)
                                             : 0;
                RadCtx c{ .b = &b, .batch = &k->b, .rank = rank, .world = world };
                krea2::step(&c, &k->b);
                CHECK(c.step_fail.empty());
                CHECK_EQ(count_issued(issued_ops(b, c), "chan_affine"), rebalance ? 12 : 0);
                int tap = 0;
                for (size_t i = 0; i < c.issues.size(); ++i) {
                    const RecOp* o = b.op_of(c.issues[i].op);
                    if (!o || o->op != "scatter_rows" || c.issues[i].opd.size() != 3 ||
                        c.issues[i].opd[2].handle != taps)
                        continue;
                    REQUIRE(tap < 12);
                    CHECK_EQ(c.issues[i].opd[0].handle, rebalance ? h2 : x);
                    if (rebalance) {
                        REQUIRE(i > 0);
                        const RecIssue& gi = c.issues[i - 1];
                        const RecOp* g = b.op_of(gi.op);
                        REQUIRE(g && g->op == "chan_affine");
                        CHECK_EQ(gi.opd[0].handle, x);
                        CHECK_EQ(gi.opd[1].handle, h2);
                        CHECK_EQ(pint(g, "n"), 64LL);
                        CHECK_EQ(pint(g, "round"), 0LL);
                        CHECK_EQ(pstr(g, "mode"), std::string("fma"));
                        /* 64 copies of the tap's gain, and 64 zeros */
                        auto list = [](const std::string& s) {
                            std::vector<double> v;
                            std::istringstream in(s);
                            for (double d; in >> d;) v.push_back(d);
                            return v;
                        };
                        const std::vector<double> mul = list(pstr(g, "mul")), add = list(pstr(g, "add"));
                        CHECK_EQ(mul.size(), (size_t)64);
                        CHECK_EQ(add.size(), (size_t)64);
                        for (double v : mul) CHECK_EQ(v, gains[preset][tap]);
                        for (double v : add) CHECK_EQ(v, 0.0);
                    }
                    ++tap;
                }
                CHECK_EQ(tap, 12);
            }
        }
}

/* ======================================================================================================================
 * IDEAS track (24.11.2026, ~/gpu/ds41/tp8/audit-1118/HYPERFLARE-IDEAS.md row 1 "mixed pass, state ops split by role";
 * state ~/gpu/ds41/tp8/ideas/STATE.md item 1). A RIDER'S ROWS TAKE THE SAME OPS IN EVERY PASS SHAPE: the decode rows of a
 * riding MIXED pass (lever RIDE: a staged pass whose stage holds the prefill sequences only, rad_kv_stage_layer 3) must see
 * exactly what the same decode rows see in a decode-only ring pass -- every launch that covers only rider rows with the
 * same op, dispatch count, operand views (token rows, column slice, KV view: ring = cols -1) and the same batch-field
 * values (cu, num_accepted, slots, positions); a launch that spans riders AND prefill rows only for an op whose row's bytes
 * do not depend on the other rows (kRowLocal below; a GEMM band, an hc read or an expert launch spanning both is a
 * failure). Pieces: a whole-prompt first piece, a non-last piece with history, a last piece with history, two prefill
 * sequences. Negative controls: fn4_ride_stagedst_flag 1 (DEV round 61's defect: the resolve's copy lands in the stage) and
 * the BI cuts off (bi_seg 0 + hc_bi 0: the linears and hc reads span both roles) must both be DETECTED.
 * ==================================================================================================================== */
namespace ideas_rider {
/* Joint launches (spanning rider AND prefill rows) allowed in a riding pass, by why a rider's bytes cannot depend on the
 * prefill rows:
 *  kRowLocal  -- the op's row r is a function of input row r (and the row's own batch fields / KV slot) by construction;
 *  kKernelInv -- the op mixes rows in one launch (an M-banded GEMM, the router, the experts grouped by expert, the QSA
 *                indexer's score / select / work plan): a rider's bytes are invariant only if the KERNEL keeps each row's
 *                arithmetic independent of the launch's row count. That is a card property (the S9 BI set's identity under
 *                load, TESTING.md 13.11. "QWEN BI BASE = S9"), so the host pins the SET: a new op in it (a linear that lost
 *                its bi cut, an hc read made joint) fails this test until someone decides it is invariant.
 *  kStageOnly -- writes the stage at identity (store_stage_identity), which no rider row reads. */
static const std::set<std::string> kRowLocal = {
    "add", "cast", "embed_lookup", "embed_lookup_q", "gather_rows", "hc_enter", "hc_write", "gated_quant_fp8", "moe_gather",
    "ple_gate", "qk_norm_rope_gate", "qk_norm_rope_gate_kv_store_streamed", "qsa_tail_store", "kv_store_streamed",
};
static const std::set<std::string> kKernelInv = {
    "gemm_nt", "router_gemm_topk_scatter", "moe_gemm_q", "qsa_score", "qsa_select", "qsa_work",
};
struct Ent { std::string op, sig; bool joint = false, stage_only = false; int64_t a = -1, b = -1; };
static int64_t row_width(const RecBuf& rb) {
    int64_t w = 1;
    for (uint32_t i = 1; i < rb.d.rank && i < RAD_MAX_RANK; ++i) w *= rb.d.shape[i];
    return w;
}
/* One pass's issues as entries; `mt` = the build's max_tok (a token-rowed buffer's dim 0), `dt` = the rider rows, `sg` = the
 * streamed group's handle, `staged` = the pass is staged (then a streamed operand's active view is the STAGE, cols -1 the
 * ring; on an unstaged ring pass the active view IS the ring). */
static std::vector<Ent> trace(const RadBuilder& b, const RadCtx& c, int64_t mt, int64_t dt, int64_t T, uint32_t sg,
                              bool staged) {
    std::vector<Ent> out;
    for (const RecIssue& is : c.issues) {
        const RecOp* o = b.op_of(is.op);
        if (!o) continue;
        int64_t lo = INT64_MAX, hi = -1;
        bool cu_prefill = false, stage_kv = false;
        std::ostringstream s, kvs;
        s << o->op << " n" << is.n;
        for (const RadOperand& d : is.opd) {
            switch (d.kind) {
            case RAD_OPK_BUF: {
                const RecBuf& rb = b.bufs[d.handle - 1];
                const int64_t w = row_width(rb);
                if (rb.d.rank >= 1 && rb.d.shape[0] == mt && w > 0) {
                    const int64_t r0 = d.offset / w, rows = d.rows > 0 ? d.rows : T;
                    lo = std::min(lo, r0); hi = std::max(hi, r0 + rows);
                    s << " B" << d.handle << "[" << r0 << "+" << rows << " c" << d.offset % w << "/" << d.cols << "]";
                } else {
                    s << " b" << d.handle << "@" << d.offset << "/" << d.rows << "/" << d.cols;
                }
                break;
            }
            case RAD_OPK_KV: {
                std::string v;
                if (d.handle == sg) v = d.cols == -1 ? "ring" : (staged ? "stage" : "ring");
                else v = "pool" + std::to_string(d.cols);
                if (v == "stage") stage_kv = true;
                s << " K" << d.handle << "@" << d.offset << " " << v;
                kvs << " K" << d.handle << "@" << d.offset << " " << v;
                break;
            }
            case RAD_OPK_WEIGHT: case RAD_OPK_WTAB: s << " W" << d.handle << "@" << d.offset; break;
            case RAD_OPK_RAW: {
                s << " R" << d.rows << "x" << d.cols;
                /* an int32 batch field: its values (a rider launch's cu / num_accepted / slots / positions) */
                if (d.raw && d.dtype == RAD_I32 && d.rows > 0 && d.rows <= 4096) {
                    const int64_t n = d.rows * (d.cols > 0 ? d.cols : 1);
                    const int32_t* p = (const int32_t*)d.raw;
                    bool mono = n >= 2;
                    for (int64_t i = 1; i < n && mono; ++i) mono = p[i] >= p[i - 1];
                    /* a cu over the prefill sequences (cu + D): the launch reads rows from cu[0] = DT on only */
                    if (mono && p[0] == dt) cu_prefill = true;
                    s << "{";
                    for (int64_t i = 0; i < n && i < 64; ++i) s << p[i] << ",";
                    s << "}";
                }
                break;
            }
            default: s << " -"; break;
            }
        }
        if (hi < 0) continue;                       /* no token rows: a prefetch, a weight-only op */
        if (lo >= dt || cu_prefill) continue;       /* prefill rows only */
        Ent e;
        e.op = o->op; e.a = lo; e.b = hi;
        e.joint = hi > dt;
        e.stage_only = e.joint && stage_kv && o->op == "kv_store";
        e.sig = e.joint ? o->op + " JOINT" + kvs.str() : s.str();
        out.push_back(e);
    }
    return out;
}
struct Cmp { int rider_only = 0, missing = 0, extra = 0, joint_row_local = 0, joint_kernel_inv = 0, joint_bad = 0,
             joint_count_bad = 0, stage_only = 0; std::string first; };
/* a riding pass's rider entries against the decode-only reference, as multisets: every rider-only launch has its exact
 * twin in the reference (and back), every joint launch is an allowed op whose reference count matches */
/* `kinv` = the joint row-mixing ops allowed (kKernelInv, or a smaller set under lever IRS); ops in `by_rows` (lever IRS's
 * MoE passes: issued over the step's T-row buffers at the rider rows) are matched by (op, launch rows) instead of the full
 * operand signature */
static std::string rows_key(const Ent& e) { return e.op + " [" + std::to_string(e.a) + "," + std::to_string(e.b) + ")"; }
static Cmp compare(const std::vector<Ent>& ref, const std::vector<Ent>& ride,
                   const std::set<std::string>& kinv = kKernelInv, const std::set<std::string>& by_rows = {}) {
    Cmp r;
    std::map<std::string, int> ref_sig, ride_sig, ref_op, joint_op;
    for (const Ent& e : ride) {
        if (e.stage_only) { ++r.stage_only; continue; }
        if (!e.joint) { ++ride_sig[by_rows.count(e.op) ? rows_key(e) : e.sig]; ++r.rider_only; continue; }
        ++joint_op[e.op];
        if (kRowLocal.count(e.op)) ++r.joint_row_local;
        else if (kinv.count(e.op)) ++r.joint_kernel_inv;
        else { ++r.joint_bad; if (r.first.empty()) r.first = "joint launch over riders + prefill rows, op not allowed: " + e.op; }
    }
    for (const Ent& e : ref) {
        ++ref_op[e.op];
        if (!joint_op.count(e.op)) ++ref_sig[by_rows.count(e.op) ? rows_key(e) : e.sig];
    }
    for (const auto& [op, n] : joint_op)
        if (ref_op[op] != n) {
            ++r.joint_count_bad;
            if (r.first.empty()) r.first = "joint op " + op + ": " + std::to_string(n) + " in the riding pass, " +
                                           std::to_string(ref_op[op]) + " in the reference";
        }
    for (const auto& [sig, n] : ref_sig) {
        const int m = ride_sig.count(sig) ? ride_sig[sig] : 0;
        if (m < n) { r.missing += n - m; if (r.first.empty()) r.first = "reference launch missing in the riding pass: " + sig; }
    }
    for (const auto& [sig, n] : ride_sig) {
        const int m = ref_sig.count(sig) ? ref_sig[sig] : 0;
        if (n > m) { r.extra += n - m; if (r.first.empty()) r.first = "riding-pass rider launch with no reference twin: " + sig; }
    }
    return r;
}
}  /* namespace ideas_rider */

TEST(ideas_a_riders_rows_take_the_same_ops_in_every_riding_pass_shape) {
    using namespace ideas_rider;
    auto& abf = rad::arch::fn4_attbi_flag();
    auto& kbf = rad::arch::fn4_kvsbi_flag();
    auto& rsd = rad::arch::fn4_ride_stagedst_flag();
    auto& hcb = qwen4exp_fp8::fn4_hcbi_flag();
    auto& bsg = qwen4exp_fp8::fn4_biseg_flag();
    const int ab0 = abf.load(), kb0 = kbf.load(), rs0 = rsd.load(), hc0 = hcb.load(), bs0 = bsg.load();
    struct Shape { const char* name; std::vector<int> pq; int32_t ctx; };
    const std::vector<Shape> shapes = {
        { "first piece of a whole prompt (no history)", { 24 }, 0 },
        { "non-last piece with history", { 40 }, 5000 },
        { "last piece with history", { 12 }, 2048 },
        { "two prefill sequences", { 16, 8 }, 5000 },
    };
    /* arm 0 = the S9 cuts (hc_bi 5, bi_seg 3) + att_bi 6 + kvs_bi 3 + the stage-dst fix: every shape INVARIANT;
     * arm 1 = stagedst 1 (negative control: a mismatch in every shape); arm 2 = BI cuts off (negative control: joint GEMMs) */
    /* arm 3 = arm 0 + IDEAS lever IRS (role_split 7): the router, the experts and the gemm_nt projections leave the joint
     * set -- every joint launch left is per row or the QSA indexer's; arm 4 = role_split 6 (the MoE bit off): the MoE ops
     * stay joint and the arm-3 set must CATCH them (negative control of the lever's own claim) */
    auto& irs = rad::arch::fn4_role_split_flag();
    const int irs0 = irs.load();
    const std::set<std::string> kinv_irs = { "qsa_score", "qsa_select", "qsa_work" };
    const std::set<std::string> irs_rows = { "router_gemm_topk_scatter", "moe_gemm_q", "moe_gather", "gated_quant_fp8",
                                             "gemm_nt", "gemm_nt_q", "add", "cast" };
    for (int arm = 0; arm < 5; ++arm) {
        abf.store(6); kbf.store(3);
        rsd.store(arm == 1 ? 1 : 0);
        hcb.store(arm == 2 ? 0 : 5);
        bsg.store(arm == 2 ? 0 : 3);
        irs.store(arm == 3 ? 7 : arm == 4 ? 6 : 0);
        const std::vector<int> dq = { 4, 4, 4 };
        const int64_t DT = 12;
        auto build = [&](RadBuilder& b) {
            RadModelMeta meta = qwen4exp_meta();
            RadBuildCtx c = build_ctx(0, 1);
            c.max_tok = 64; c.max_seqs = 6; c.max_spec = 3; c.max_ctx = 200000;
            REQUIRE_EQ(qwen4exp_fp8::declare(&b, &meta, &c), RAD_OK);
        };
        auto run = [&](RadBuilder& b, Kit& k, bool staged) {
            int64_t blocks = 0, bbytes = 0, pitch = 0;
            resolve_geom(b, &blocks, &bbytes, &pitch);
            StreamRig* rig = new StreamRig();
            attach_stream(b, k, *rig, blocks, bbytes);
            rig->st.slots = blocks / 4;                              /* a ring smaller than the id space */
            for (size_t gi = 0; gi < b.kv_groups.size(); ++gi) k.kv[gi].seqused_h = k.used.data();
            k.b.positions_h = k.pos.data();
            RadCtx ctx;
            ctx.b = &b;
            ctx.batch = &k.b;
            ctx.stage_on = staged;
            ctx.stage_ret = 3;
            qwen4exp_fp8::step(&ctx, &k.b);
            CHECK(ctx.step_fail.empty());
            if (!ctx.step_fail.empty()) std::fprintf(stderr, "  step_fail: %s\n", ctx.step_fail.c_str());
            uint32_t sg = 0;
            for (size_t gi = 0; gi < b.kv_groups.size(); ++gi)
                if (b.kv_groups[gi].name.find("kv_attn") != std::string::npos) sg = (uint32_t)(gi + 1);
            auto t = trace(b, ctx, 64, DT, k.b.n_tok, sg, staged);
            delete rig;
            return t;
        };
        RadBuilder bref;
        build(bref);
        auto kref = kit(bref, dq, {});
        const std::vector<Ent> ref = run(bref, *kref, false);
        CHECK(ref.size() > 50);
        int detected = 0;
        for (const Shape& sh : shapes) {
            RadBuilder b;
            build(b);
            auto k = kit(b, dq, sh.pq, sh.ctx);
            const std::vector<Ent> ride = run(b, *k, true);
            const Cmp r = arm >= 3 ? compare(ref, ride, kinv_irs, irs_rows) : compare(ref, ride);
            if (const char* dd = std::getenv("IDEAS_DUMP")) {
                if (arm == std::atoi(dd)) {
                    std::fprintf(stderr, "---- ref\n");
                    for (const Ent& e : ref) std::fprintf(stderr, "R %s\n", e.sig.c_str());
                    std::fprintf(stderr, "---- ride %s\n", sh.name);
                    for (const Ent& e : ride) std::fprintf(stderr, "M [%lld,%lld) %s\n", (long long)e.a, (long long)e.b, e.sig.c_str());
                }
            }
            const bool inv = r.missing == 0 && r.extra == 0 && r.joint_bad == 0 && r.joint_count_bad == 0;
            std::fprintf(stderr, "  ideas rider arm %d %-44s ref %zu ride %zu: rider-only %d (missing %d, extra %d), joint row-local "
                                 "%d, joint kernel-invariant %d, joint other %d, joint counts off %d, stage-only %d -> %s\n",
                         arm, sh.name, ref.size(), ride.size(), r.rider_only, r.missing, r.extra, r.joint_row_local,
                         r.joint_kernel_inv, r.joint_bad, r.joint_count_bad, r.stage_only, inv ? "INVARIANT" : "DIFFERS");
            if (!inv) std::fprintf(stderr, "    first: %s\n", r.first.c_str());
            if (arm == 0 || arm == 3) CHECK(inv);
            if (!inv) ++detected;
        }
        if (arm != 0 && arm != 3) CHECK_EQ(detected, (int)shapes.size());   /* each negative control caught in every shape */
    }
    abf.store(ab0); kbf.store(kb0); rsd.store(rs0); hcb.store(hc0); bsg.store(bs0); irs.store(irs0);
}

/* IDEAS track lever VBA (rad_arch.h vba_uneven; ~/gpu/ds41/tp8/ideas/STATE.md item 5): a decode step whose sequences verify at
 * DIFFERENT depths ({4, 2, 3, 1} rows) on a streamed ring takes each sequence's alone forms under draft_vba > 0 -- the lm_head a
 * launch per alone height class (a run of >= 3-row sequences one WMMA launch, a 1- or 2-row sequence its own: here 4 | 2 | 3 | 1),
 * att_bi's per-sequence launches through the pinned law (split_rows) -- and today's forms with it off (NEGATIVE CONTROL: one
 * logits launch of 10 rows, attention off the per-sequence path because DT != D x qd). A uniform step ({4, 4, 4}) is the same
 * with the switch on and off. */
TEST(ideas_vba_uneven_depths_take_each_sequences_alone_forms) {
    auto& abf = rad::arch::fn4_attbi_flag();
    auto& kbf = rad::arch::fn4_kvsbi_flag();
    auto& hcb = qwen4exp_fp8::fn4_hcbi_flag();
    auto& bsg = qwen4exp_fp8::fn4_biseg_flag();
    auto& vba = rad::arch::fn4_vba_flag();
    const int ab0 = abf.load(), kb0 = kbf.load(), hc0 = hcb.load(), bs0 = bsg.load(), vb0 = vba.load();
    abf.store(6); kbf.store(3); hcb.store(5); bsg.store(3);
    auto run = [&](const std::vector<int>& dq, int v, std::vector<int64_t>* logits, int* pinned, int* attn_other) {
        vba.store(v);
        RadModelMeta meta = qwen4exp_meta();
        RadBuildCtx c = build_ctx(0, 1);
        c.max_tok = 64; c.max_seqs = 6; c.max_spec = 3; c.max_ctx = 200000;
        RadBuilder b;
        REQUIRE_EQ(qwen4exp_fp8::declare(&b, &meta, &c), RAD_OK);
        int64_t blocks = 0, bbytes = 0, pitch = 0;
        resolve_geom(b, &blocks, &bbytes, &pitch);
        auto k = kit(b, dq, {});
        StreamRig rig;
        attach_stream(b, *k, rig, blocks, bbytes);
        rig.st.slots = blocks / 4;
        for (size_t gi = 0; gi < b.kv_groups.size(); ++gi) k->kv[gi].seqused_h = k->used.data();
        k->b.positions_h = k->pos.data();
        RadCtx ctx;
        ctx.b = &b;
        ctx.batch = &k->b;
        qwen4exp_fp8::step(&ctx, &k->b);
        CHECK(ctx.step_fail.empty());
        logits->clear();
        *pinned = 0; *attn_other = 0;
        for (const RecIssue& is : ctx.issues) {
            const RecOp* o = b.op_of(is.op);
            if (!o) continue;
            if (o->op == "logits_gemm") logits->push_back(is.n);
            if (o->op == "attn_paged_gate_quant") {
                bool pin = false;
                for (const RecParam& p : o->p) if (p.key == "split_rows") pin = true;
                if (pin) ++*pinned; else ++*attn_other;
            }
        }
    };
    std::vector<int64_t> lg;
    int pin = 0, oth = 0;
    /* Qwen loop round 87: under bi_seg 3 every decode row keeps its alone step's WMMA class (alone a sequence verifies at the
     * published depth, q 4; VBA never cuts a lone sequence) -- one launch of the 10 decode rows; under bi_seg 2 a launch per
     * height class (a run of >= 3-row sequences one WMMA launch, a 1- or 2-row sequence its own) as the IDEAS form had it */
    bsg.store(2);
    run({ 4, 2, 3, 1 }, 1, &lg, &pin, &oth);
    CHECK(lg == (std::vector<int64_t>{ 4, 2, 3, 1 }));
    bsg.store(3);
    run({ 4, 2, 3, 1 }, 1, &lg, &pin, &oth);
    CHECK(lg == (std::vector<int64_t>{ 10 }));
    const int on_att = pin + oth;
    std::fprintf(stderr, "  ideas VBA uneven on : logits launches %zu, attention launches %d (pinned %d)\n", lg.size(), on_att, pin);
    run({ 4, 2, 3, 1 }, 0, &lg, &pin, &oth);                 /* NEGATIVE CONTROL: today */
    CHECK(lg == (std::vector<int64_t>{ 10 }));
    const int off_att = pin + oth;
    std::fprintf(stderr, "  ideas VBA uneven off: logits launches %zu, attention launches %d (pinned %d)\n", lg.size(), off_att, pin);
    /* on: att_bi's per-sequence launches (each sequence its own, as alone: 4 a layer); off: the step's joint launch (1 a layer) */
    CHECK(off_att > 0);
    CHECK_EQ(on_att, 4 * off_att);
    std::vector<int64_t> lg_on, lg_off;
    int p_on = 0, o_on = 0, p_off = 0, o_off = 0;
    run({ 4, 4, 4 }, 1, &lg_on, &p_on, &o_on);               /* a uniform step: the same either way */
    run({ 4, 4, 4 }, 0, &lg_off, &p_off, &o_off);
    CHECK(lg_on == lg_off);
    CHECK_EQ(p_on, p_off);
    CHECK_EQ(o_on, o_off);
    abf.store(ab0); kbf.store(kb0); hcb.store(hc0); bsg.store(bs0); vba.store(vb0);
}

/* Qwen loop round 89 (FINDINGS DEV DEFECT 01:35, q6vcf on gpu03: 'draft pass 0 at 96 tokens issued differently from its
 * recording ... kv_lookup_kernel grid 8192x1x1 against 7936x1x1' at draft_vba 96 beside load): lever VBA read the step's
 * per-sequence rows from RadBatch::cu_seqlens, which is DEVICE memory (the step's slab) written by an async upload on the
 * compute stream behind the step before -- on the card a host read at issue sees the previous build's rows or this one's by
 * timing. The pass key, att_bi's per-sequence runs, the lm_head's classes and the final read now read the engine's
 * rad_batch_cu_h (the build itself; rad_arch.h batch_cu_h, its lookup batch_cu_h_hook() set here to the test's table). The
 * 'device' array holds a STALE pattern and the host table the build's: the key and every issue (op, rows, each operand's offset /
 * rows) equal those of the build's pattern read directly; NEGATIVE CONTROL = the defect (no host answer): the stale array decides
 * -- two different builds over one stale slab take ONE key, and the issue differs. */
static const RadBatch* g_cuh_test_b = nullptr;
static const int32_t*  g_cuh_test_h = nullptr;
static const int32_t* cuh_test_lookup(const RadBatch* b) { return b == g_cuh_test_b ? g_cuh_test_h : nullptr; }
TEST(ideas_vba_plans_from_the_host_boundaries_not_the_device_slab) {
    auto& abf = rad::arch::fn4_attbi_flag();
    auto& kbf = rad::arch::fn4_kvsbi_flag();
    auto& hcb = qwen4exp_fp8::fn4_hcbi_flag();
    auto& bsg = qwen4exp_fp8::fn4_biseg_flag();
    auto& vba = rad::arch::fn4_vba_flag();
    const int ab0 = abf.load(), kb0 = kbf.load(), hc0 = hcb.load(), bs0 = bsg.load(), vb0 = vba.load();
    const rad::arch::RadBatchCuH hook0 = rad::arch::batch_cu_h_hook();
    rad::arch::batch_cu_h_hook() = cuh_test_lookup;
    vba.store(1);
    {   /* (1) the pass key and vba_uneven */
        RadModelMeta meta = qwen4exp_meta();
        RadBuildCtx build = build_ctx(0, 1);
        build.max_tok = 64; build.max_seqs = 4; build.max_spec = 3; build.max_ctx = 65536;
        RadBuilder graph;
        REQUIRE_EQ(qwen4exp_fp8::declare(&graph, &meta, &build), RAD_OK);
        rad_kvgroup kv_full = 0;
        for (size_t i = 0; i < graph.kv_groups.size(); ++i)
            if (graph.kv_groups[i].name.find("kv_attn") != std::string::npos) { kv_full = (rad_kvgroup)(i + 1); break; }
        REQUIRE(kv_full != 0);
        int32_t su[4] = { 900, 1200, 30000, 400 };
        RadCtx ctx{};
        RadKVGroupBatch group{};
        group.group = kv_full;
        group.seqused_h = su;
        RadBatch batch{};
        batch.phase = RAD_PHASE_DECODE; batch.n_spec = 3;
        batch.n_tok = 12; batch.n_seq = 4; batch.max_q_len = 4;
        batch.max_ctx_len = 30000; batch.n_kv_groups = 1; batch.kv = &group;
        int32_t used[1] = { 30000 };
        const int32_t stale[5] = { 0, 4, 6, 9, 12 }, pb[5] = { 0, 2, 6, 9, 12 }, pc[5] = { 0, 4, 5, 9, 12 };
        auto key = [&](const int32_t* dev, const int32_t* host) {
            batch.cu_seqlens = dev; g_cuh_test_b = &batch; g_cuh_test_h = host;
            return qwen4exp_fp8::pass_key(&ctx, &batch, used);
        };
        for (int ab : { 6, 7 }) {
            abf.store(ab);
            const uint64_t rb = key(pb, nullptr), rc = key(pc, nullptr), rs = key(stale, nullptr);
            CHECK(rb != rc); CHECK(rb != rs); CHECK(rc != rs);
            CHECK_EQ(key(stale, pb), rb);           /* the build's pattern keys the pass, whatever the slab holds */
            CHECK_EQ(key(stale, pc), rc);
            CHECK_EQ(key(pb, pb), rb);
            /* NEGATIVE CONTROL (the defect): no mirror -- both builds over one stale slab take the stale pattern's key */
            CHECK_EQ(key(stale, nullptr), key(stale, nullptr));
            CHECK(key(stale, nullptr) != rb && key(stale, nullptr) != rc);
            std::fprintf(stderr, "  VBA host boundaries att_bi %d: build 2,4,3,3 %016llx (host answer %016llx) | build 4,1,4,3 %016llx "
                         "(host answer %016llx) | stale slab 4,2,3,3 %016llx\n", ab, (unsigned long long)rb,
                         (unsigned long long)key(stale, pb), (unsigned long long)rc, (unsigned long long)key(stale, pc),
                         (unsigned long long)rs);
        }
        std::vector<int64_t> q;
        batch.cu_seqlens = stale; g_cuh_test_b = &batch; g_cuh_test_h = pb;
        CHECK(rad::arch::vba_uneven(&batch, 4, 12, &q));
        CHECK(q == (std::vector<int64_t>{ 2, 4, 3, 3 }));
        g_cuh_test_h = nullptr;                     /* NEGATIVE CONTROL: the slab's rows */
        CHECK(rad::arch::vba_uneven(&batch, 4, 12, &q));
        CHECK(q == (std::vector<int64_t>{ 4, 2, 3, 3 }));
    }
    /* (2) the step's issue: attention runs, lm_head classes and the final read, on a streamed ring (the alone-forms test's rig) */
    abf.store(6); kbf.store(3); hcb.store(5); bsg.store(2);
    using Sig = std::vector<std::vector<int64_t>>;
    auto run = [&](const std::vector<int>& dq, const int32_t* stale_cu, bool mirror, Sig* sig) {
        RadModelMeta meta = qwen4exp_meta();
        RadBuildCtx c = build_ctx(0, 1);
        c.max_tok = 64; c.max_seqs = 6; c.max_spec = 3; c.max_ctx = 200000;
        RadBuilder b;
        REQUIRE_EQ(qwen4exp_fp8::declare(&b, &meta, &c), RAD_OK);
        int64_t blocks = 0, bbytes = 0, pitch = 0;
        resolve_geom(b, &blocks, &bbytes, &pitch);
        auto k = kit(b, dq, {});
        StreamRig rig;
        attach_stream(b, *k, rig, blocks, bbytes);
        rig.st.slots = blocks / 4;
        for (size_t gi = 0; gi < b.kv_groups.size(); ++gi) k->kv[gi].seqused_h = k->used.data();
        k->b.positions_h = k->pos.data();
        if (stale_cu) k->b.cu_seqlens = stale_cu;   /* the slab still holds the step before's rows */
        g_cuh_test_b = &k->b; g_cuh_test_h = mirror ? k->cu.data() : nullptr;
        RadCtx ctx;
        ctx.b = &b;
        ctx.batch = &k->b;
        qwen4exp_fp8::step(&ctx, &k->b);
        CHECK(ctx.step_fail.empty());
        sig->clear();
        for (const RecIssue& is : ctx.issues) {
            std::vector<int64_t> row{ (int64_t)is.op, is.n };
            for (const RadOperand& o : is.opd) { row.push_back((int64_t)o.offset); row.push_back((int64_t)o.rows); }
            sig->push_back(row);
        }
    };
    const int32_t stale_cu[5] = { 0, 1, 4, 6, 10 };     /* 1, 3, 2, 4 rows: the same 10 rows over 4 sequences */
    Sig ref, fixed, defect;
    run({ 4, 2, 3, 1 }, nullptr, false, &ref);         /* the build's rows read directly */
    run({ 4, 2, 3, 1 }, stale_cu, true, &fixed);       /* a stale slab, the mirror */
    run({ 4, 2, 3, 1 }, stale_cu, false, &defect);     /* NEGATIVE CONTROL: a stale slab, no mirror */
    CHECK(!ref.empty());
    CHECK(fixed == ref);
    CHECK(defect != ref);
    size_t diff = 0;
    for (size_t i = 0; i < std::min(ref.size(), defect.size()); ++i) diff += ref[i] != defect[i] ? 1 : 0;
    std::fprintf(stderr, "  VBA host boundaries, step issue: %zu issues; host answer = build %s; no host answer: %zu of them differ (%zu vs %zu)\n",
                 ref.size(), fixed == ref ? "yes" : "NO", diff, defect.size(), ref.size());
    rad::arch::batch_cu_h_hook() = hook0; g_cuh_test_b = nullptr; g_cuh_test_h = nullptr;
    abf.store(ab0); kbf.store(kb0); hcb.store(hc0); bsg.store(bs0); vba.store(vb0);
}

/* qfn-on-ds lever QCG (Qwen loop round 96, QUEUE Q181; RADIANCE_FN4_QCG=1 with SPHC declares, sp_route bit 2097152 takes): under
 * SP-hc a delta-net mixer's block input is gathered as the codes the quarter read wrote (a_x.q8: sp_agq, the libr4d one-byte
 * form) + their f32 scales (a_x.s8: sp_ags, four rows a gather row) + every value head's a|b, projected on the quarter by a
 * replicated ssm_ab (op_abr into b_abq: sp_aga) -- instead of the bf16 rows of a_x.x, whose only readers are the codes op
 * redone on every row and op_ab. Flash-Next with an int8 trunk, EXL3 experts and RADIANCE_FN4_X3CODES (the served form:
 * the in-projection reads a_x's q8 / s8 and quantises nothing itself), four ranks, hc_sp 2, moe_pair 1:
 *  - NEGATIVE CONTROL: without RADIANCE_FN4_QCG nothing is declared (no b_abq, no gathers, no op_abr on any layer) and the
 *    switch refuses 2097152; past the range (8388608 since round 99) is refused with it;
 *  - Q (4,096 rows = 2 pieces of 2,048 on the piece path; 8,192 = 4 pieces on the whole-step path) vs today (A), the same
 *    declare: every delta-net layer after the first whose input the writes loop gathers (X of them) takes, a piece, ONE sp_agq
 *    (a_x.q8, the piece's rows x n_embd), ONE sp_ags (a_x.s8, rows x n_embd / 128), ONE op_abr over this rank's quarter
 *    (rows ceil(R / 4) at its first row) and ONE sp_aga (b_abq, rows x 96) in place of ONE sp_ag of a_x.x; that layer's
 *    codes op (hc_mix.op_codes) and its op_ab issue nothing; its conv prep reads b_abq at this rank's a and b columns
 *    (rank x 12 and 48 + rank x 12, 12 wide); every other issue is A's, in A's order; no race, clean lint;
 *  - a step whose last piece is not SP (4,096 + 1,000 rows without PSP) and a step under lever MXA (pf_hide 8) take nothing:
 *    their lists are A's issue for issue. */
TEST(flashnext_qcg_gathers_delta_net_inputs_as_codes_scales_and_ab) {
    setenv("RADIANCE_FN4_SPHC", "1", 1);
    setenv("RADIANCE_FN4_P2X", "1", 1);
    setenv("RADIANCE_FN4_GATHER_INV", "1", 1);
    setenv("RADIANCE_FN4_X3CODES", "1", 1);
    RadEncoding gu{}, dn{};
    REQUIRE_EQ(exl3_encoding_make(4, EXL3_CB_MUL1, 1, &gu), RAD_OK);
    REQUIRE_EQ(exl3_encoding_make(4, EXL3_CB_MUL1, 0, &dn), RAD_OK);
    const RadEncoding row8 = rad_enc_affine(RAD_F8E4M3, RAD_F32, 1, 128);
    const RadEncoding w8 = rad_enc_affine(RAD_I8, RAD_BF16, 1, 128);
    MetaKV mk = q4_small();
    const RadModelMeta& meta = *mk.meta();
    auto decl = [&](RadBuilder& b, int rank, int64_t T) {
        b.encs = { { "draft_head", u2_head() }, { "_hc_down.weight", row8 }, { "_hc_up.weight", row8 },
                   { "ffn_gate_up_exps", gu }, { "ffn_down_exps", dn } };
        for (const char* t : { "attn_qg.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight", "ssm_inz.weight",
                               "ssm_out.weight", "ffn_gate_up_shexp.weight", "ffn_down_shexp.weight", "qsa_qk.weight",
                               "mtp.fc.weight" })
            b.encs.push_back({ t, w8 });
        RadBuildCtx ctx = q4_ctx(rank, 4);
        ctx.max_tok = T;
        ctx.max_mixed_tok = 2048;
        return stderr_of_rc([&] { return qwen4exp_fp8::declare(&b, &meta, &ctx); });
    };
    auto unpin = [](qwen4exp_fp8::Model& m) {
        rad_dev_free(m.pipe_cu_h, RAD_MEM_HOST_PINNED);
        m.pipe_cu_h = nullptr;
        m.pipe_cu_tried = false;
    };
    unsetenv("RADIANCE_FN4_QCG");
    {   /* NEGATIVE CONTROL: unset = nothing declared, the bit refused */
        RadBuilder b;
        REQUIRE_EQ(decl(b, 0, 4096), RAD_OK);
        qwen4exp_fp8::Model& m = qwen4exp_fp8::g_model[0];
        CHECK(m.sp_on);
        CHECK(m.a_x.q8_fed);   /* the fixture is the served form: the trunk reads int8 codes the connections write */
        CHECK_EQ(m.b_abq, 0u);
        CHECK_EQ(m.sp_agq, 0u);
        CHECK_EQ(m.sp_ags, 0u);
        CHECK_EQ(m.sp_aga, 0u);
        for (const auto& l : m.layers) CHECK_EQ(l.gdn.op_abr, 0u);
        CHECK_EQ(qwen4exp_fp8::fn4_switch_impl("sp_route", 2097152), -1);
        unpin(m);
    }
    setenv("RADIANCE_FN4_QCG", "1", 1);
    CHECK_EQ(qwen4exp_fp8::fn4_switch_impl("sp_route", 8388608), -1);   /* past the range (0..8388607 since round 99's QCM) */
    CHECK_EQ(qwen4exp_fp8::fn4_switch_impl("sp_route", 2097152), 1);
    CHECK_EQ(qwen4exp_fp8::fn4_switch_impl("sp_route", 0), 1);
    auto sig = [](const RadBuilder& b, const RecIssue& i) {
        const RecOp* o = b.op_of(i.op);
        std::string t = (o ? o->op : "<null>") + " n" + std::to_string(i.n) + " l" + std::to_string(i.lane & 1);
        for (const RadOperand& d : i.opd)
            t += " " + std::to_string((int)d.kind) + ":" + std::to_string(d.handle) + "@" + std::to_string(d.offset) + "x" +
                 std::to_string(d.rows) + "c" + std::to_string(d.cols);
        return t;
    };
    int x_seen = -1;
    for (int64_t T : { (int64_t)4096, (int64_t)8192 })
        for (int rank = 0; rank < 4; rank += 3) {
            RadBuilder b;
            REQUIRE_EQ(decl(b, rank, T), RAD_OK);
            qwen4exp_fp8::Model& m = qwen4exp_fp8::g_model[rank];
            REQUIRE(m.pipe_on);
            REQUIRE(m.sp_on);
            REQUIRE(m.b_abq != 0 && m.sp_agq != 0 && m.sp_ags != 0 && m.sp_aga != 0);
            const int64_t D = m.g.n_embd, NB = D / 128, NA = 2 * m.gcfg.n_head_v_all, H = m.gcfg.n_head_v;
            CHECK_EQ(NA, (int64_t)96);
            const int64_t R = m.pass_rows, K = T / R, q = (R + 3) / 4;
            REQUIRE_EQ(R, (int64_t)2048);
            std::map<rad_op, int> abr_layer, ab_layer, codes_layer, prep_layer;
            int ngdn = 0;
            for (size_t li = 0; li < m.layers.size(); ++li) {
                const auto& l = m.layers[li];
                if (l.full) continue;
                ++ngdn;
                REQUIRE(l.gdn.op_abr != 0u);
                CHECK(l.gdn.in.i8 && !l.gdn.in.op_q);
                abr_layer[l.gdn.op_abr] = (int)li;
                ab_layer[l.gdn.op_ab] = (int)li;
                codes_layer[l.hc_mix.op_codes] = (int)li;
                prep_layer[l.gdn.op_conv_prep] = (int)li;
            }
            auto run = [&](int sr, int pfh, int64_t TT) -> std::vector<std::unique_ptr<RadCtx>> {
                qwen4exp_fp8::fn4_sp_flag().store(2);
                qwen4exp_fp8::fn4_pair_flag().store(1);
                qwen4exp_fp8::fn4_pfh_flag().store(pfh);
                CHECK_EQ(qwen4exp_fp8::fn4_switch_impl("sp_route", sr), 1);
                auto pf = kit(b, {}, { (int)TT }, (int32_t)T);
                auto v = run_passes(b, qwen4exp_fp8::step, { pf.get() }, rank, 4);
                qwen4exp_fp8::fn4_sproute_flag().store(0);
                qwen4exp_fp8::fn4_pair_flag().store(0);
                qwen4exp_fp8::fn4_sp_flag().store(0);
                qwen4exp_fp8::fn4_pfh_flag().store(0);
                CHECK_PASSES(b, v);
                CHECK(v[0]->step_fail.empty());
                CHECK_EQ(races(b, *v[0]), 0);
                unpin(m);
                return v;
            };
            const auto va = run(0, 0, T), vq = run(2097152, 0, T);
            const RadCtx& A = *va[0];
            const RadCtx& Q = *vq[0];
            /* the layers Q fed: those whose op_abr it issued */
            std::set<int> fed;
            int nq = 0, ns = 0, na = 0, nabr = 0, bad = 0;
            for (const RecIssue& i : Q.issues) {
                if (i.op == m.sp_agq) {
                    ++nq;
                    bad += !(i.opd.size() >= 1 && i.opd[0].handle == m.a_x.q8 && i.opd[0].rows == R && i.n == R * D &&
                             i.opd[0].offset % (R * D) == 0 && (i.lane & 1) == 1);
                } else if (i.op == m.sp_ags) {
                    ++ns;
                    bad += !(i.opd.size() >= 1 && i.opd[0].handle == m.a_x.s8 && i.opd[0].rows == R && i.n == R * NB &&
                             (i.lane & 1) == 1);
                } else if (i.op == m.sp_aga) {
                    ++na;
                    bad += !(i.opd.size() >= 1 && i.opd[0].handle == m.b_abq && i.opd[0].rows == R && i.n == R * NA &&
                             (i.lane & 1) == 1);
                } else if (abr_layer.count(i.op)) {
                    ++nabr;
                    fed.insert(abr_layer[i.op]);
                    /* this rank's quarter of a piece: rows [p R + rank q, + q), into b_abq at the same rows */
                    const bool ok = i.opd.size() >= 3 && i.opd[0].handle == m.a_x.x && i.opd[0].rows == q &&
                                    (i.opd[0].offset / D) % R == rank * q && i.opd.back().handle == m.b_abq &&
                                    i.opd.back().offset == i.opd[0].offset / D * NA && (i.lane & 1) == 0;
                    bad += !ok;
                }
            }
            const int X = (int)fed.size();
            CHECK(X > 0);
            CHECK(X < ngdn);   /* layer 0's input is read whole; the PLE's next layer keeps today's gather */
            CHECK_EQ(nq, X * (int)K);
            CHECK_EQ(ns, X * (int)K);
            CHECK_EQ(na, X * (int)K);
            CHECK_EQ(nabr, X * (int)K);
            CHECK_EQ(bad, 0);
            if (x_seen < 0) x_seen = X;
            CHECK_EQ(X, x_seen);   /* the same layers at both sizes and both ranks */
            /* today's list minus, for the fed layers: one sp_ag of a_x.x a piece, their codes ops and op_ab issues; the conv
             * prep's a / b operands moved onto b_abq; Q's list minus its four new kinds = that, in order */
            std::vector<std::string> want, got;
            int codes_dropped = 0, ab_dropped = 0;
            for (const RecIssue& i : A.issues) {
                if (codes_layer.count(i.op) && fed.count(codes_layer[i.op])) { ++codes_dropped; continue; }
                if (ab_layer.count(i.op) && fed.count(ab_layer[i.op])) { ++ab_dropped; continue; }
                want.push_back(sig(b, i));
            }
            CHECK_EQ(codes_dropped, X * (int)K);
            CHECK(ab_dropped >= X);   /* once a layer (whole step) or once a piece (the piece path) */
            int prep_fed = 0;
            for (const RecIssue& i : Q.issues) {
                if (i.op == m.sp_agq || i.op == m.sp_ags || i.op == m.sp_aga || abr_layer.count(i.op)) continue;
                if (prep_layer.count(i.op) && fed.count(prep_layer[i.op])) {
                    int on_abq = 0;
                    for (const RadOperand& d : i.opd)
                        if (d.handle == m.b_abq) {
                            ++on_abq;
                            bad += !(d.cols == H && (d.offset == rank * H || d.offset == NA / 2 + rank * H));
                        }
                    prep_fed += on_abq == 2;
                }
                got.push_back(sig(b, i));
            }
            CHECK(prep_fed >= X);
            CHECK_EQ(bad, 0);
            /* the a_x.x gathers Q no longer issues: exactly one a piece a fed layer, nothing else differs once they and the
             * conv preps' ab operands are set aside */
            auto strip = [&](const std::vector<std::string>& l, bool drop_ag) {
                std::vector<std::string> o;
                const std::string agx = "all_gather_rows n" + std::to_string(R * D) + " l1 0:" + std::to_string(m.a_x.x) + "@";
                for (const std::string& s : l) {
                    if (drop_ag && s.rfind(agx, 0) == 0) continue;
                    std::string t = s;
                    const auto pre = b.op_of(m.layers[1].gdn.op_conv_prep);
                    if (pre && t.rfind(pre->op + " ", 0) == 0) t = pre->op;   /* the conv prep's operands differ by design */
                    o.push_back(t);
                }
                return o;
            };
            const auto wa = strip(want, true), gq = strip(got, true);
            size_t ag_a = 0, ag_q = 0;
            for (const std::string& s : want) ag_a += s.find(" l1 0:" + std::to_string(m.a_x.x) + "@") != std::string::npos &&
                                                     s.rfind("all_gather_rows n" + std::to_string(R * D), 0) == 0;
            for (const std::string& s : got) ag_q += s.find(" l1 0:" + std::to_string(m.a_x.x) + "@") != std::string::npos &&
                                                    s.rfind("all_gather_rows n" + std::to_string(R * D), 0) == 0;
            CHECK_EQ((int)(ag_a - ag_q), X * (int)K);
            CHECK(wa == gq);
            fprintf(stderr, "    qcg: T %lld rank %d: %d of %d delta-net layers fed x %lld pieces -- %d sp_ag of a_x.x -> %d x "
                            "(sp_agq + sp_ags + op_abr + sp_aga), %d codes ops and %d op_ab issues gone, %d conv preps on b_abq\n",
                    (long long)T, rank, X, ngdn, (long long)K, (int)(ag_a - ag_q), nq, codes_dropped, ab_dropped, prep_fed);
            /* NEGATIVE CONTROLS: a step whose last piece is not SP, and lever MXA, take nothing */
            {
                const auto va2 = run(0, 0, T - 1000), vq2 = run(2097152, 0, T - 1000);
                std::vector<std::string> la, lq;
                for (const RecIssue& i : va2[0]->issues) la.push_back(sig(b, i));
                for (const RecIssue& i : vq2[0]->issues) lq.push_back(sig(b, i));
                CHECK(la == lq);
            }
            if (K == 2) {
                const auto vm = run(0, 8, T), vmq = run(2097152, 8, T);
                std::vector<std::string> la, lq;
                for (const RecIssue& i : vm[0]->issues) la.push_back(sig(b, i));
                for (const RecIssue& i : vmq[0]->issues) lq.push_back(sig(b, i));
                CHECK(la == lq);
            }
        }
    unsetenv("RADIANCE_FN4_QCG");
    unsetenv("RADIANCE_FN4_X3CODES");
    unsetenv("RADIANCE_FN4_GATHER_INV");
    unsetenv("RADIANCE_FN4_P2X");
    unsetenv("RADIANCE_FN4_SPHC");
}

/* qfn-on-ds lever QCM (Qwen loop round 99, QUEUE Q193; RADIANCE_FN4_QCG=1 declares, sp_route bit 4194304 takes): QCG's SP-serial
 * twin. On a one-run SP-serial step (the served sp_serial 1 + lever LSK's lane_kind 1) a delta-net mixer's block input is gathered
 * as the codes this rank's part read wrote (a_x.q8: ss_agq), their f32 scales at their own row of n_embd / 128 (a_x.s8: ss_agn,
 * libr4d's 16-byte-unit row -- a run's shard of ceil(T / 4) rows is rarely a multiple of four) and every value head's a|b
 * projected on this rank's rows (op_abr into b_abq: ss_aga) -- instead of the bf16 rows of a_x.x + the codes op over every row.
 * Flash-Next, int8 trunk + EXL3 experts + RADIANCE_FN4_X3CODES (the served form), four ranks, rank 0 and 3:
 *  - NEGATIVE CONTROL: without RADIANCE_FN4_QCG nothing is declared and the switch refuses 4194304; with it 4194304 is taken
 *    and 8388608 refused;
 *  - a MIXED step (4 x 4 decode rows + a 600-row chunk at 4,096: 616 rows) and a lone 1,000-row serial prefill (at 14,080):
 *    every delta-net layer whose input a connection gathers (X of them) takes ONE ss_agq (n T x n_embd), ONE ss_agn (T x 20),
 *    ONE ss_aga (T x 96), all on lane 0 at rows [0, T), and ONE op_abr over this rank's rows of the run ([lo, hi), q =
 *    ceil(T / 4)) into b_abq at the same rows, in place of ONE gather of a_x.x; that layer's codes op and op_ab issue nothing;
 *    its convolution (and, on the MIXED step, its decode rows' recurrent update) reads b_abq at this rank's a / b columns
 *    (rank x 12 and 48 + rank x 12, 12 wide); every other issue is today's, in today's order; lane_kind 1 on the new gathers;
 *    no race;
 *  - a two-run step (sp_serial 3 on the MIXED step) takes nothing: its list is today's issue for issue. */
TEST(flashnext_qcm_gathers_sp_serial_delta_net_inputs_as_codes_scales_and_ab) {
    setenv("RADIANCE_FN4_SPHC", "1", 1);
    setenv("RADIANCE_FN4_P2X", "1", 1);
    setenv("RADIANCE_FN4_GATHER_INV", "1", 1);
    setenv("RADIANCE_FN4_X3CODES", "1", 1);
    setenv("RADIANCE_FN4_SPSERIAL", "1", 1);
    setenv("RADIANCE_FN4_SPSER_LANE", "1", 1);
    RadEncoding gu{}, dn{};
    REQUIRE_EQ(exl3_encoding_make(4, EXL3_CB_MUL1, 1, &gu), RAD_OK);
    REQUIRE_EQ(exl3_encoding_make(4, EXL3_CB_MUL1, 0, &dn), RAD_OK);
    const RadEncoding row8 = rad_enc_affine(RAD_F8E4M3, RAD_F32, 1, 128);
    const RadEncoding w8 = rad_enc_affine(RAD_I8, RAD_BF16, 1, 128);
    MetaKV mk = q4_small();
    const RadModelMeta& meta = *mk.meta();
    auto decl = [&](RadBuilder& b, int rank) {
        b.encs = { { "draft_head", u2_head() }, { "_hc_down.weight", row8 }, { "_hc_up.weight", row8 },
                   { "ffn_gate_up_exps", gu }, { "ffn_down_exps", dn } };
        for (const char* t : { "attn_qg.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight", "ssm_inz.weight",
                               "ssm_out.weight", "ffn_gate_up_shexp.weight", "ffn_down_shexp.weight", "qsa_qk.weight",
                               "mtp.fc.weight" })
            b.encs.push_back({ t, w8 });
        RadBuildCtx ctx = q4_ctx(rank, 4);
        ctx.max_tok = 8192;
        ctx.max_mixed_tok = 2048;
        return stderr_of_rc([&] { return qwen4exp_fp8::declare(&b, &meta, &ctx); });
    };
    auto unpin = [](qwen4exp_fp8::Model& m) {
        rad_dev_free(m.pipe_cu_h, RAD_MEM_HOST_PINNED);
        m.pipe_cu_h = nullptr;
        m.pipe_cu_tried = false;
    };
    unsetenv("RADIANCE_FN4_QCG");
    {   /* NEGATIVE CONTROL: unset = nothing declared, the bit refused */
        RadBuilder b;
        REQUIRE_EQ(decl(b, 0), RAD_OK);
        qwen4exp_fp8::Model& m = qwen4exp_fp8::g_model[0];
        CHECK(m.spser_ok);
        CHECK(m.ss_ag != 0u);   /* lever LSK's lane_kind 1 ops: the served SP-serial form */
        CHECK_EQ(m.b_abq, 0u);
        CHECK_EQ(m.ss_agq, 0u);
        CHECK_EQ(m.ss_agn, 0u);
        CHECK_EQ(m.ss_aga, 0u);
        CHECK_EQ(qwen4exp_fp8::fn4_switch_impl("sp_route", 4194304), -1);
        unpin(m);
    }
    setenv("RADIANCE_FN4_QCG", "1", 1);
    CHECK_EQ(qwen4exp_fp8::fn4_switch_impl("sp_route", 8388608), -1);
    CHECK_EQ(qwen4exp_fp8::fn4_switch_impl("sp_route", 4194304), 1);
    CHECK_EQ(qwen4exp_fp8::fn4_switch_impl("sp_route", 0), 1);
    auto sig = [](const RadBuilder& b, const RecIssue& i) {
        const RecOp* o = b.op_of(i.op);
        std::string t = (o ? o->op : "<null>") + " n" + std::to_string(i.n) + " l" + std::to_string(i.lane & 1);
        for (const RadOperand& d : i.opd)
            t += " " + std::to_string((int)d.kind) + ":" + std::to_string(d.handle) + "@" + std::to_string(d.offset) + "x" +
                 std::to_string(d.rows) + "c" + std::to_string(d.cols);
        return t;
    };
    int x_seen = -1;
    for (int rank = 0; rank < 4; rank += 3) {
        RadBuilder b;
        REQUIRE_EQ(decl(b, rank), RAD_OK);
        qwen4exp_fp8::Model& m = qwen4exp_fp8::g_model[rank];
        REQUIRE(m.spser_ok);
        REQUIRE(m.b_abq != 0 && m.ss_agq != 0 && m.ss_agn != 0 && m.ss_aga != 0);
        const int64_t D = m.g.n_embd, NB = D / 128, NA = 2 * m.gcfg.n_head_v_all, H = m.gcfg.n_head_v;
        CHECK_EQ(NA, (int64_t)96);
        for (rad_op o : { m.ss_agq, m.ss_agn, m.ss_aga }) {   /* lane_kind 1, as the SP-serial gathers they replace */
            const RecOp* op = b.op_of(o);
            REQUIRE(op != nullptr);
            int lk = 0;
            for (const RecParam& q : op->p) if (q.key == "lane_kind" && q.ival == 1) ++lk;
            CHECK_EQ(lk, 1);
        }
        std::map<rad_op, int> abr_layer, ab_layer, codes_layer, abread_layer;
        int ngdn = 0;
        for (size_t li = 0; li < m.layers.size(); ++li) {
            const auto& l = m.layers[li];
            if (l.full) continue;
            ++ngdn;
            REQUIRE(l.gdn.op_abr != 0u);
            abr_layer[l.gdn.op_abr] = (int)li;
            ab_layer[l.gdn.op_ab] = (int)li;
            codes_layer[l.hc_mix.op_codes] = (int)li;
            for (rad_op o : { l.gdn.op_conv_prep, l.gdn.op_cr, l.gdn.op_recur }) if (o) abread_layer[o] = (int)li;
        }
        auto run = [&](const std::vector<int>& dq, int pq, int32_t ctx0, int mode, int sr) -> std::vector<std::unique_ptr<RadCtx>> {
            qwen4exp_fp8::fn4_sp_flag().store(2);
            qwen4exp_fp8::fn4_pair_flag().store(1);
            qwen4exp_fp8::fn4_hcbi_flag().store(5);
            qwen4exp_fp8::fn4_spser_flag().store(mode);
            CHECK_EQ(qwen4exp_fp8::fn4_switch_impl("sp_route", sr), 1);
            auto pf = kit(b, dq, { pq }, ctx0);
            pf->b.positions_h = pf->pos.data();
            m.spser_noted = 0;
            auto v = run_passes(b, qwen4exp_fp8::step, { pf.get() }, rank, 4);
            CHECK_EQ(m.spser_noted, mode == 3 && !dq.empty() ? 2 : 1);   /* step_serial_sp ran (its run count) */
            qwen4exp_fp8::fn4_sproute_flag().store(0);
            qwen4exp_fp8::fn4_spser_flag().store(0);
            qwen4exp_fp8::fn4_hcbi_flag().store(0);
            qwen4exp_fp8::fn4_pair_flag().store(0);
            qwen4exp_fp8::fn4_sp_flag().store(0);
            CHECK_PASSES(b, v);
            CHECK(v[0]->step_fail.empty());
            CHECK_EQ(races(b, *v[0]), 0);
            unpin(m);
            return v;
        };
        const std::vector<int> d4(4, 4);
        struct Shape { std::vector<int> dq; int pq; int32_t at; };
        for (const Shape& sh : { Shape{ d4, 600, 4096 }, Shape{ {}, 1000, 14080 } }) {
            const int64_t T = (int64_t)sh.pq + (int64_t)sh.dq.size() * 4, q = (T + 3) / 4;
            const int64_t lo = std::min<int64_t>(rank * q, T), hi = std::min<int64_t>(lo + q, T);
            const auto va = run(sh.dq, sh.pq, sh.at, 1, 512), vq = run(sh.dq, sh.pq, sh.at, 1, 512 + 4194304);
            const RadCtx& A = *va[0];
            const RadCtx& Q = *vq[0];
            std::set<int> fed;
            int nq = 0, nn = 0, na = 0, nabr = 0, bad = 0;
            for (const RecIssue& i : Q.issues) {
                if (i.op == m.ss_agq) {
                    ++nq;
                    bad += !(i.opd.size() >= 1 && i.opd[0].handle == m.a_x.q8 && i.opd[0].rows == T && i.opd[0].offset == 0 &&
                             i.n == T * D && (i.lane & 1) == 0);
                } else if (i.op == m.ss_agn) {
                    ++nn;
                    bad += !(i.opd.size() >= 1 && i.opd[0].handle == m.a_x.s8 && i.opd[0].rows == T && i.opd[0].offset == 0 &&
                             i.n == T * NB && (i.lane & 1) == 0);
                } else if (i.op == m.ss_aga) {
                    ++na;
                    bad += !(i.opd.size() >= 1 && i.opd[0].handle == m.b_abq && i.opd[0].rows == T && i.opd[0].offset == 0 &&
                             i.n == T * NA && (i.lane & 1) == 0);
                } else if (abr_layer.count(i.op)) {
                    ++nabr;
                    fed.insert(abr_layer[i.op]);
                    const bool ok = i.opd.size() >= 3 && i.opd[0].handle == m.a_x.x && i.opd[0].rows == hi - lo &&
                                    i.opd[0].offset == lo * D && i.opd.back().handle == m.b_abq &&
                                    i.opd.back().offset == lo * NA && (i.lane & 1) == 0;
                    bad += !ok;
                }
            }
            const int X = (int)fed.size();
            CHECK(X > 0);
            CHECK(X < ngdn);   /* the layers before the PLE's run replicated: their inputs are read on every row */
            CHECK_EQ(nq, X);
            CHECK_EQ(nn, X);
            CHECK_EQ(na, X);
            CHECK_EQ(nabr, X);
            CHECK_EQ(bad, 0);
            if (x_seen < 0) x_seen = X;
            CHECK_EQ(X, x_seen);   /* the same layers at both shapes and both ranks */
            std::vector<std::string> want, got;
            int codes_dropped = 0, ab_dropped = 0;
            auto is_agx = [&](const RecIssue& i) {
                const RecOp* o = b.op_of(i.op);
                return o && o->op == "all_gather_rows" && i.n == T * D && !i.opd.empty() && i.opd[0].handle == m.a_x.x;
            };
            auto norm = [&](const RecIssue& i) {
                if (abread_layer.count(i.op)) { const RecOp* o = b.op_of(i.op); return o ? o->op : std::string("<null>"); }
                return sig(b, i);
            };
            int agx_a = 0, agx_q = 0;
            for (const RecIssue& i : A.issues) {
                if (codes_layer.count(i.op) && fed.count(codes_layer[i.op])) { ++codes_dropped; continue; }
                if (ab_layer.count(i.op) && fed.count(ab_layer[i.op])) { ++ab_dropped; continue; }
                if (is_agx(i)) { ++agx_a; continue; }
                want.push_back(norm(i));
            }
            int abq_reads = 0, dec_on_abq = 0;
            for (const RecIssue& i : Q.issues) {
                if (i.op == m.ss_agq || i.op == m.ss_agn || i.op == m.ss_aga || abr_layer.count(i.op)) continue;
                if (is_agx(i)) { ++agx_q; continue; }
                if (abread_layer.count(i.op) && fed.count(abread_layer[i.op])) {
                    int on_abq = 0;
                    for (const RadOperand& d : i.opd)
                        if (d.handle == m.b_abq) {
                            ++on_abq;
                            bad += !(d.cols == H && (d.offset == rank * H || d.offset == NA / 2 + rank * H));
                        }
                    abq_reads += on_abq == 2;
                    const auto& gl = m.layers[(size_t)abread_layer[i.op]].gdn;
                    dec_on_abq += on_abq == 2 && (i.op == gl.op_cr || i.op == gl.op_recur);
                }
                got.push_back(norm(i));
            }
            CHECK(codes_dropped >= X);   /* once a band a fed layer */
            CHECK(ab_dropped >= X);      /* once a layer (twice under IRS bit 2) */
            CHECK_EQ(agx_a - agx_q, X);
            CHECK(abq_reads >= X);
            if (!sh.dq.empty()) CHECK_EQ(dec_on_abq, X);   /* the MIXED step's decode rows read b_abq too */
            else                CHECK_EQ(dec_on_abq, 0);
            CHECK_EQ(bad, 0);
            CHECK(want == got);
            fprintf(stderr, "    qcm: T %lld (%zu decode seqs) rank %d: %d of %d delta-net layers fed -- %d gathers of a_x.x -> "
                            "%d x (ss_agq + ss_agn + op_abr [%lld, %lld) + ss_aga), %d codes ops and %d op_ab issues gone, %d "
                            "GDN ops on b_abq (%d decode-row)\n",
                    (long long)T, sh.dq.size(), rank, X, ngdn, agx_a - agx_q, nq, (long long)lo, (long long)hi, codes_dropped,
                    ab_dropped, abq_reads, dec_on_abq);
        }
        {   /* NEGATIVE CONTROL: a two-run step (sp_serial 3 on the MIXED step) takes nothing */
            const auto va = run(d4, 600, 4096, 3, 512), vq = run(d4, 600, 4096, 3, 512 + 4194304);
            std::vector<std::string> la, lq;
            for (const RecIssue& i : va[0]->issues) la.push_back(sig(b, i));
            for (const RecIssue& i : vq[0]->issues) lq.push_back(sig(b, i));
            CHECK(la == lq);
        }
    }
    unsetenv("RADIANCE_FN4_QCG");
    unsetenv("RADIANCE_FN4_SPSER_LANE");
    unsetenv("RADIANCE_FN4_SPSERIAL");
    unsetenv("RADIANCE_FN4_X3CODES");
    unsetenv("RADIANCE_FN4_GATHER_INV");
    unsetenv("RADIANCE_FN4_P2X");
    unsetenv("RADIANCE_FN4_SPHC");
}

/* qfn-on-ds DECODE probe DLA (Qwen loop round 97, QUEUE Q194 = COORD 10:43's decode launch gaps; pf_hide bits 64 / 128, POST
 * only; rad_block_moe_fp8.h fn4_dlaprobe_flag): a pass of at most 256 rows issues every MoE layer's gather (bit 64) / the
 * shared arm's gated quant (bit 128) kDlaProbeExtra (4) more times, over the same operands right after the first -- the same
 * bytes (each writes an output none of its inputs alias), four launches more a layer, so the step's growth prices a tiny
 * launch on the decode path. Flash-Next, four ranks, rank 0 and 3, a 32-sequence verify (128 rows), a 4-row decode and a 512-row prompt:
 *  - the switch takes 0..255 and refuses 256; bits 64 / 128 set the probe's word (1 / 2), 0 clears it;
 *  - NEGATIVE CONTROLS: the 512-row pass at 64 / 128 / 192 and the 4-row decode at 64 (its gather rides the fused write at
 *    arw_rows 30, the release value) issue today's list, issue for issue;
 *  - at 64 / 128 / 192 on <= 256 rows: the list minus every run that repeats the run before it exactly (op, n, lane,
 *    operands) with ops of the probe's set = today's list, and the repeats = 4 x today's issues of that set (> 0); no
 *    race, clean lint. */
TEST(flashnext_dla_probe_issues_the_moe_gather_and_shared_quant_four_more_times_at_decode_heights) {
    MetaKV mk = q4_small();
    const RadModelMeta& meta = *mk.meta();
    CHECK_EQ(qwen4exp_fp8::fn4_switch_impl("pf_hide", 256), -1);
    CHECK_EQ(qwen4exp_fp8::fn4_switch_impl("pf_hide", 255), 1);
    CHECK_EQ(rad::arch::fn4_dlaprobe_flag().load(), 3);
    CHECK_EQ(qwen4exp_fp8::fn4_switch_impl("pf_hide", 64), 1);
    CHECK_EQ(rad::arch::fn4_dlaprobe_flag().load(), 1);
    CHECK_EQ(qwen4exp_fp8::fn4_switch_impl("pf_hide", 128 + 16), 1);
    CHECK_EQ(rad::arch::fn4_dlaprobe_flag().load(), 2);
    CHECK_EQ(qwen4exp_fp8::fn4_switch_impl("pf_hide", 0), 1);
    CHECK_EQ(rad::arch::fn4_dlaprobe_flag().load(), 0);
    auto sig = [](const RadBuilder& b, const RecIssue& i) {
        const RecOp* o = b.op_of(i.op);
        std::string t = (o ? o->op : "<null>") + " n" + std::to_string(i.n) + " l" + std::to_string(i.lane);
        for (const RadOperand& d : i.opd)
            t += " " + std::to_string((int)d.kind) + ":" + std::to_string(d.handle) + "@" + std::to_string(d.offset) + "x" +
                 std::to_string(d.rows) + "c" + std::to_string(d.cols);
        return t;
    };
    for (int rank = 0; rank < 4; rank += 3) {
        RadBuilder b;
        b.encs = { { "draft_head", u2_head() } };
        RadBuildCtx ctx = q4_ctx(rank, 4, 32);
        REQUIRE_EQ(qwen4exp_fp8::declare(&b, &meta, &ctx), RAD_OK);
        qwen4exp_fp8::Model& m = qwen4exp_fp8::g_model[rank];
        std::set<rad_op> gat, gq;
        for (const auto& l : m.layers) {
            for (rad_op o : { l.mlp.op_gather, l.mlp.op_gather_inv2 }) if (o) gat.insert(o);
            for (rad_op o : { l.mlp.gq_sh.op, l.mlp.gq_sh.op_q, l.mlp.gq_sh.op_quant }) if (o) gq.insert(o);
        }
        REQUIRE(!gat.empty());
        REQUIRE(!gq.empty());
        struct Pass { const char* what; std::unique_ptr<Kit> k; int64_t T; };
        std::vector<Pass> ps;
        ps.push_back({ "verify 32 x 4", kit(b, std::vector<int>(32, 4), {}), 128 });
        ps.push_back({ "decode 4 x 1", kit(b, { 1, 1, 1, 1 }, {}), 4 });
        ps.push_back({ "prompt 512", kit(b, {}, { 512 }, 2000), 512 });
        for (const Pass& p : ps) {
            auto run = [&](int v) {
                /* the release twin's arw_rows 30: past 30 rows the all-reduce is the two-shot and the gather its own launch (the
                 * served 128-row pass); at 4 rows the gather rides the fused write (nothing in bit 64's set) */
                CHECK_EQ(qwen4exp_fp8::fn4_switch_impl("arw_rows", 30), 1);
                CHECK_EQ(qwen4exp_fp8::fn4_switch_impl("pf_hide", v), 1);
                auto r = run_passes(b, qwen4exp_fp8::step, { p.k.get() }, rank, 4);
                CHECK_EQ(qwen4exp_fp8::fn4_switch_impl("pf_hide", 0), 1);
                CHECK_EQ(qwen4exp_fp8::fn4_switch_impl("arw_rows", 0), 1);
                CHECK_PASSES(b, r);
                CHECK(r[0]->step_fail.empty());
                CHECK_EQ(races(b, *r[0]), 0);
                std::vector<std::pair<rad_op, std::string>> l;
                for (const RecIssue& i : r[0]->issues) l.push_back({ i.op, sig(b, i) });
                return l;
            };
            const auto A = run(0);
            for (int v : { 64, 128, 192 }) {
                const auto D = run(v);
                std::set<rad_op> set;
                if (v & 64) set.insert(gat.begin(), gat.end());
                if (v & 128) set.insert(gq.begin(), gq.end());
                std::vector<std::string> wa, gd;
                int want_rep = 0, rep = 0;
                for (const auto& [op, s] : A) {
                    wa.push_back(s);
                    want_rep += set.count(op) ? 1 : 0;
                }
                /* a repeat = a run of 1 or 2 issues (the gated quant may be two ops: product, then codes) of the probe's set
                 * equal, issue for issue, to the run right before it */
                for (size_t i = 0; i < D.size();) {
                    size_t skip = 0;
                    for (size_t L = 1; L <= 2 && !skip; ++L) {
                        if (i < L || i + L > D.size()) continue;
                        bool same = true;
                        for (size_t j = 0; j < L && same; ++j)
                            same = set.count(D[i + j].first) && D[i + j].second == D[i - L + j].second;
                        if (same) skip = L;
                    }
                    if (skip) { rep += (int)skip; i += skip; continue; }
                    gd.push_back(D[i].second);
                    ++i;
                }
                CHECK(gd == wa);
                if (p.T <= 256) {
                    if (p.T == 128) CHECK(want_rep > 0);   /* at 4 rows the gather rides the fused all-reduce write */
                    CHECK_EQ(rep, rad::arch::kDlaProbeExtra * want_rep);
                    CHECK_EQ(D.size(), A.size() + (size_t)(rad::arch::kDlaProbeExtra * want_rep));
                } else {
                    CHECK_EQ(rep, 0);
                    CHECK(D.size() == A.size());
                }
                fprintf(stderr, "    dla: rank %d %s pf_hide %d: %zu issues today, %zu with the probe (%d repeats of the %d "
                                "issues in its set)\n", rank, p.what, v, A.size(), D.size(), rep, want_rep);
            }
        }
    }
}

/* qfn-on-ds levers SXL / SAF (Qwen loop round 101; switch moe_sdf + 2 / + 4; rad_block_moe_fp8.h MoeFP8::shexp_lane_codes,
 * shexp_lane_rows, kMoeSafBit): the int8 shared arm (gate_up over the block input's codes, the quantiser, down) of every trunk
 * MoE layer either on the SECOND LANE beside the router and the routed experts, joined back before the gather (SXL, MoeFP8's
 * lane form 1), or issued whole AHEAD of the router on lane 0 (SAF) -- at a pass of at most 256 rows. Flash-Next, four ranks
 * (rank 0 and 3), two forms (the plain fixture and the served one: int8 trunk, EXL3 experts, X3CODES), a 32 x 4 verify (128
 * rows), a 4 x 5 verify (20 rows), a 1-row decode and a 512-row prompt:
 *  - the switch takes 0..7 and refuses 8; the word is SDF 4 | SXL 1 | SAF 8 by bit; every layer with an arm is lane-safe and
 *    capped at 256 rows;
 *  - NEGATIVE CONTROLS: 0 twice = the same list; the 512-row prompt at 2 / 4 / 6 = today's list, issue for issue, no join more;
 *  - SXL (2, and 6 = 2 where lane 1 is had) at <= 256 rows: every issue of an arm op on lane 1, every other on lane 0; lane 0's
 *    issues = today's non-arm issues in today's order, lane 1's = today's arm issues in today's order (op, n, every operand);
 *    one 0 -> 1 and one 1 -> 0 join a layer more than today; NO RACE between the lanes (the fake's join model), clean lint;
 *  - SAF (4) at <= 256 rows: one lane; today's arm issues and today's other issues each in today's order, the list != today's
 *    (control), and in every layer the arm's last issue before the layer's first router-family issue; no race, clean lint. */
TEST(flashnext_sxl_saf_put_the_shared_arm_on_lane_1_or_first_with_the_same_issues_and_no_race) {
    MetaKV mk0 = q4_small();
    {   /* NEGATIVE CONTROL: without RADIANCE_FN4_SXL=1 no plane of the block input is concurrent, no arm is lane-safe, and the
         * switch refuses bit 2 (SAF's 4 is taken: lane 0 only) */
        unsetenv("RADIANCE_FN4_SXL");
        RadBuilder b0;
        b0.encs = { { "draft_head", u2_head() } };
        RadBuildCtx c0 = q4_ctx(0, 4, 32);
        REQUIRE_EQ(stderr_of_rc([&] { return qwen4exp_fp8::declare(&b0, mk0.meta(), &c0); }), RAD_OK);
        int n = 0;
        for (const auto& l : qwen4exp_fp8::g_model[0].layers)
            if (l.mlp.sh_down.op) { CHECK(!l.mlp.shexp_lane_ok); ++n; }
        CHECK(n > 0);
        CHECK(!in(b0.concurrent, qwen4exp_fp8::g_model[0].a_x.x) || qwen4exp_fp8::g_model[0].pipe_on);
        for (rad_buf p : { qwen4exp_fp8::g_model[0].a_x.q, qwen4exp_fp8::g_model[0].a_x.q8 })
            if (p) CHECK(!in(b0.concurrent, p));
        CHECK_EQ(qwen4exp_fp8::fn4_switch_impl("moe_sdf", 2), -1);
        CHECK_EQ(qwen4exp_fp8::fn4_switch_impl("moe_sdf", 6), -1);
        CHECK_EQ(qwen4exp_fp8::fn4_switch_impl("moe_sdf", 4), 1);
        CHECK_EQ(qwen4exp_fp8::fn4_switch_impl("moe_sdf", 0), 1);
    }
    setenv("RADIANCE_FN4_SXL", "1", 1);
    {   /* with the declare: the block input's planes concurrent, every arm lane-safe */
        RadBuilder b1;
        b1.encs = { { "draft_head", u2_head() } };
        RadBuildCtx c1 = q4_ctx(0, 4, 32);
        REQUIRE_EQ(stderr_of_rc([&] { return qwen4exp_fp8::declare(&b1, mk0.meta(), &c1); }), RAD_OK);
        const auto& m1 = qwen4exp_fp8::g_model[0];
        CHECK(in(b1.concurrent, m1.a_x.x));
        for (rad_buf p : { m1.a_x.q, m1.a_x.s, m1.a_x.q8, m1.a_x.s8 })
            if (p) CHECK(in(b1.concurrent, p));
    }
    CHECK_EQ(qwen4exp_fp8::fn4_switch_impl("moe_sdf", 8), -1);
    CHECK_EQ(qwen4exp_fp8::fn4_switch_impl("moe_sdf", -1), -1);
    CHECK_EQ(qwen4exp_fp8::fn4_switch_impl("moe_sdf", 7), 1);
    CHECK_EQ(qwen4exp_fp8::fn4_sdf_word().load(), rad::arch::kMoeSdfBit | 1 | rad::arch::kMoeSafBit);
    CHECK_EQ(qwen4exp_fp8::fn4_switch_impl("moe_sdf", 2), 1);
    CHECK_EQ(qwen4exp_fp8::fn4_sdf_word().load(), 1);
    CHECK_EQ(qwen4exp_fp8::fn4_switch_impl("moe_sdf", 4), 1);
    CHECK_EQ(qwen4exp_fp8::fn4_sdf_word().load(), rad::arch::kMoeSafBit);
    CHECK_EQ(qwen4exp_fp8::fn4_switch_impl("moe_sdf", 1), 1);
    CHECK_EQ(qwen4exp_fp8::fn4_sdf_word().load(), rad::arch::kMoeSdfBit);
    CHECK_EQ(qwen4exp_fp8::fn4_switch_impl("moe_sdf", 0), 1);
    CHECK_EQ(qwen4exp_fp8::fn4_sdf_word().load(), 0);
    auto sig = [](const RadBuilder& b, const RecIssue& i) {   /* op, n and every operand; the lane apart */
        const RecOp* o = b.op_of(i.op);
        std::string t = (o ? o->op : "<null>") + " n" + std::to_string(i.n);
        for (const RadOperand& d : i.opd)
            t += " " + std::to_string((int)d.kind) + ":" + std::to_string(d.handle) + "@" + std::to_string(d.offset) + "x" +
                 std::to_string(d.rows) + "c" + std::to_string(d.cols) + "r" + std::to_string((long long)d.raw);
        return t;
    };
    RadEncoding gu{}, dn{};
    REQUIRE_EQ(exl3_encoding_make(4, EXL3_CB_MUL1, 1, &gu), RAD_OK);
    REQUIRE_EQ(exl3_encoding_make(4, EXL3_CB_MUL1, 0, &dn), RAD_OK);
    const RadEncoding row8 = rad_enc_affine(RAD_F8E4M3, RAD_F32, 1, 128);
    const RadEncoding w8 = rad_enc_affine(RAD_I8, RAD_BF16, 1, 128);
    MetaKV mk = q4_small();
    const RadModelMeta& meta = *mk.meta();
    int checked = 0;
    for (int served : { 0, 1 }) {
        if (served) {
            setenv("RADIANCE_FN4_SPHC", "1", 1);
            setenv("RADIANCE_FN4_P2X", "1", 1);
            setenv("RADIANCE_FN4_GATHER_INV", "1", 1);
            setenv("RADIANCE_FN4_X3CODES", "1", 1);
        }
        for (int rank = 0; rank < 4; rank += 3) {
            RadBuilder b;
            b.encs = { { "draft_head", u2_head() } };
            if (served) {
                b.encs.push_back({ "_hc_down.weight", row8 });
                b.encs.push_back({ "_hc_up.weight", row8 });
                b.encs.push_back({ "ffn_gate_up_exps", gu });
                b.encs.push_back({ "ffn_down_exps", dn });
                for (const char* t : { "attn_qg.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight", "ssm_inz.weight",
                                       "ssm_out.weight", "ffn_gate_up_shexp.weight", "ffn_down_shexp.weight", "qsa_qk.weight",
                                       "mtp.fc.weight" })
                    b.encs.push_back({ t, w8 });
            }
            RadBuildCtx ctx = q4_ctx(rank, 4, 32);
            REQUIRE_EQ(stderr_of_rc([&] { return qwen4exp_fp8::declare(&b, &meta, &ctx); }), RAD_OK);
            qwen4exp_fp8::Model& m = qwen4exp_fp8::g_model[rank];
            /* the arm's ops a layer, and the layer's router family (the routed arm's first issues) */
            std::map<rad_op, int> arm_of, router_of;
            int arms = 0;
            for (size_t li = 0; li < m.layers.size(); ++li) {
                const auto& mo = m.layers[li].mlp;
                if (!mo.sh_down.op) continue;
                CHECK(mo.shexp_lane == &qwen4exp_fp8::fn4_sdf_word());
                CHECK(mo.shexp_lane_ok);   /* the codes arm is lane-safe (shexp_lane_codes) */
                CHECK_EQ(mo.shexp_lane_rows, (int64_t)256);
                if (served) CHECK(mo.sh_gate_up.i8 && !mo.sh_gate_up.op_q);   /* int8 over the hc read's codes (X3CODES) */
                for (rad_op o : { mo.sh_gate_up.op, mo.sh_gate_up.op_dec, mo.sh_gate_up.op_q, mo.gq_sh.op, mo.gq_sh.op_q,
                                  mo.gq_sh.op_quant, mo.sh_down.op, mo.sh_down.op_dec, mo.sh_down.op_q, mo.op_sgate, mo.op_swfold })
                    if (o) arm_of[o] = (int)li;
                for (rad_op o : { mo.op_router_fused, mo.op_router_fused_inv2, mo.op_router, mo.op_topk, mo.op_scatter,
                                  mo.op_topk_scatter, mo.op_scatter_inv2 })
                    if (o) router_of[o] = (int)li;
                ++arms;
            }
            REQUIRE(arms > 0);
            struct Pass { const char* what; std::unique_ptr<Kit> k; int64_t T; };
            std::vector<Pass> ps;
            ps.push_back({ "verify 32 x 4", kit(b, std::vector<int>(32, 4), {}), 128 });
            ps.push_back({ "verify 4 x 5", kit(b, std::vector<int>(4, 5), {}), 20 });
            ps.push_back({ "decode 1 x 1", kit(b, { 1 }, {}), 1 });
            ps.push_back({ "prompt 512", kit(b, {}, { 512 }, 2000), 512 });
            for (const Pass& p : ps) {
                struct Run { std::vector<std::string> s; std::vector<int> lane; std::vector<rad_op> op; size_t j01 = 0, j10 = 0; };
                auto run = [&](int v) {
                    CHECK_EQ(qwen4exp_fp8::fn4_switch_impl("arw_rows", 30), 1);   /* the release twin's */
                    CHECK_EQ(qwen4exp_fp8::fn4_switch_impl("moe_sdf", v), 1);
                    auto r = run_passes(b, qwen4exp_fp8::step, { p.k.get() }, rank, 4);
                    CHECK_EQ(qwen4exp_fp8::fn4_switch_impl("moe_sdf", 0), 1);
                    CHECK_EQ(qwen4exp_fp8::fn4_switch_impl("arw_rows", 0), 1);
                    CHECK_PASSES(b, r);
                    CHECK(r[0]->step_fail.empty());
                    /* races() counts every operand as read and written; here a pair races only where one of the two WRITES
                     * the common element (an operand the op declares neither way counts as both, as lint_step reads it):
                     * both arms read the block input (x, its codes) by design. */
                    const RadCtx& c = *r[0];
                    auto writes = [&](const RecIssue& is, rad_buf h) {
                        const RecOp* o = b.op_of(is.op);
                        return o && (in(o->writes, h) || !in(o->reads, h));
                    };
                    int nr = 0, shown = 0;
                    for (size_t i = 0; i < c.issues.size(); ++i)
                        for (size_t j = i + 1; j < c.issues.size(); ++j) {
                            if (ordered(c, i, j)) continue;
                            bool meet = false;
                            for (const RadOperand& pa : c.issues[i].opd)
                                for (const RadOperand& qa : c.issues[j].opd) {
                                    rad_buf bp = 0, bq = 0;
                                    int64_t pl = 0, ph = 0, ql = 0, qh = 0;
                                    if (!meet && reach(b, pa, &bp, &pl, &ph) && reach(b, qa, &bq, &ql, &qh) && bp == bq &&
                                        pl < qh && ql < ph && (writes(c.issues[i], bp) || writes(c.issues[j], bq))) {
                                        meet = true;
                                        if (shown++ < 6)
                                            fprintf(stderr, "      race: issue %zu %s (lane %d) / %zu %s (lane %d) on '%s'\n", i,
                                                    b.op_of(c.issues[i].op)->op.c_str(), c.issues[i].lane, j,
                                                    b.op_of(c.issues[j].op)->op.c_str(), c.issues[j].lane,
                                                    b.bufs[bp - 1].name.c_str());
                                    }
                                }
                            nr += meet ? 1 : 0;
                        }
                    CHECK_EQ(nr, 0);
                    /* the conservative count (every operand read and written) is today's where nothing moved lanes */
                    if (!(v & 2) || p.T > 256) CHECK_EQ(races(b, c), 0);
                    Run out;
                    for (const RecIssue& i : r[0]->issues) {
                        out.s.push_back(sig(b, i));
                        out.lane.push_back(i.lane);
                        out.op.push_back(i.op);
                    }
                    for (const RecJoin& j : r[0]->joins) {
                        if (j.from == 0 && j.to == 1) ++out.j01;
                        if (j.from == 1 && j.to == 0) ++out.j10;
                    }
                    return out;
                };
                const Run A = run(0), A2 = run(0);
                CHECK(A.s == A2.s && A.lane == A2.lane);   /* control: the same list twice */
                std::vector<std::string> a_arm, a_rest;
                for (size_t i = 0; i < A.s.size(); ++i) (arm_of.count(A.op[i]) ? a_arm : a_rest).push_back(A.s[i]);
                for (int v : { 2, 6, 4 }) {
                    const Run R = run(v);
                    if (p.T > 256) {   /* NEGATIVE CONTROL: above the cap nothing moves */
                        CHECK(R.s == A.s && R.lane == A.lane);
                        CHECK_EQ(R.j01, A.j01);
                        CHECK_EQ(R.j10, A.j10);
                        continue;
                    }
                    CHECK(!a_arm.empty());
                    std::vector<std::string> arm, rest;
                    int arm_l1 = 0, rest_l1 = 0;
                    for (size_t i = 0; i < R.s.size(); ++i) {
                        const bool a = arm_of.count(R.op[i]) != 0;
                        (a ? arm : rest).push_back(R.s[i]);
                        if (R.lane[i] == 1) (a ? arm_l1 : rest_l1) += 1;
                    }
                    CHECK(arm == a_arm);     /* the arm's issues, in today's order */
                    CHECK(rest == a_rest);   /* everything else, in today's order */
                    CHECK(R.s != A.s || R.lane != A.lane);   /* control: the form did act */
                    if (v & 2) {   /* SXL: the arm on lane 1, the rest on lane 0, a join each way a layer more */
                        CHECK_EQ(arm_l1, (int)arm.size());
                        CHECK_EQ(rest_l1, 0);
                        CHECK(R.j01 >= A.j01 + (size_t)arms);
                        CHECK(R.j10 >= A.j10 + (size_t)arms);
                    } else {       /* SAF: one lane; each layer's arm before the layer's router family */
                        CHECK_EQ(arm_l1 + rest_l1, 0);
                        std::map<int, size_t> last_arm, first_router;
                        for (size_t i = 0; i < R.s.size(); ++i) {
                            if (auto it = arm_of.find(R.op[i]); it != arm_of.end()) last_arm[it->second] = i;
                            if (auto it = router_of.find(R.op[i]); it != router_of.end() && !first_router.count(it->second))
                                first_router[it->second] = i;
                        }
                        int before = 0;
                        for (const auto& [l, i] : last_arm)
                            if (first_router.count(l)) {
                                CHECK(i < first_router[l]);
                                before += i < first_router[l] ? 1 : 0;
                            }
                        CHECK(before > 0);
                    }
                    ++checked;
                    fprintf(stderr, "    sxl/saf: %s rank %d %s moe_sdf %d: %zu issues (%zu of the arm), joins 0->1 %zu / 1->0 %zu "
                                    "(today %zu / %zu)\n", served ? "served" : "plain", rank, p.what, v, R.s.size(), arm.size(),
                            R.j01, R.j10, A.j01, A.j10);
                }
            }
            if (served) {
                rad_dev_free(m.pipe_cu_h, RAD_MEM_HOST_PINNED);
                m.pipe_cu_h = nullptr;
                m.pipe_cu_tried = false;
            }
        }
        if (served) {
            unsetenv("RADIANCE_FN4_X3CODES");
            unsetenv("RADIANCE_FN4_GATHER_INV");
            unsetenv("RADIANCE_FN4_P2X");
            unsetenv("RADIANCE_FN4_SPHC");
        }
    }
    unsetenv("RADIANCE_FN4_SXL");
    CHECK_EQ(checked, 2 * 2 * 3 * 3);
}

/* qfn-on-ds lever EPS (Qwen loop round 98, QUEUE Q179's expert-parallel form; RADIANCE_FN4_EPSWAP=<file>): the served
 * EXL3 experts are expert parallel at four ranks (rank r owns model experts [r E/4, (r+1) E/4) whole); a pair a:b in the
 * file has expert b's weights declared at a's local index on a's rank and the reverse (MoeFP8::gx), and the scatter
 * family (moe_scatter / _inv, router_topk_scatter, router_gemm_topk_scatter / _inv) takes the list as its `swap` parameter
 * (libr4d ep_swap; tests/r4d_emu test_eps holds the kernels to it). The fixture: 32 experts, 8 a rank, the EXL3 encodings.
 * NEGATIVE CONTROL: unset (and a file naming no layer of the model) = no `swap` parameter anywhere and every rank's
 * experts its own run; refusals: the probed layer 0, an id past the model's experts, an id twice, a malformed line. */
TEST(flashnext_eps_declares_swapped_experts_and_hands_the_scatter_its_swap_list) {
    setenv("RADIANCE_FN4_SPHC", "1", 1);
    setenv("RADIANCE_FN4_P2X", "1", 1);
    setenv("RADIANCE_FN4_GATHER_INV", "1", 1);
    setenv("RADIANCE_FN4_X3CODES", "1", 1);
    RadEncoding gu{}, dn{};
    REQUIRE_EQ(exl3_encoding_make(4, EXL3_CB_MUL1, 1, &gu), RAD_OK);
    REQUIRE_EQ(exl3_encoding_make(4, EXL3_CB_MUL1, 0, &dn), RAD_OK);
    const RadEncoding row8 = rad_enc_affine(RAD_F8E4M3, RAD_F32, 1, 128);
    const RadEncoding w8 = rad_enc_affine(RAD_I8, RAD_BF16, 1, 128);
    MetaKV mk = q4_small();
    const RadModelMeta& meta = *mk.meta();
    auto decl = [&](RadBuilder& b, int rank) {
        b.encs = { { "draft_head", u2_head() }, { "_hc_down.weight", row8 }, { "_hc_up.weight", row8 },
                   { "ffn_gate_up_exps", gu }, { "ffn_down_exps", dn } };
        for (const char* t : { "attn_qg.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight", "ssm_inz.weight",
                               "ssm_out.weight", "ffn_gate_up_shexp.weight", "ffn_down_shexp.weight", "qsa_qk.weight",
                               "mtp.fc.weight" })
            b.encs.push_back({ t, w8 });
        RadBuildCtx ctx = q4_ctx(rank, 4);
        ctx.max_tok = 4096;
        ctx.max_mixed_tok = 2048;
        return stderr_of_rc([&] { return qwen4exp_fp8::declare(&b, &meta, &ctx); });
    };
    auto unpin = [](qwen4exp_fp8::Model& m) {
        rad_dev_free(m.pipe_cu_h, RAD_MEM_HOST_PINNED);
        m.pipe_cu_h = nullptr;
        m.pipe_cu_tried = false;
    };
    /* the gate_up codes views of layer l in declaration order (the run: even places, then odd), as expert numbers */
    auto gu_run = [](const RadBuilder& b, int l) {
        std::vector<int> v;
        const std::string pre = "blk." + std::to_string(l) + ".ffn_gate_up_exps.";
        for (const auto& w : b.weights)
            if (w.name.rfind(pre, 0) == 0 && w.name.size() > pre.size() + 7 &&
                w.name.compare(w.name.size() - 7, 7, ".weight") == 0)
                v.push_back(std::atoi(w.name.c_str() + pre.size()));
        return v;
    };
    /* every scatter-family op of the layer: its `swap` parameter ("" = none) */
    auto swaps_of = [](const RadBuilder& b, const rad::arch::MoeFP8& moe) {
        std::vector<std::string> v;
        for (rad_op o : { moe.op_scatter, moe.op_scatter_inv2, moe.op_topk_scatter, moe.op_router_fused,
                          moe.op_router_fused_inv2 }) {
            if (!o) continue;
            std::string s;
            for (const RecParam& p : b.op_of(o)->p) if (p.key == "swap") s = p.sval;
            v.push_back(s);
        }
        return v;
    };
    char path[] = "/tmp/arch_test_eps_XXXXXX";
    const int fd = mkstemp(path);
    REQUIRE(fd >= 0);
    close(fd);
    auto write = [&](const char* text) {
        /* a new path each time: the plugin parses a file once a path */
        static int n = 0;
        const std::string p = std::string(path) + "." + std::to_string(++n);
        FILE* f = std::fopen(p.c_str(), "w");
        std::fputs(text, f);
        std::fclose(f);
        setenv("RADIANCE_FN4_EPSWAP", p.c_str(), 1);
        return p;
    };
    std::vector<std::vector<int>> runs_today[4];
    for (int pass = 0; pass < 2; ++pass) {
        /* NEGATIVE CONTROL: unset, then a file naming only a layer past the model's (layer 30) */
        if (pass == 0) unsetenv("RADIANCE_FN4_EPSWAP");
        else write("# no layer of this model\n30 1:2\n");
        for (int rank = 0; rank < 4; ++rank) {
            RadBuilder b;
            REQUIRE_EQ(decl(b, rank), RAD_OK);
            qwen4exp_fp8::Model& m = qwen4exp_fp8::g_model[rank];
            std::vector<std::vector<int>> runs;
            for (size_t li = 0; li < m.layers.size(); ++li) {
                const auto& moe = m.layers[li].mlp;
                CHECK(moe.eps.empty());
                CHECK(moe.eps_list == nullptr);
                for (const std::string& s : swaps_of(b, moe)) CHECK(s.empty());
                std::vector<int> r = gu_run(b, (int)li);
                std::vector<int> want;
                for (int q = 0; q < 2; ++q)
                    for (int i = q; i < 8; i += 2) want.push_back(8 * rank + i);
                CHECK(r == want);
                runs.push_back(r);
            }
            if (pass == 0) runs_today[rank] = runs;
            else CHECK(runs == runs_today[rank]);
            unpin(m);
        }
    }
    /* the lever: layer 1 swaps 3 (rank 0) with 12 (rank 1) and 5 (rank 0) with 30 (rank 3); layer 2 swaps 9 with 10
     * (both rank 1's); layer 3 nothing */
    write("# lever EPS fixture\n1 3:12 5:30   # two crossing pairs\n2 9:10\n");
    for (int rank = 0; rank < 4; ++rank) {
        RadBuilder b;
        REQUIRE_EQ(decl(b, rank), RAD_OK);
        qwen4exp_fp8::Model& m = qwen4exp_fp8::g_model[rank];
        REQUIRE(m.layers.size() >= 4);
        auto sw = [](int id, const std::vector<std::pair<int, int>>& s) {
            for (const auto& [a, c] : s) { if (id == a) return c; if (id == c) return a; }
            return id;
        };
        const std::vector<std::pair<int, int>> L1 = { { 3, 12 }, { 5, 30 } }, L2 = { { 9, 10 } }, L0 = {};
        for (int li = 1; li <= 3; ++li) {
            const auto& moe = m.layers[(size_t)li].mlp;
            const auto& S = li == 1 ? L1 : li == 2 ? L2 : L0;
            const char* want_list = li == 1 ? "3:12,5:30" : li == 2 ? "9:10" : "";
            CHECK_EQ(moe.eps.size(), S.size());
            CHECK_EQ(std::string(moe.eps_list ? moe.eps_list : ""), std::string(want_list));
            const auto sws = swaps_of(b, moe);
            CHECK(sws.size() >= 2);   /* the scatter and at least one fused router */
            for (const std::string& s : sws) CHECK_EQ(s, std::string(want_list));
            std::vector<int> want;
            for (int q = 0; q < 2; ++q)
                for (int i = q; i < 8; i += 2) want.push_back(sw(8 * rank + i, S));
            CHECK(gu_run(b, li) == want);
            for (int64_t e = 0; e < 8; ++e) CHECK_EQ((int)moe.gx(e), sw(8 * rank + (int)e, S));
        }
        /* the moved experts: on rank 0 expert 12 at local 3, 30 at local 5; on rank 1 expert 3 at local 4 */
        if (rank == 0) { CHECK_EQ((int)m.layers[1].mlp.gx(3), 12); CHECK_EQ((int)m.layers[1].mlp.gx(5), 30); }
        if (rank == 1) { CHECK_EQ((int)m.layers[1].mlp.gx(4), 3); CHECK_EQ((int)m.layers[2].mlp.gx(1), 10); }
        if (rank == 3) CHECK_EQ((int)m.layers[1].mlp.gx(6), 5);
        /* every model expert of layer 1 declared exactly once over the four ranks: checked below by union */
        unpin(m);
    }
    {
        std::multiset<int> all;
        for (int rank = 0; rank < 4; ++rank) {
            RadBuilder b;
            REQUIRE_EQ(decl(b, rank), RAD_OK);
            for (int v : gu_run(b, 1)) all.insert(v);
            unpin(qwen4exp_fp8::g_model[rank]);
        }
        CHECK_EQ(all.size(), (size_t)32);
        for (int e = 0; e < 32; ++e) CHECK_EQ(all.count(e), (size_t)1);
    }
    /* refusals */
    for (const char* bad : { "0 1:9\n", "1 3:40\n", "1 3:12 12:5\n", "1 3:3\n", "1 3-12\n", "x 3:12\n" }) {
        write(bad);
        RadBuilder b;
        CHECK(decl(b, 0) != RAD_OK);
        unpin(qwen4exp_fp8::g_model[0]);
    }
    unsetenv("RADIANCE_FN4_EPSWAP");
    std::remove(path);
}
