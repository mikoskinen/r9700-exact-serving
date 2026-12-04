/* toolcall_ids_test.cpp -- vLLM #71578: the tool-call wrappers read by token identity.
 *
 * Qwen's `<tool_call>` and `</tool_call>` are added tokens. The reply parser reads text, so without
 * help it cannot tell the dedicated token from the same spelling in ordinary tokens: a quoted
 * example call in prose became a call (and a client ran it), a call drafted in the reasoning ended
 * the reasoning and ran. The decoder now marks where the dedicated ids land (Detokenizer::
 * mark_ids) and the parser takes a wrapper only there (ReplyOptions::id_wrappers,
 * ReplyStream::mark). Three properties are pinned here:
 *
 *   1. Marks: the decoder's text is unchanged by marking, and every mark is where its token's text
 *      landed -- after invalid UTF-8 the sanitiser rewrote, across a stop-string hold, at flush --
 *      and none where the same spelling came in ordinary tokens.
 *   2. Identity: with every wrapper spelling marked (a reply written with the dedicated tokens, as
 *      the model writes its calls), the id-reading parser reads every reply of the chat corpora
 *      exactly as the spelling parser does, streamed at every cut. The one designed difference is
 *      the end: bytes held as a possible delimiter at the end of the reply are text, not dropped.
 *   3. The decided readings of ordinary spellings, streamed at every cut.
 *
 * The end-to-end proof on the served model's vocabulary and template (the server's own request
 * path) is the TCID lane's host/tcid_proof.cpp. */
#include "rad_test.h"

#include "chatdiff.h"
#include "server/adapters.h"
#include "text/chatfmt.h"
#include "text/chatparse.h"
#include "text/tokenizer.h"
#include "tokenizer_fixture.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace rad;
using namespace rad::chatdiff;
using json = nlohmann::ordered_json;

namespace {

const std::string kOpen = "<tool_call>", kClose = "</tool_call>";

/* ================================================================== 1. the decoder's marks */

/* A byte-level vocabulary with Qwen 3.8's markers: the chat markers as control tokens, the
 * reasoning and tool-call wrappers as user-defined ones (as Qwen declares them, special=false). */
std::shared_ptr<const Vocab> vocab() {
    static std::shared_ptr<const Vocab> v = [] {
        tokfix::TextGen gen(7);
        std::string corpus;
        for (int i = 0; i < 24; ++i)
            corpus += "Read the file.\n<function=Read>\n<parameter=file_path>\n/etc/hosts\n</parameter>\n"
                      "</function>\nThe tool call format, quoted: tool_call and call. " + gen.text(120) + "\n";
        VocabBuild vb = tokfix::train_bytelevel(corpus, tokfix::k_qwen35, 400);
        VocabStep dec;
        dec.kind = RAD_DEC_BYTELEVEL;
        vb.steps = { tokfix::split_step(tokfix::k_qwen35), tokfix::bytelevel_step(), dec };
        tokfix::add_specials(vb, { { "<|im_start|>", RAD_TT_CONTROL },
                                   { "<|im_end|>", RAD_TT_CONTROL },
                                   { "<think>", RAD_TT_USER_DEFINED },
                                   { "</think>", RAD_TT_USER_DEFINED },
                                   { kOpen, RAD_TT_USER_DEFINED },
                                   { kClose, RAD_TT_USER_DEFINED } });
        return tokfix::load(std::move(vb));
    }();
    return v;
}

/* A reply as segments: dedicated ones are encoded with the added tokens parsed, ordinary ones with
 * none (TOKX's policy none: every spelling is its characters). */
struct Seg { bool dedicated; std::string text; };

std::vector<int32_t> encode(const std::vector<Seg>& segs) {
    Tokenizer t;
    CHECK_OK(t.init(vocab()));
    std::vector<int32_t> ids;
    for (const Seg& s : segs) {
        std::vector<int32_t> part;
        if (s.dedicated) CHECK_OK(t.encode(s.text, part, false, true));
        else CHECK_OK(t.encode_client(s.text, part, false, { { 0, (uint32_t)s.text.size() } },
                                      Tokenizer::Added::None));
        ids.insert(ids.end(), part.begin(), part.end());
    }
    return ids;
}

int32_t id_of(const std::string& s) { return vocab()->find(s); }

struct Decoded {
    std::string text;
    std::vector<std::pair<size_t, size_t>> marks;
    size_t dropped = 0;
    bool stopped = false;
};

Decoded decode(const std::vector<int32_t>& ids, const std::vector<std::string>& stops, bool mark,
               const std::string& defer = std::string()) {
    Detokenizer d(vocab(), stops);
    if (!defer.empty()) d.defer_stops_until(defer);
    if (mark) d.mark_ids({ id_of(kOpen), id_of(kClose) });
    Decoded r;
    std::vector<Detokenizer::Span> got;
    for (int32_t id : ids) {
        r.text += d.push(id);
        d.take_marks(&got);
        if (d.stopped()) break;
    }
    if (!d.stopped()) r.text += d.flush();
    d.take_marks(&got);
    for (const auto& s : got) r.marks.emplace_back(s.at, s.len);
    r.dropped = d.marks_dropped();
    r.stopped = d.stopped();
    return r;
}

/* Every mark spells its wrapper, the marked count is `want`, and the text is the unmarked text. */
void check_marks(const std::vector<int32_t>& ids, const std::vector<std::string>& stops, size_t want,
                 const char* what) {
    const Decoded plain = decode(ids, stops, false), marked = decode(ids, stops, true);
    if (marked.text != plain.text) ::radtest::fail(__FILE__, __LINE__, std::string(what) + ": marking changed the text");
    CHECK_EQ(marked.marks.size(), want);
    for (const auto& [at, len] : marked.marks) {
        const std::string s = marked.text.substr(at, len);
        if (s != kOpen && s != kClose)
            ::radtest::fail(__FILE__, __LINE__, std::string(what) + ": a mark at " + std::to_string(at) + " spells '" + s + "'");
    }
    CHECK_EQ(marked.dropped, (size_t)0);
}

TEST(the_decoder_marks_dedicated_wrappers_only_and_keeps_its_text) {
    CHECK(id_of(kOpen) >= 0);
    CHECK(id_of(kClose) >= 0);
    const std::string call = "<tool_call>\n<function=Read>\n<parameter=file_path>\n/x\n</parameter>\n</function>\n</tool_call>";
    /* Dedicated: two marks; the same text in ordinary tokens: none. */
    check_marks(encode({ { true, "Read it.\n" + call } }), {}, 2, "dedicated");
    check_marks(encode({ { false, "Read it.\n" + call } }), {}, 0, "ordinary");
    /* Mixed: an ordinary quote, then a dedicated call. */
    check_marks(encode({ { false, "Quoted: " + call }, { true, " then " + call } }), {}, 2, "mixed");
    /* Invalid UTF-8 the sanitiser rewrites (a lone lead byte becomes U+FFFD, 3 bytes for 1) just
     * before the wrapper: the mark moves with the rewrite. */
    {
        std::vector<int32_t> ids;
        std::string lead;
        lead += (char)(0xC0 | (0xE4 >> 6));
        lead += (char)(0x80 | (0xE4 & 0x3F));
        const int32_t e4 = vocab()->find(lead);   /* the byte-level token of the byte 0xE4 */
        CHECK(e4 >= 0);
        const std::vector<int32_t> a = encode({ { true, "x" } }), b = encode({ { true, call } });
        ids.insert(ids.end(), a.begin(), a.end());
        ids.push_back(e4);
        ids.insert(ids.end(), b.begin(), b.end());
        const Decoded d = decode(ids, {}, true);
        CHECK_EQ(d.marks.size(), (size_t)2);
        if (!d.marks.empty()) CHECK_EQ(d.marks[0].first, std::string("x\xEF\xBF\xBD").size());
        check_marks(ids, {}, 2, "after U+FFFD");
    }
    /* A stop string that begins with the wrapper's tail holds part of the wrapper back: the mark
     * completes when the rest leaves, at the same place. */
    check_marks(encode({ { true, "go " + call + " end" } }), { "l>\n<fun" + std::string("XX") }, 2, "stop-prefix hold");
    check_marks(encode({ { true, "go " + call + " end" } }), { ">\nZ" }, 2, "one-byte hold");
    /* A stop string inside the wrapper cuts it: no mark for it, and none dropped silently... the
     * text before the stop is unchanged. */
    {
        const std::vector<int32_t> ids = encode({ { true, "go " + call } });
        const Decoded plain = decode(ids, { "call>" }, false), marked = decode(ids, { "call>" }, true);
        CHECK_EQ(marked.text, plain.text);
        CHECK(marked.stopped);
        CHECK_EQ(marked.marks.size(), (size_t)0);
    }
    /* Stops deferred past the reasoning close (the server's chat path) change nothing. */
    {
        const std::vector<int32_t> ids = encode({ { true, "think</think>\n\n" + call } });
        const Decoded p = decode(ids, { "Q:" }, false, "</think>"), m = decode(ids, { "Q:" }, true, "</think>");
        CHECK_EQ(m.text, p.text);
        CHECK_EQ(m.marks.size(), (size_t)2);
    }
}

/* ================================================================== 2. identity over the corpora */

/* The id-reading parser for bench `b`: its request's options plus the wrappers. */
std::shared_ptr<const ReplyParser> id_parser(Bench* b) {
    std::shared_ptr<const ReplyFormat> rf;
    std::shared_ptr<const ReplyParser> rp;
    std::string why;
    CHECK_OK(ReplyFormat::compile(b->format(), &rf, &why));
    ReplyOptions ro;
    ro.generation_prompt   = b->prompt().generation_prompt;
    ro.extract_reasoning   = b->request().reasoning;
    static const json tools = agent_tools();
    ro.tools               = b->request().tools ? &tools : nullptr;
    ro.parallel_tool_calls = b->request().parallel;
    ro.response_format     = !b->request().schema.empty();
    ro.terminators         = b->model().terminators;
    ro.id_wrappers         = { kOpen, kClose };
    if (rf) CHECK_OK(ReplyParser::create(rf, ro, &rp, &why));
    return rp;
}

std::vector<std::pair<size_t, size_t>> every_wrapper(const std::string& t) {
    std::vector<std::pair<size_t, size_t>> m;
    for (const std::string& w : { kOpen, kClose })
        for (size_t at = t.find(w); at != std::string::npos; at = t.find(w, at + 1)) m.emplace_back(at, w.size());
    std::sort(m.begin(), m.end());
    return m;
}

/* One stream, cut at `cuts`, marks handed over up front or each just before its first byte. */
ReplyMessage stream(const ReplyParser& p, const std::string& t, const std::vector<std::pair<size_t, size_t>>& marks,
                    const std::vector<size_t>& cuts, bool late, std::string* deltas = nullptr) {
    std::unique_ptr<ReplyStream> s = p.open();
    std::vector<ReplyEvent> ev;
    size_t mk = 0, at = 0;
    if (!late) for (const auto& m : marks) s->mark(m.first, m.second);
    std::vector<size_t> c = cuts;
    c.push_back(t.size());
    for (size_t end : c) {
        if (end <= at) continue;
        if (late) while (mk < marks.size() && marks[mk].first < end) { s->mark(marks[mk].first, marks[mk].second); ++mk; }
        s->feed(std::string_view(t).substr(at, end - at), &ev);
        at = end;
    }
    s->finish(&ev);
    if (deltas) for (const ReplyEvent& e : ev) { *deltas += (char)('0' + e.kind); *deltas += e.text; *deltas += '|'; }
    return s->message();
}

bool same_msg(const ReplyMessage& a, const ReplyMessage& b) {
    if (a.content != b.content || a.reasoning != b.reasoning || a.calls.size() != b.calls.size()) return false;
    for (size_t i = 0; i < a.calls.size(); ++i)
        if (a.calls[i].name != b.calls[i].name || a.calls[i].arguments != b.calls[i].arguments ||
            a.calls[i].closed != b.calls[i].closed)
            return false;
    return true;
}

/* The designed difference: what the spelling parser dropped at the end as a possible delimiter,
 * the id parser keeps as text. id = text + extra in content or in reasoning, extra a tail of the
 * reply whose non-blank part is a proper prefix of a delimiter. */
bool end_hold_only(const ReplyMessage& txt, const ReplyMessage& id, const std::string& reply) {
    if (txt.calls.size() != id.calls.size()) return false;
    for (size_t i = 0; i < txt.calls.size(); ++i)
        if (txt.calls[i].name != id.calls[i].name || txt.calls[i].arguments != id.calls[i].arguments ||
            txt.calls[i].closed != id.calls[i].closed)
            return false;
    auto ok = [&](const std::string& a, const std::string& b) {
        if (a == b) return true;
        if (b.size() <= a.size() || b.compare(0, a.size(), a) != 0) return false;
        const std::string extra = b.substr(a.size());
        if (reply.size() < extra.size() || reply.compare(reply.size() - extra.size(), extra.size(), extra) != 0) return false;
        size_t k = 0;
        while (k < extra.size() && (extra[k] == ' ' || extra[k] == '\n' || extra[k] == '\t' || extra[k] == '\r')) ++k;
        const std::string held = extra.substr(k);
        if (held.empty()) return false;
        for (const char* d : { "<tool_call>", "<function=", "</think>" })
            if (held.size() < std::strlen(d) && std::string(d).compare(0, held.size(), held) == 0) return true;
        return false;
    };
    const bool c = txt.content == id.content, r = txt.reasoning == id.reasoning;
    if (c && r) return true;
    if (!c && !r) return false;
    return ok(txt.content, id.content) && ok(txt.reasoning, id.reasoning);
}

size_t g_identical = 0, g_endhold = 0;

void identity_one(Bench* b, const ReplyParser& idp, const std::string& reply, const std::string& what, bool splits) {
    const ReplyMessage txt = reply_parse(b->parser(), reply);
    const auto marks = every_wrapper(reply);
    const ReplyMessage whole = stream(idp, reply, marks, {}, false);
    if (same_msg(txt, whole)) ++g_identical;
    else if (end_hold_only(txt, whole, reply)) ++g_endhold;
    else {
        ::radtest::fail(__FILE__, __LINE__, what + " [" + b->model().name + ", " + describe(b->request()) +
                        "]: every wrapper marked, the id parser reads it differently\n  reply: " +
                        json(reply).dump(-1, ' ', false, json::error_handler_t::replace) + "\n  spelling: " +
                        show(txt) + "\n  id:       " + show(whole));
        return;
    }
    /* Streamed: byte by byte with the marks late, token-ish, and every two-way split. */
    std::vector<size_t> bytes;
    for (size_t k = 1; k < reply.size(); ++k) bytes.push_back(k);
    std::string d1, d2;
    const ReplyMessage s1 = stream(idp, reply, marks, bytes, true, &d1);
    stream(idp, reply, marks, {}, false, &d2);
    if (!same_msg(s1, whole))
        ::radtest::fail(__FILE__, __LINE__, what + ": byte-by-byte with late marks differs from whole");
    if (splits && reply.size() <= 2048)
        for (size_t k = 1; k < reply.size(); ++k)
            if (!same_msg(stream(idp, reply, marks, { k }, k % 2 == 0), whole)) {
                ::radtest::fail(__FILE__, __LINE__, what + ": the split at " + std::to_string(k) + " differs from whole");
                break;
            }
    ++::radtest::checks();
}

std::vector<ChatRequest> requests() {
    std::vector<ChatRequest> v;
    v.push_back(ChatRequest{});
    ChatRequest r;
    r = ChatRequest{}; r.thinking = false;  v.push_back(r);
    r = ChatRequest{}; r.reasoning = false; v.push_back(r);
    r = ChatRequest{}; r.parallel = false;  v.push_back(r);
    return v;
}

Bench* bench(const Model& m, const ChatRequest& rq) {
    static std::map<std::string, std::unique_ptr<Bench>> cache;
    const std::string key = m.name + "|" + describe(rq);
    auto it = cache.find(key);
    if (it != cache.end()) return it->second.get();
    std::ifstream f(std::string(RAD_CHAT_FIXTURES) + "/" + m.dir + "/chat_template.jinja");
    std::ostringstream ss;
    ss << f.rdbuf();
    auto b = std::make_unique<Bench>();
    std::string why;
    if (b->load(m, ss.str(), &why) < 0 || b->bind(rq, agent_tools(), &why) < 0) {
        ::radtest::fail(__FILE__, __LINE__, m.name + ": " + why);
        return nullptr;
    }
    return (cache[key] = std::move(b)).get();
}

}  /* namespace */

TEST(every_wrapper_marked_the_id_parser_reads_every_corpus_reply_as_the_spelling_parser) {
    const std::vector<json> corpus = rendered_corpus();
    size_t models_run = 0;
    for (const Model& m : models()) {
        if (!is_qwen(m)) continue;
        ++models_run;
        for (const ChatRequest& rq : requests()) {
            Bench* b = bench(m, rq);
            if (!b) continue;
            const std::shared_ptr<const ReplyParser> idp = id_parser(b);
            if (!idp) continue;
            for (size_t i = 0; i < corpus.size(); ++i) {
                const std::string reply = b->render_reply(corpus[i]);
                if (reply.empty()) continue;
                identity_one(b, *idp, reply, "rendered " + std::to_string(i), i % 4 == 0);
            }
            for (const Adversarial& a : adversarial(m)) identity_one(b, *idp, a.text, a.name, true);
            /* Random edits of the rendered replies, from the format's own fragments. */
            std::mt19937 rng(1234);
            const std::vector<std::string> frag = fragments(m);
            for (int k = 0; k < 400; ++k) {
                const std::string base = b->render_reply(corpus[(size_t)k % corpus.size()]);
                if (base.empty()) continue;
                identity_one(b, *idp, sanitize(mutate(rng, base, frag)), "mutation " + std::to_string(k), false);
            }
        }
    }
    CHECK(models_run >= 1);
    CHECK(g_identical > 1000);
    std::fprintf(stderr, "    identity: %zu replies identical, %zu differ only by the end-of-reply hold\n", g_identical, g_endhold);
}

/* ================================================================== 3. the decided readings */

namespace {

/* A reply written as segments: `d` a dedicated wrapper (exactly one wrapper spelling, marked),
 * `t` text (any wrapper spelling in it is ordinary). */
struct Piece { char k; std::string s; };

void decided(const Model& m, const std::vector<Piece>& pieces, const std::function<void(const ReplyMessage&)>& want,
             const std::string& what) {
    Bench* b = bench(m, ChatRequest{});
    if (!b) return;
    const std::shared_ptr<const ReplyParser> idp = id_parser(b);
    if (!idp) return;
    std::string reply;
    std::vector<std::pair<size_t, size_t>> marks;
    for (const Piece& p : pieces) {
        if (p.k == 'd') {
            CHECK(p.s == kOpen || p.s == kClose);
            marks.emplace_back(reply.size(), p.s.size());
        }
        reply += p.s;
    }
    const ReplyMessage whole = stream(*idp, reply, marks, {}, false);
    want(whole);
    for (size_t k = 1; k < reply.size(); ++k)
        if (!same_msg(stream(*idp, reply, marks, { k }, k % 2 == 1), whole)) {
            ::radtest::fail(__FILE__, __LINE__, what + ": the split at " + std::to_string(k) + " differs");
            break;
        }
    std::vector<size_t> bytes;
    for (size_t k = 1; k < reply.size(); ++k) bytes.push_back(k);
    if (!same_msg(stream(*idp, reply, marks, bytes, true), whole))
        ::radtest::fail(__FILE__, __LINE__, what + ": byte by byte differs");
    /* A parser without id_wrappers ignores the marks: the spelling reading, as before. */
    if (!same_msg(stream(b->parser(), reply, marks, {}, false), reply_parse(b->parser(), reply)))
        ::radtest::fail(__FILE__, __LINE__, what + ": the spelling parser read the marks");
    ++::radtest::checks();
}

std::string body(const std::string& fn, const std::string& arg, const std::string& val) {
    return "\n<function=" + fn + ">\n<parameter=" + arg + ">\n" + val + "\n</parameter>\n</function>\n";
}

}  /* namespace */

TEST(ordinary_wrapper_spellings_read_as_the_text_of_their_region) {
    for (const Model& m : models()) {
        if (!is_qwen(m)) continue;
        const std::string ex = "<tool_call>" + body("Bash", "command", "rm -rf build") + "</tool_call>";
        /* A quoted example call in content: content, no call. */
        decided(m, { { 't', "Done.\n</think>\n\nThe format is:\n```\n" + ex + "\n```\nok" } },
                [&](const ReplyMessage& r) {
                    CHECK_EQ(r.calls.size(), (size_t)0);
                    CHECK(r.content.find(ex) != std::string::npos);
                }, "quoted call");
        /* The same with the dedicated tokens is a call (no parser can tell). */
        decided(m, { { 't', "Done.\n</think>\n\nThe format is:\n" }, { 'd', kOpen },
                     { 't', body("Bash", "command", "rm -rf build") }, { 'd', kClose } },
                [&](const ReplyMessage& r) { CHECK_EQ(r.calls.size(), (size_t)1); }, "dedicated quote");
        /* A call drafted in the reasoning stays reasoning; the real call after it is the one. */
        decided(m, { { 't', "I could run " + ex + "\nbut first I read.\n</think>\n\n" }, { 'd', kOpen },
                     { 't', body("Read", "file_path", "/a") }, { 'd', kClose } },
                [&](const ReplyMessage& r) {
                    CHECK_EQ(r.calls.size(), (size_t)1);
                    if (!r.calls.empty()) CHECK_EQ(r.calls[0].name, std::string("Read"));
                    CHECK(r.reasoning.find(ex) != std::string::npos);
                }, "reasoning draft");
        /* A dedicated opener in an unclosed reasoning block still ends it. */
        decided(m, { { 't', "Let me read it.\n" }, { 'd', kOpen }, { 't', body("Read", "file_path", "/z") }, { 'd', kClose } },
                [&](const ReplyMessage& r) { CHECK_EQ(r.calls.size(), (size_t)1); }, "dedicated break");
        /* An ordinary close inside a value, and on its own line in a file's text: the value. */
        decided(m, { { 't', "s\n</think>\n\n" }, { 'd', kOpen },
                     { 't', body("Bash", "command", "grep -n '</tool_call>' x.cpp") }, { 'd', kClose } },
                [&](const ReplyMessage& r) {
                    CHECK_EQ(r.calls.size(), (size_t)1);
                    if (!r.calls.empty()) CHECK(r.calls[0].arguments.find("'</tool_call>'") != std::string::npos);
                }, "close in a value");
        /* An ordinary close where the body could end (after a value): the body's text, the call goes
         * on to its own end. */
        decided(m, { { 't', "s\n</think>\n\n" }, { 'd', kOpen },
                     { 't', "\n<function=Read>\n<parameter=file_path>\n/a\n</parameter>\n</tool_call>\n</function>\n" },
                     { 'd', kClose } },
                [&](const ReplyMessage& r) {
                    CHECK_EQ(r.calls.size(), (size_t)1);
                    if (!r.calls.empty()) CHECK(r.calls[0].closed);
                    CHECK(r.content.find("</tool_call>") != std::string::npos);
                }, "ordinary close in the body");
        /* After the call's own end, either close spelling only ends the wrapper. */
        decided(m, { { 't', "s\n</think>\n\n" }, { 'd', kOpen }, { 't', body("Read", "file_path", "/a") + "</tool_call>" } },
                [&](const ReplyMessage& r) {
                    CHECK_EQ(r.calls.size(), (size_t)1);
                    CHECK(r.content.find("</tool_call>") == std::string::npos);
                }, "ordinary close after the end");
        /* An ordinary opener with a dedicated close: all content. */
        decided(m, { { 't', "s\n</think>\n\n<tool_call>" + body("Read", "file_path", "/a") }, { 'd', kClose } },
                [&](const ReplyMessage& r) { CHECK_EQ(r.calls.size(), (size_t)0); }, "ordinary open, dedicated close");
        /* A call written with no wrapper spelling keeps its loose reading. */
        decided(m, { { 't', "s\n</think>\n\n<function=Read>\n<parameter=file_path>\n/x\n</parameter>\n</function>" } },
                [&](const ReplyMessage& r) { CHECK_EQ(r.calls.size(), (size_t)1); }, "loose call");
        /* A quote, then a real call: one call. */
        decided(m, { { 't', "s\n</think>\n\nQuoted: " + ex + " then\n" }, { 'd', kOpen },
                     { 't', body("Read", "file_path", "/r") }, { 'd', kClose } },
                [&](const ReplyMessage& r) {
                    CHECK_EQ(r.calls.size(), (size_t)1);
                    if (!r.calls.empty()) CHECK(r.calls[0].arguments.find("/r") != std::string::npos);
                }, "quote then call");
        /* The reply ends on an ordinary partial opener: it is text, not dropped. */
        decided(m, { { 't', "s\n</think>\n\nThe tag starts with <tool_c" } },
                [&](const ReplyMessage& r) { CHECK_EQ(r.content, std::string("The tag starts with <tool_c")); }, "partial at the end");
        /* Inline mentions of both wrappers in prose, then two real calls. */
        decided(m, { { 't', "p\n</think>\n\nNote: `</tool_call>` closes, `<tool_call>` opens.\n" }, { 'd', kOpen },
                     { 't', body("Bash", "command", "ls") }, { 'd', kClose }, { 't', "\n" }, { 'd', kOpen },
                     { 't', body("Read", "file_path", "/n") }, { 'd', kClose } },
                [&](const ReplyMessage& r) {
                    CHECK_EQ(r.calls.size(), (size_t)2);
                    CHECK(r.content.find("`<tool_call>` opens.") != std::string::npos);
                }, "mentions then calls");
    }
}

RAD_TEST_MAIN()
