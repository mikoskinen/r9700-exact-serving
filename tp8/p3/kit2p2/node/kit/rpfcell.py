#!/usr/bin/env python3
"""rpfcell.py OUTDIR [ORDER] (tp8 loop P55, PREFILL round 64) -- lever RPF's cell on a RUNNING DS41 server (:8090, DS41_URL) started
with RADIANCE_RPF=2 on the LEADER (only a body with "rpf": true gets the warm request): Claude Code's tool loop in its smallest form.
Per conversation (ORDER, default ABBA; A = the first turn's body carries "rpf": true, B = its control without it, each its own nonce):
  t1  = system + tools (read_file / run / write_file) + a user turn of RPF_HEAD tokens of code-like lines + a task that asks for a
        new ~100-line module through write_file; tool_choice "required" (a forced call through the grammar), greedy, thinking off,
        RPF_T1TOK tokens at most, blocking -> a LONG reply that ends in a tool call (the case RPF is for: the follow-up re-prefills the
        whole reply without it);
  ...   RPF_THINK seconds (the client's tool time; under A the server prefills the reply + empty tool-result headers in it);
  t2  = t1's history + the assistant message as the reply gave it (content, reasoning_content when non-empty, the calls with their
        ids) + one tool result a call (a short 'ok: wrote N bytes'; RPF_RESULT=n: n tokens of output lines instead), tool_choice
        "auto", RPF_MAXTOK tokens greedy, streamed (TTFT = the first
        delta): the follow-up whose prefix hit RPF moves;
  reset, t2c = t2's body cold (its reference text and cold TTFT).
One 'RPFCELL {json}' line a conversation (t1 / t2 / t2c TTFT, prompt / cached tokens, finish, t2 vs t2c IDENTICAL) and a summary line
'RPFCELL-SUM': A vs B t2 TTFT p50 and cached p50, identity counts. Read beside the leader's 'lever RPF: warm request N after ..: status
200 in X s' lines (one per A conversation; none for B) and, with RADIANCE_PP_PF_TIMELINE=1, the t2 PF timeline lines. RPF_PING=1:
one no-argument tool 'ping', forced by name (the host smoke on the tiny llama). RPF_CHOICE=auto: t1's tool_choice "auto" instead of
"required" (if the forced form is refused or ends in no call).
RPF_MODE=text (P55b, lever PPO's card check; RPF plays no part): t1 has no tools and its reply is RPF_T1TOK tokens of free text
(ignore_eos), t2 = t1's history + the reply + a new user line; B conversations only make sense (ORDER BB). With a reply past a grid
step (>= ~2,048 tokens beyond t1's tail snapshot) today's cache lets t2 adopt the reply's DECODE-written rows (lever PSK-CR's replay
at the grid point under the hit): t2 vs t2c DIFFERENT confirms the exposure, IDENTICAL with RADIANCE_PREFIX_PROMPT_ONLY=1 closes it;
the line also prints t2's cached tokens against t1's prompt (cached > t1 prompt = rows of the reply adopted).
RPF_MODE=ids (P55b at the engine, no re-render; ORDER BB): t1 = /completion over the tokenized prompt (RPF_T1TOK tokens, greedy,
ignore_eos), t2 = /completion over the prompt ids + the reply's own tokens + a new line's ids (RPF_MAXTOK tokens), reset, t2c the same
cold; reply_rows_adopted = the attention-cached tokens of t2 (/metrics) - t1's prompt; t2 vs t2c token ids (the first differing).
Stdlib only."""
import hashlib, json, os, statistics, sys, time, urllib.request

URL = os.environ.get("DS41_URL", "http://127.0.0.1:8090")
out = sys.argv[1]
order = sys.argv[2] if len(sys.argv) > 2 else "ABBA"
HEAD = int(os.environ.get("RPF_HEAD", "8000"))
RESULT = int(os.environ.get("RPF_RESULT", "0"))
T1TOK = int(os.environ.get("RPF_T1TOK", "3000"))
THINK = float(os.environ.get("RPF_THINK", "3"))
MAXTOK = int(os.environ.get("RPF_MAXTOK", "64"))
MODE = os.environ.get("RPF_MODE", "tools")
os.makedirs(out, exist_ok=True)

TOOLS = [
    {"type": "function", "function": {"name": "read_file", "description": "Read a file of the repository.",
                                      "parameters": {"type": "object", "properties": {"path": {"type": "string"}},
                                                     "required": ["path"]}}},
    {"type": "function", "function": {"name": "run", "description": "Run a shell command in the repository.",
                                      "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}},
                                                     "required": ["cmd"]}}},
    {"type": "function", "function": {"name": "write_file", "description": "Create or overwrite a file of the repository.",
                                      "parameters": {"type": "object", "properties": {"path": {"type": "string"},
                                                                                      "content": {"type": "string"}},
                                                     "required": ["path", "content"]}}},
]
if os.environ.get("RPF_PING") == "1":   # the host smoke (the tiny llama): a no-argument tool, a forced call that completes
    TOOLS = [{"type": "function", "function": {"name": "ping", "description": "Takes no arguments.",
                                               "parameters": {"type": "object", "properties": {}}}}]
SYS = "You are a coding agent working in /work. Use the tools to read files and run commands before you answer."


def lines(tag, n_tok, seed):
    o, n, k = [], 0, 0
    while n < n_tok:
        k += 1
        o.append("%s %05d: def f%d_%d(buf): return g%d(buf, step=%d) or %d  # module m%d\n"
                 % (tag, k, seed, k, (k * 13 + seed) % 89, k % 17, (k * 5) % 11, (k * 7 + seed) % 97))
        n += 25
    return "".join(o)


def model_id():
    with urllib.request.urlopen(URL + "/v1/models", timeout=30) as r:
        return json.load(r)["data"][0]["id"]


def reset():
    try:
        urllib.request.urlopen(urllib.request.Request(URL + "/reset_prefix_cache", b"", method="POST"), timeout=60).read()
    except Exception:  # noqa: BLE001
        pass


def post(body, stream):
    req = urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.time()
    res = dict(status=None, ttft=-1.0, content="", reasoning="", calls=[], finish=None, usage={}, err=None, raw=None)
    try:
        with urllib.request.urlopen(req, timeout=900) as r:
            res["status"] = r.status
            if not stream:
                j = json.load(r)
                res["ttft"] = time.time() - t0
                res["raw"] = j
                ch = j["choices"][0]
                m = ch.get("message") or {}
                res["content"] = m.get("content") or ""
                res["reasoning"] = m.get("reasoning_content") or ""
                res["calls"] = [dict(id=t.get("id"), name=t["function"]["name"], arguments=t["function"].get("arguments", ""))
                                for t in (m.get("tool_calls") or [])]
                res["finish"] = ch.get("finish_reason")
                res["usage"] = j.get("usage") or {}
            else:
                for raw in r:
                    line = raw.decode("utf-8", "replace").strip()
                    if not line.startswith("data: ") or line == "data: [DONE]":
                        continue
                    j = json.loads(line[6:])
                    if j.get("usage"):
                        res["usage"] = j["usage"]
                    for ch in j.get("choices") or []:
                        d = ch.get("delta") or {}
                        if (d.get("content") or d.get("reasoning_content") or d.get("tool_calls")) and res["ttft"] < 0:
                            res["ttft"] = time.time() - t0
                        res["content"] += d.get("content") or ""
                        res["reasoning"] += d.get("reasoning_content") or ""
                        for tc in d.get("tool_calls") or []:
                            k = tc.get("index", 0)
                            while len(res["calls"]) <= k:
                                res["calls"].append(dict(id=None, name="", arguments=""))
                            fn = tc.get("function") or {}
                            res["calls"][k]["name"] += fn.get("name") or ""
                            res["calls"][k]["arguments"] += fn.get("arguments") or ""
                        if ch.get("finish_reason"):
                            res["finish"] = ch["finish_reason"]
    except Exception as e:  # noqa: BLE001 -- the cell reports it
        res["err"] = repr(e)[:200]
    res["ttft"] = round(res["ttft"], 3)
    return res


def view_md5(r):
    v = json.dumps([r["content"], r["reasoning"], [(c["name"], c["arguments"]) for c in r["calls"]], r["finish"]])
    return hashlib.md5(v.encode()).hexdigest()[:8]


def cached(r):
    u = r["usage"] or {}
    return (u.get("prompt_tokens_details") or {}).get("cached_tokens", u.get("cached_tokens"))


def jpost(path, body, timeout=900):
    req = urllib.request.Request(URL + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def attn_cached():
    try:
        with urllib.request.urlopen(URL + "/metrics", timeout=30) as r:
            for line in r.read().decode("utf-8", "replace").splitlines():
                if line.startswith("radiance:attn_cached_tokens_total"):
                    return float(line.split()[-1])
    except Exception:  # noqa: BLE001
        pass
    return -1.0


model = model_id()
rows = []
if MODE == "ids":   # P55b at the engine, no chat re-render: token ids end to end (as pp_e2e p55b), conversations B only
    for i, arm in enumerate(order):
        nonce = "# rpf cell ids conversation %d %s\n" % (i + 1, time.strftime("%H%M%S"))
        p1 = jpost("/tokenize", {"content": nonce + lines("Line", HEAD, i + 1) + "\nExplain every function above, one paragraph each.\n"})["tokens"]
        new = jpost("/tokenize", {"content": "\nNow name the three riskiest functions, one line each.\n"})["tokens"]
        reset()
        t0 = time.time()
        r1 = jpost("/completion", {"prompt": p1, "n_predict": T1TOK, "temperature": 0.0, "ignore_eos": True, "return_tokens": True})
        t1s = time.time() - t0
        follow = p1 + list(r1.get("tokens") or []) + new
        time.sleep(0.5)
        c0 = attn_cached()
        t0 = time.time()
        r2 = jpost("/completion", {"prompt": follow, "n_predict": MAXTOK, "temperature": 0.0, "ignore_eos": True, "return_tokens": True})
        t2s = time.time() - t0
        time.sleep(0.2)
        c1 = attn_cached()
        reset()
        t0 = time.time()
        r2c = jpost("/completion", {"prompt": follow, "n_predict": MAXTOK, "temperature": 0.0, "ignore_eos": True, "return_tokens": True})
        t2cs = time.time() - t0
        a, b = list(r2.get("tokens") or []), list(r2c.get("tokens") or [])
        first = next((k for k in range(min(len(a), len(b))) if a[k] != b[k]), -1 if len(a) == len(b) else min(len(a), len(b)))
        row = dict(conv=i + 1, arm=arm, mode="ids", t1_prompt=len(p1), reply_tokens=len(r1.get("tokens") or []), t1_s=round(t1s, 3),
                   follow_prompt=len(follow), t2_s=round(t2s, 3), t2c_s=round(t2cs, 3), t2_cached=(c1 - c0) if c0 >= 0 and c1 >= 0 else None,
                   reply_rows_adopted=(c1 - c0 - len(p1)) if c0 >= 0 and c1 >= 0 else None,
                   identity="IDENTICAL" if a and a == b else "DIFFERENT", first_differing_token=first,
                   t2_md5=hashlib.md5(json.dumps(a).encode()).hexdigest()[:8], t2c_md5=hashlib.md5(json.dumps(b).encode()).hexdigest()[:8])
        rows.append(row)
        print("RPFCELL " + json.dumps(row), flush=True)
    print("RPFCELL-SUM " + json.dumps(dict(conversations=len(rows), identical=sum(1 for r in rows if r["identity"] == "IDENTICAL"),
                                           adopted=[r["reply_rows_adopted"] for r in rows])), flush=True)
    json.dump(dict(rows=rows), open(os.path.join(out, "rpfcell.json"), "w"))
    sys.exit(0)
for i, arm in enumerate(order):
    nonce = "# rpf cell conversation %d (%s) %s\n" % (i + 1, arm, time.strftime("%H%M%S"))
    user = nonce + lines("Line", HEAD, i + 1) + ("\nCreate app/report.py with the write_file tool: a Python module of about 100 lines that parses the lines above "
                   "into records (tag, number, function, callee, step, return value, module) and prints a summary per module.")
    t1b = {"model": model, "messages": [{"role": "system", "content": SYS}, {"role": "user", "content": user}], "tools": TOOLS,
           "tool_choice": ({"type": "function", "function": {"name": "ping"}} if os.environ.get("RPF_PING") == "1" else os.environ.get("RPF_CHOICE", "required")),
           "parallel_tool_calls": False, "temperature": 0.0, "max_tokens": T1TOK, "reasoning_effort": "none", "stream": False}
    if MODE == "text":
        for k in ("tools", "tool_choice", "parallel_tool_calls"):
            t1b.pop(k, None)
        t1b["ignore_eos"] = True
        t1b["messages"][1]["content"] = nonce + lines("Line", HEAD, i + 1) + "\nExplain every function above in detail, one paragraph each."
    if arm == "A":
        t1b["rpf"] = True
    reset()
    t1 = post(t1b, False)
    row = dict(conv=i + 1, arm=arm, t1_status=t1["status"], t1_total_s=t1["ttft"], t1_finish=t1["finish"],
               t1_prompt=(t1["usage"] or {}).get("prompt_tokens"), t1_reply_tokens=(t1["usage"] or {}).get("completion_tokens"),
               t1_calls=[c["name"] for c in t1["calls"]], err=t1["err"])
    if MODE != "text" and (t1["finish"] != "tool_calls" or not t1["calls"]):
        row["skip"] = "no tool call"
        rows.append(row)
        print("RPFCELL " + json.dumps(row), flush=True)
        continue
    time.sleep(THINK)
    if MODE == "text":
        msgs = t1b["messages"] + [{"role": "assistant", "content": t1["content"]},
                                  {"role": "user", "content": "Now name the three riskiest functions, one line each."}]
        t2b = {"model": model, "messages": msgs, "temperature": 0.0, "max_tokens": MAXTOK, "reasoning_effort": "none",
               "stream": True, "stream_options": {"include_usage": True}}
        t2 = post(t2b, True)
        reset()
        t2c = post(t2b, True)
        same = t2["status"] == 200 and t2c["status"] == 200 and view_md5(t2) == view_md5(t2c)
        row.update(t2_ttft=t2["ttft"], t2_prompt=(t2["usage"] or {}).get("prompt_tokens"), t2_cached=cached(t2),
                   t2_tokens=(t2["usage"] or {}).get("completion_tokens"), t2c_ttft=t2c["ttft"], t2c_cached=cached(t2c),
                   t2_md5=view_md5(t2), t2c_md5=view_md5(t2c), identity="IDENTICAL" if same else "DIFFERENT",
                   reply_rows_adopted=(cached(t2) or 0) - (row["t1_prompt"] or 0), err=t1["err"] or t2["err"] or t2c["err"])
        json.dump(dict(row, t2_text=t2["content"], t2c_text=t2c["content"]), open(os.path.join(out, "conv%d-%s.json" % (i + 1, arm)), "w"))
        rows.append(row)
        print("RPFCELL " + json.dumps(row), flush=True)
        continue
    am = {"role": "assistant", "content": t1["content"],
          "tool_calls": [{"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}
                         for c in t1["calls"]]}
    if t1["reasoning"]:
        am["reasoning_content"] = t1["reasoning"]
    msgs = t1b["messages"] + [am] + [{"role": "tool", "tool_call_id": c["id"], "content": (lines("Out", RESULT, 50 + i) if RESULT > 0 else
                                                                                "ok: wrote %d bytes" % len(c["arguments"]))}
                                     for c in t1["calls"]]
    t2b = {"model": model, "messages": msgs, "tools": TOOLS, "tool_choice": "auto", "temperature": 0.0, "max_tokens": MAXTOK,
           "reasoning_effort": "none", "stream": True, "stream_options": {"include_usage": True}}
    t2 = post(t2b, True)
    reset()
    t2c = post(t2b, True)
    same = t2["status"] == 200 and t2c["status"] == 200 and view_md5(t2) == view_md5(t2c)
    row.update(t2_ttft=t2["ttft"], t2_prompt=(t2["usage"] or {}).get("prompt_tokens"), t2_cached=cached(t2),
               t2_tokens=(t2["usage"] or {}).get("completion_tokens"), t2_finish=t2["finish"], t2c_ttft=t2c["ttft"],
               t2c_cached=cached(t2c), t2_md5=view_md5(t2), t2c_md5=view_md5(t2c), identity="IDENTICAL" if same else "DIFFERENT",
               err=t1["err"] or t2["err"] or t2c["err"])
    json.dump(dict(row, t2_text=t2["content"], t2_calls=t2["calls"], t2c_text=t2c["content"], t2c_calls=t2c["calls"]),
              open(os.path.join(out, "conv%d-%s.json" % (i + 1, arm)), "w"))
    rows.append(row)
    print("RPFCELL " + json.dumps(row), flush=True)


def p50(arm, k):
    v = [r[k] for r in rows if r["arm"] == arm and isinstance(r.get(k), (int, float)) and r.get(k, -1) >= 0]
    return round(statistics.median(v), 3) if v else None


summ = dict(A_t2_ttft_p50=p50("A", "t2_ttft"), B_t2_ttft_p50=p50("B", "t2_ttft"), A_t2_cached_p50=p50("A", "t2_cached"),
            B_t2_cached_p50=p50("B", "t2_cached"), t2c_ttft_p50=p50("A", "t2c_ttft"),
            identical=sum(1 for r in rows if r.get("identity") == "IDENTICAL"), conversations=len(rows),
            skipped=sum(1 for r in rows if r.get("skip")))
if summ["A_t2_ttft_p50"] and summ["B_t2_ttft_p50"]:
    summ["A_vs_B_pct"] = round(100.0 * (summ["A_t2_ttft_p50"] / summ["B_t2_ttft_p50"] - 1), 1)
print("RPFCELL-SUM " + json.dumps(summ), flush=True)
json.dump(dict(rows=rows, summary=summ), open(os.path.join(out, "rpfcell.json"), "w"))
