#!/usr/bin/env python3
"""warmcell.py OUTDIR NAME HEAD_TOKENS NEW_TOKENS (tp8 loop P49, PREFILL round 41) -- ONE request of a warm-turn cell on the DS41 server
(:8090, DS41_URL): the shape of a Claude Code turn = a long head the prefix cache holds + NEW_TOKENS new rows after it.
NAME t1   = the head + the task (turn 1: cold after the caller's prefix-cache reset; its close publishes the head);
NAME t2   = the head + ~NEW_TOKENS tokens of new lines + the same task (turn 2: right after t1, a prefix hit on the head);
NAME t2c  = t2's prompt again after the caller's reset (the cold run of the same prompt: t2's reference text and its cold TTFT).
The head is deterministic code-review-like lines (~25 tokens a line), the new part other lines of the same kind, so t2 = t2c in text
is the prefix resume's exactness (engine_e2e a_prompt_resumed_from_the_prefix_cache_returns_what_a_cold_run_does on the real model).
64 tokens, greedy, thinking off, ignore_eos, streamed (TTFT = the first content chunk). WARM_COMPLETIONS=1: /v1/completions (a model
without a chat template: the host smoke). Writes OUTDIR/NAME.txt (+ .json), prints one 'WARMCELL {json}' line. Stdlib only."""
import hashlib, json, os, sys, time, urllib.request

URL = os.environ.get("DS41_URL", "http://127.0.0.1:8090")
out, name, head_tok, new_tok = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
os.makedirs(out, exist_ok=True)
COMPL = os.environ.get("WARM_COMPLETIONS") == "1"
MAXTOK = int(os.environ.get("WARM_MAXTOK", "64"))


def model_id():
    with urllib.request.urlopen(URL + "/v1/models", timeout=30) as r:
        return json.load(r)["data"][0]["id"]


def lines(tag, n_tok, seed):
    out_, n, k = [], 0, 0
    while n < n_tok:
        k += 1
        out_.append("%s %05d: function f%d_%d in module m%d calls g%d with the buffer of step %d and returns its status %d.\n"
                    % (tag, k, seed, k, (k * 7 + seed) % 97, (k * 13 + seed) % 89, k % 17, (k * 5) % 11))
        n += 25
    return "".join(out_)


HEAD = "# warm-turn head v1\n" + lines("Line", head_tok, 1)
NEW = lines("Added", new_tok, 2) if new_tok > 0 else ""
TASK = "\n\nList the five functions above whose module number is the largest, with one sentence each."
prompt = HEAD + (NEW if name in ("t2", "t2c") else "") + TASK
body = {"model": model_id(), "max_tokens": MAXTOK, "temperature": 0.0, "ignore_eos": True, "stream": True,
        "stream_options": {"include_usage": True}}
if COMPL:
    body["prompt"] = prompt
    path = "/v1/completions"
else:
    body.update(messages=[{"role": "user", "content": prompt}], reasoning_effort="none")
    path = "/v1/chat/completions"
req = urllib.request.Request(URL + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
t0 = time.time()
ttft, text, usage, status, err = None, "", {}, None, None
try:
    with urllib.request.urlopen(req, timeout=900) as r:
        status = r.status
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            j = json.loads(line[6:])
            if j.get("usage"):
                usage = j["usage"]
            for ch in j.get("choices") or []:
                piece = (ch.get("text") or "") if COMPL else ((ch.get("delta") or {}).get("content") or "")
                if piece:
                    if ttft is None:
                        ttft = time.time() - t0
                    text += piece
except Exception as e:  # noqa: BLE001 -- the cell reports it
    err = repr(e)[:200]
f = os.path.join(out, name + ".txt")
open(f, "w").write(text)
det = usage.get("prompt_tokens_details") or {}
info = dict(name=name, head_tokens=head_tok, new_tokens=new_tok, status=status, ttft=round(ttft or -1, 3),
            prompt_tokens=usage.get("prompt_tokens"), cached=det.get("cached_tokens", usage.get("cached_tokens")),
            tokens=usage.get("completion_tokens"), md5=hashlib.md5(text.encode()).hexdigest()[:8], err=err,
            sent=round(t0, 3), done=round(time.time(), 3))
json.dump(info, open(f + ".json", "w"))
print("WARMCELL " + json.dumps(info))
