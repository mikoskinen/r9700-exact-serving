#!/usr/bin/env python3
"""warmload.py OUTDIR MODE [ARGS] (tp8 loop P67, PREFILL round 74) -- Claude Code follow-up turns as a LOAD beside a decode cell (lever RBG's
own quantity: QUEUE P67 / READY 'PREFILL track' 23.11.). Sessions k = 0 .. K-1 each own a deterministic head (HEADS tokens, ~25 a line);
turn j of session k = its head + the new parts 1 .. j (NEWS tokens each, cycled) + the task, so every turn after the first is a prefix hit
on the session's previous turn (the cache's tail snapshot = a snapshot restore at the hit) plus ~one part of new rows: the shape of an
agent turn (tool output appended). 64 tokens, greedy, thinking off, ignore_eos, streamed; stdlib only; DS41_URL (default :8090).
  prime            turn 0 of every session, one after the other (cold heads: run it BEFORE the decode cell, on an idle server)
  load DUR [W]     W (default 2) threads, each cycling over its sessions' next turns back to back for DUR s (the decode cell runs meanwhile)
  cold N           after the caller's reset: the first N recorded load turns again, cold -> their text vs the warm turn's (t2 = t2c)
Writes OUTDIR/turns.jsonl (one line a request: mode, session, turn, sent, ttft, prompt / cached tokens, md5, status) and prints one
'WARMLOAD {json}' summary line. Env: WL_HEADS (default "16000,24000,32000,48000"), WL_NEWS ("1024,2048,512,3072"), WL_TAG (a run label).
WL_REPLY=1: the agent shape WITH the replies -- turn j sends the session's turns 0 .. j as alternating user / assistant messages (each earlier
turn's own reply text, recorded in turns.jsonl), so the cache's hit runs past the previous prompt's tail snapshot into its reply (under BEST's
PSK-CR a hit with no snapshot at its grid point is a CONE REPLAY: the lanes line counts it 'for a cone replay'); without it each turn is the
previous prompt + one new part (a hit at the previous prompt's tail snapshot: a snapshot RESTORE)."""
import hashlib, json, os, sys, threading, time, urllib.request

URL = os.environ.get("DS41_URL", "http://127.0.0.1:8090")
OUT, MODE = sys.argv[1], sys.argv[2]
HEADS = [int(x) for x in os.environ.get("WL_HEADS", "16000,24000,32000,48000").split(",") if x]
NEWS = [int(x) for x in os.environ.get("WL_NEWS", "1024,2048,512,3072").split(",") if x]
TAG = os.environ.get("WL_TAG", "")
MAXTOK = 64
os.makedirs(OUT, exist_ok=True)
LOCK = threading.Lock()


def model_id():
    with urllib.request.urlopen(URL + "/v1/models", timeout=30) as r:
        return json.load(r)["data"][0]["id"]


MODEL = model_id()


def lines(tag, n_tok, seed):
    out_, n, k = [], 0, 0
    while n < n_tok:
        k += 1
        out_.append("%s %05d: function f%d_%d in module m%d calls g%d with the buffer of step %d and returns its status %d.\n"
                    % (tag, k, seed, k, (k * 7 + seed) % 97, (k * 13 + seed) % 89, k % 17, (k * 5) % 11))
        n += 25
    return "".join(out_)


TASK = "\n\nList the five functions above whose module number is the largest, with one sentence each."
REPLY = os.environ.get("WL_REPLY") == "1"
REPLIES = {}   # WL_REPLY: (session, turn) -> its reply text, as recorded


def part(k, i):
    return "## tool output %d\n" % i + lines("Out%d" % i, NEWS[(k + i) % len(NEWS)], 1000 * (k + 1) + i)


def prompt_of(k, j):
    head = "# agent session %d\n" % k + lines("Line", HEADS[k], 100 + k)
    return head + "".join(part(k, i) for i in range(1, j + 1)) + TASK


def messages_of(k, j):
    if not REPLY:
        return [{"role": "user", "content": prompt_of(k, j)}]
    m = [{"role": "user", "content": "# agent session %d\n" % k + lines("Line", HEADS[k], 100 + k) + TASK}]
    for i in range(1, j + 1):
        m.append({"role": "assistant", "content": REPLIES[(k, i - 1)]})
        m.append({"role": "user", "content": part(k, i) + TASK})
    return m


def send(mode, k, j):
    body = {"model": MODEL, "max_tokens": MAXTOK, "temperature": 0.0, "ignore_eos": True, "stream": True,
            "stream_options": {"include_usage": True}, "messages": messages_of(k, j),
            "reasoning_effort": "none"}
    req = urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.time()
    ttft, text, usage, status, err = None, "", {}, None, None
    try:
        with urllib.request.urlopen(req, timeout=900) as r:
            status = r.status
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                d = json.loads(line[6:])
                if d.get("usage"):
                    usage = d["usage"]
                for ch in d.get("choices") or []:
                    piece = (ch.get("delta") or {}).get("content") or ""
                    if piece:
                        if ttft is None:
                            ttft = time.time() - t0
                        text += piece
    except Exception as e:  # noqa: BLE001 -- recorded
        err = repr(e)[:200]
    det = usage.get("prompt_tokens_details") or {}
    rec = dict(mode=mode, tag=TAG, session=k, turn=j, sent=round(t0, 3), done=round(time.time(), 3), ttft=round(ttft or -1, 3),
               prompt_tokens=usage.get("prompt_tokens"), cached=det.get("cached_tokens", usage.get("cached_tokens")),
               tokens=usage.get("completion_tokens"), md5=hashlib.md5(text.encode()).hexdigest()[:8], status=status, err=err,
               reply=REPLY)
    if REPLY:
        rec["text"] = text
        if mode != "cold":
            REPLIES[(k, j)] = text
    with LOCK:
        with open(os.path.join(OUT, "turns.jsonl"), "a") as f:
            f.write(json.dumps(rec) + "\n")
    return rec


def summary(recs):
    ok = [r for r in recs if r["status"] == 200 and r["ttft"] >= 0]
    t = sorted(r["ttft"] for r in ok)
    new = [(r["prompt_tokens"] or 0) - (r["cached"] or 0) for r in ok]
    return dict(mode=MODE, tag=TAG, requests=len(recs), ok=len(ok), ttft_mean=round(sum(t) / len(t), 3) if t else -1,
                ttft_p50=t[len(t) // 2] if t else -1, ttft_max=t[-1] if t else -1,
                new_rows_mean=round(sum(new) / len(new), 1) if new else -1,
                cached_mean=round(sum((r["cached"] or 0) for r in ok) / len(ok), 1) if ok else -1)


recs = []
if REPLY and MODE in ("load", "cold") and os.path.exists(os.path.join(OUT, "turns.jsonl")):   # the earlier turns' replies (prime / load)
    for line in open(os.path.join(OUT, "turns.jsonl")):
        r = json.loads(line)
        if r["mode"] in ("prime", "load"):
            REPLIES.setdefault((r["session"], r["turn"]), r.get("text", ""))
if MODE == "prime":
    for k in range(len(HEADS)):
        recs.append(send("prime", k, 0))
elif MODE == "load":
    dur = float(sys.argv[3])
    w = int(sys.argv[4]) if len(sys.argv) > 4 else 2
    stop = time.time() + dur

    def worker(i):
        mine = [k for k in range(len(HEADS)) if k % w == i]
        nxt = {k: 1 for k in mine}
        q = 0
        while time.time() < stop and mine:
            k = mine[q % len(mine)]
            q += 1
            recs.append(send("load", k, nxt[k]))
            nxt[k] += 1

    th = [threading.Thread(target=worker, args=(i,)) for i in range(w)]
    for x in th:
        x.start()
    for x in th:
        x.join()
elif MODE == "cold":
    n = int(sys.argv[3])
    seen = []
    for line in open(os.path.join(OUT, "turns.jsonl")):
        r = json.loads(line)
        if r["mode"] == "load" and r["status"] == 200 and (r["session"], r["turn"]) not in [(a["session"], a["turn"]) for a in seen]:
            seen.append(r)
    same = 0
    for r in seen[:n]:
        c = send("cold", r["session"], r["turn"])
        recs.append(c)
        same += c["md5"] == r["md5"]
    s = summary(recs)
    s.update(identical=same, compared=len(recs))
    print("WARMLOAD " + json.dumps(s))
    sys.exit(0)
else:
    sys.exit("MODE prime | load DUR [W] | cold N")
print("WARMLOAD " + json.dumps(summary(recs)))
