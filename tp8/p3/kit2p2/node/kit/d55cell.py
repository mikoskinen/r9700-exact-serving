#!/usr/bin/env python3
"""d55cell.py OUTDIR MODE [HEAD_TOKENS] (tp8 loop D55, DECODE round 40) -- siblings over one long head on the DS41 server (:8090, DS41_URL).
Four chat requests share a synthetic head of ~HEAD_TOKENS tokens (default 15000: numbered rule lines, ~25 tokens each, deterministic)
and differ in a short task after it. A asks for 400 tokens, B / C / D for 64; greedy, thinking off, ignore_eos.
MODE burst: A first (streamed); as soon as A's first content chunk arrives (its prompt is computed) B, C and D are sent at once.
     Today (RADIANCE_SCHED_PUB_PROMPT unset) A's blocks reach the prefix cache only at A's close, so B / C / D compute the head
     again (cached ~0, TTFT ~ a cold head each); with RADIANCE_SCHED_PUB_PROMPT=1 (start env) they hit A's head (cached ~HEAD).
MODE together (D55b): A, B, C, D at once, 10 ms apart -- every lane admits its own unless RADIANCE_SCHED_PUB_HOLD_MS holds
     a sibling for the head a running prompt is computing (with RADIANCE_SCHED_PUB_PROMPT=2 it is published chunk by chunk).
MODE alone: A, B, C, D one after another, the caller resetting the prefix cache before each (d55run.sh does): the reference texts.
MODE long (tp8 loop D57): L = the head + ~2 x HEAD_TOKENS more lines of its own + A's task, then B, C, D at once 0.3 s later (L
     still in its prefill, its rest longer than a sibling's whole prompt) -- with fn4 sched_srf 2 + the D55b hold the rule chose the
     held sibling before D57 and nothing ran until the hold's bound; L's reference = MODE alone with name L.
Writes OUTDIR/<name>.txt (+ .json) and prints one 'D55CELL {json}' line: per request TTFT (client, s), prompt / cached tokens, md5.
Texts: burst vs alone must be IDENTICAL (a prefix hit is exact). Stdlib only."""
import hashlib, json, os, sys, threading, time, urllib.request

URL = os.environ.get("DS41_URL", "http://127.0.0.1:8090")
out, mode = sys.argv[1], sys.argv[2]
head_tok = int(sys.argv[3]) if len(sys.argv) > 3 else 15000
os.makedirs(out, exist_ok=True)


def model_id():
    with urllib.request.urlopen(URL + "/v1/models", timeout=30) as r:
        return json.load(r)["data"][0]["id"]


MODEL = model_id()
COMPL = os.environ.get("D55_COMPLETIONS") == "1"
lines, n = [], 0
while n < head_tok:
    k = len(lines) + 1
    lines.append("Rule %05d: when build step %d of stage %d fails, open /var/log/build/%05d.log, quote its first error line, "
                 "and name the file it points at.\n" % (k, (k * 7) % 97, k % 13, k))
    n += 25
HEAD = "# d55 shared head v1\n" + "".join(lines)
EXTRA = "".join("Note %05d: stage %d of build step %d writes /var/cache/build/%05d.bin; keep it for audit %d.\n"
                % (k, k % 11, (k * 5) % 89, k, k % 7) for k in range(1, 2 * head_tok // 25 + 1))   # tp8 loop D57: L's own part
TASKS = {"L": ("Summarise the notes in ten numbered points.", 64), "A": ("Summarise the rules in ten numbered points.", 400), "B": ("Which rule mentions stage 7 first? Answer briefly.", 64),
         "C": ("Write a shell function that applies rule 00042.", 64), "D": ("List three rules whose build step is 13.", 64)}


def ask(name, started=None):
    task, mx = TASKS[name]
    if name == "L":   # tp8 loop D57: the long prompt over the same head
        task = EXTRA + "\n" + task
    body = {"model": MODEL, "max_tokens": mx, "temperature": 0.0, "ignore_eos": True, "stream": True, "stream_options": {"include_usage": True}}
    if COMPL:   # D55_COMPLETIONS=1: /v1/completions (a model without a chat template: the host smoke test)
        body["prompt"] = HEAD + "\n\n" + task
        path = "/v1/completions"
    else:
        body.update(messages=[{"role": "user", "content": HEAD + "\n\n" + task}], reasoning_effort="none")
        path = "/v1/chat/completions"
    if os.environ.get("D55_MAXTOK"):
        body["max_tokens"] = min(mx, int(os.environ["D55_MAXTOK"]))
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
                    piece = ((ch.get("delta") or {}).get("content") or "") if not COMPL else (ch.get("text") or "")
                    if piece:
                        if ttft is None:
                            ttft = time.time() - t0
                            if started:
                                started.set()
                        text += piece
    except Exception as e:  # noqa: BLE001 -- the cell reports it
        err = repr(e)[:200]
    if started:
        started.set()
    f = os.path.join(out, name + ".txt")
    open(f, "w").write(text)
    det = usage.get("prompt_tokens_details") or {}
    info = dict(name=name, status=status, ttft=round(ttft or -1, 3), prompt_tokens=usage.get("prompt_tokens"),
                cached=det.get("cached_tokens", usage.get("cached_tokens")), tokens=usage.get("completion_tokens"),
                md5=hashlib.md5(text.encode()).hexdigest()[:8], err=err, sent=round(t0, 3), done=round(time.time(), 3))
    json.dump(info, open(f + ".json", "w"))
    return info


res = {}
w0 = time.time()
if mode == "alone":
    name = sys.argv[4] if len(sys.argv) > 4 else None   # d55run.sh calls one request at a time (a reset in between)
    for k in ([name] if name else "ABCD"):
        res[k] = ask(k)
elif mode == "together":   # tp8 loop D55b: all four at once, 10 ms apart (siblings that arrive at the same moment)
    th = []
    for k in "ABCD":
        x = threading.Thread(target=lambda k=k: res.__setitem__(k, ask(k)))
        x.start()
        th.append(x)
        time.sleep(0.010)
    for x in th:
        x.join()
elif mode == "long":   # tp8 loop D57: L first, B / C / D at once 0.3 s later (L still computing past the head)
    tl = threading.Thread(target=lambda: res.__setitem__("L", ask("L")))
    tl.start()
    time.sleep(0.3)
    th = [threading.Thread(target=lambda k=k: res.__setitem__(k, ask(k))) for k in "BCD"]
    for x in th:
        x.start()
    for x in th + [tl]:
        x.join()
else:
    ev = threading.Event()
    ta = threading.Thread(target=lambda: res.__setitem__("A", ask("A", ev)))
    ta.start()
    ev.wait(900)
    th = [threading.Thread(target=lambda k=k: res.__setitem__(k, ask(k))) for k in "BCD"]
    for x in th:
        x.start()
    for x in th + [ta]:
        x.join()
s = dict(mode=mode, head_tokens=head_tok, wall=round(time.time() - w0, 3), ok=all(r.get("status") == 200 and not r.get("err")
         for r in res.values()), requests=[res[k] for k in "LABCD" if k in res])
print("D55CELL " + json.dumps(s))
