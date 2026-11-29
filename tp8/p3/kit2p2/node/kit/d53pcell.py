#!/usr/bin/env python3
"""d53pcell.py (tp8 loop D53, DECODE round 68: the card cell that FORCES preemption by recompute) -- stdlib only.

Why: START E (lq233d-d53e) read 0 preemptions at a 453,967-token pool: loadid32 holds ~80k tokens at once (32 mb streams of
~1k + 512, one ~31k prefill, one probe), so the pool never runs out; a prompt that does not fit is queued, never preempts.
Preemption by recompute needs the RUNNING set to outgrow the pool: N greedy sequences whose prompts fit together (FILL of the
pool) and whose outputs (ignore_eos) take the set past it (OVER of the pool). The texts are compared with the same requests
run at a concurrency that never fills the pool (rule B: deterministic + batch invariant vs this start's own reference).

  d53pcell.py OUT plan        reads the pool (radiance:kv_cache_max_tokens on /metrics), sizes N / P / G / R, builds N distinct
                              deterministic prompts of ~P tokens (POST /tokenize), writes OUT/plan.json + OUT/prompts.jsonl
  d53pcell.py OUT run ref     the N requests through R workers (R x (P + G) <= REFFILL of the pool: no preemption expected)
  d53pcell.py OUT run press   all N at once, 10 ms apart in index order (the latest arrivals are the first victims)
  d53pcell.py OUT cmp A B     per request: text + completion tokens + finish; prints 'D53PCMP ...'
Env: DS41_URL (default http://127.0.0.1:8090); D53_N (default 32 = the kit's MAXSEQS), D53_FILL (0.90), D53_OVER (1.20),
D53_REFFILL (0.80), D53_P / D53_G / D53_R (override the sizing), D53_MML (default 524288: P + G stays under it).
Each request: POST /v1/completions, temperature 0, ignore_eos, max_tokens G (greedyset.py's endpoint). Each run prints one
'D53P {json}' line: wall, preemptions (vllm:num_preemptions_total delta), forced (radiance:preempt_forced_total delta), KV usage
max (vllm:kv_cache_usage_perc sampled every 0.5 s), waiting / running max, HTTP errors, per request md5 / tokens / finish.
"""
import hashlib, json, math, os, re, sys, threading, time, urllib.request

URL = os.environ.get("DS41_URL", "http://127.0.0.1:8090").rstrip("/")


def http(path, body=None, timeout=60):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(URL + path, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, r.read()


def metrics():
    txt = http("/metrics", timeout=30)[1].decode()
    d = {}
    for line in txt.splitlines():
        m = re.match(r"^([a-zA-Z_:]+)(\{[^}]*\})? ([0-9.eE+-]+)$", line)
        if m and "bucket" not in m.group(1):
            d[m.group(1)] = d.get(m.group(1), 0.0) + float(m.group(3))
    return d


def model_id():
    return json.loads(http("/v1/models", timeout=30)[1])["data"][0]["id"]


def ntok(text):
    t = json.loads(http("/tokenize", {"content": text}, timeout=120)[1]).get("tokens")
    return len(t) if isinstance(t, list) else None


def lines_for(i, k0, k1):
    return "".join("Item %02d-%05d: when stage %d of batch %d fails, read /srv/d53/%02d/%05d.log, quote its first error line "
                   "and name the file it points at.\n" % (i, k, (k * 7 + i) % 97, (k * 13 + 3 * i) % 89, i, k) for k in range(k0, k1))


def head(i, n):
    return "# d53 preemption cell v1 -- request %02d of %d\n" % (i, n)


def plan(out):
    m = metrics()
    pool = int(m.get("radiance:kv_cache_max_tokens", 0))
    if pool <= 0:
        sys.exit("no radiance:kv_cache_max_tokens on %s/metrics" % URL)
    n = int(os.environ.get("D53_N", 32))
    fill, over = float(os.environ.get("D53_FILL", 0.90)), float(os.environ.get("D53_OVER", 1.20))
    reffill, mml = float(os.environ.get("D53_REFFILL", 0.80)), int(os.environ.get("D53_MML", 524288))
    p = int(os.environ.get("D53_P", 0)) or int(fill * pool / n)
    g = int(os.environ.get("D53_G", 0)) or max(16, int((over - fill) * pool / n))
    if p + g > mml - 64:
        sys.exit("P %d + G %d does not fit D53_MML %d: lower D53_N's pool share or raise D53_N" % (p, g, mml))
    r = int(os.environ.get("D53_R", 0)) or max(1, min(n, int(reffill * pool / (p + g))))
    per = ntok(head(0, n) + lines_for(0, 0, 40))
    per_line = max(1e-3, (per - ntok(head(0, n))) / 40.0) if per else 25.0
    prompts, sizes = [], []
    for i in range(n):
        k = max(1, int((p - 8) / per_line))
        for _ in range(8):   # to [0.97 p, p] tokens by the tokenizer's own count (POST /tokenize = the request's prompt_tokens)
            text = head(i, n) + lines_for(i, 0, k)
            t = ntok(text)
            if t is None or 0.97 * p <= t <= p:
                break
            per_line = max(1e-3, t / float(k))
            k = max(1, k - int(math.ceil((t - p) / per_line)) - 1) if t > p else k + max(1, int((p - t) / per_line))
        prompts.append(text)
        sizes.append(t)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "prompts.jsonl"), "w") as f:
        for i, text in enumerate(prompts):
            f.write(json.dumps({"i": i, "prompt": text}) + "\n")
    pl = dict(url=URL, pool=pool, n=n, p=p, g=g, r=r, fill=fill, over=over, prompt_tokens=sizes,
              set_tokens=sum(s or p for s in sizes) + n * g, set_over_pool=round((sum(s or p for s in sizes) + n * g) / pool, 3),
              ref_tokens=r * (p + g), ref_over_pool=round(r * (p + g) / pool, 3))
    json.dump(pl, open(os.path.join(out, "plan.json"), "w"))
    print("D53PLAN " + json.dumps({k: v for k, v in pl.items() if k != "prompt_tokens"} |
                                  dict(prompt_min=min(sizes), prompt_max=max(sizes))), flush=True)


def ask(model, text, g):
    body = {"model": model, "prompt": text, "max_tokens": g, "temperature": 0.0, "ignore_eos": True, "stream": False}
    t0 = time.time()
    try:
        st, raw = http("/v1/completions", body, timeout=3600)
        j = json.loads(raw)
        ch = (j.get("choices") or [{}])[0]
        u = j.get("usage") or {}
        return dict(status=st, text=ch.get("text") or "", finish=ch.get("finish_reason"), tokens=u.get("completion_tokens"),
                    prompt_tokens=u.get("prompt_tokens"), err=None, s=round(time.time() - t0, 2))
    except urllib.error.HTTPError as e:
        return dict(status=e.code, text="", finish=None, tokens=None, prompt_tokens=None, err=e.read()[:300].decode("utf-8", "replace"),
                    s=round(time.time() - t0, 2))
    except Exception as e:  # noqa: BLE001 -- the cell reports it
        return dict(status=None, text="", finish=None, tokens=None, prompt_tokens=None, err=repr(e)[:300], s=round(time.time() - t0, 2))


def run(out, phase):
    pl = json.load(open(os.path.join(out, "plan.json")))
    prompts = [json.loads(x)["prompt"] for x in open(os.path.join(out, "prompts.jsonl"))]
    model = model_id()
    n, g = pl["n"], pl["g"]
    conc = pl["r"] if phase.startswith("ref") else n
    d = os.path.join(out, phase)
    os.makedirs(d, exist_ok=True)
    res, todo, lock, stop = [None] * n, list(range(n)), threading.Lock(), threading.Event()
    smp = dict(kv_max=0.0, wait_max=0, run_max=0, first_pre_s=None)
    m0 = metrics()
    w0 = time.time()

    def sampler():
        while not stop.is_set():
            try:
                m = metrics()
                smp["kv_max"] = max(smp["kv_max"], m.get("vllm:kv_cache_usage_perc", 0.0))
                smp["wait_max"] = max(smp["wait_max"], int(m.get("vllm:num_requests_waiting", 0)))
                smp["run_max"] = max(smp["run_max"], int(m.get("vllm:num_requests_running", 0)))
                if smp["first_pre_s"] is None and m.get("vllm:num_preemptions_total", 0) > m0.get("vllm:num_preemptions_total", 0):
                    smp["first_pre_s"] = round(time.time() - w0, 1)
            except Exception:  # noqa: BLE001
                pass
            stop.wait(0.5)

    def worker():
        while True:
            with lock:
                if not todo:
                    return
                i = todo.pop(0)
            r = ask(model, prompts[i], g)
            r["i"] = i
            res[i] = r
            with open(os.path.join(d, "r%02d.txt" % i), "w") as f:
                f.write(r["text"])
            json.dump({k: v for k, v in r.items() if k != "text"} | {"md5": hashlib.md5(r["text"].encode()).hexdigest()[:8]},
                      open(os.path.join(d, "r%02d.json" % i), "w"))

    ts = threading.Thread(target=sampler, daemon=True)
    ts.start()
    th = []
    for _ in range(conc):
        t = threading.Thread(target=worker)
        t.start()
        th.append(t)
        time.sleep(0.010)
    for t in th:
        t.join()
    stop.set()
    ts.join(5)
    m1 = metrics()
    dm = lambda k: int(m1.get(k, 0) - m0.get(k, 0))  # noqa: E731
    bad = [r["i"] for r in res if r is None or r["status"] != 200 or r["err"]]
    s = dict(phase=phase, conc=conc, n=n, g=g, pool=pl["pool"], wall_s=round(time.time() - w0, 1),
             preemptions=dm("vllm:num_preemptions_total"), forced=dm("radiance:preempt_forced_total"),
             first_preemption_s=smp["first_pre_s"], kv_usage_max=round(smp["kv_max"], 3), waiting_max=smp["wait_max"],
             running_max=smp["run_max"], errors=len(bad), error_ids=bad[:8],
             first_error=next((r["err"] for r in res if r and r["err"]), None),
             not_full=[r["i"] for r in res if r and r["status"] == 200 and r["tokens"] != g],
             gen_tokens=dm("vllm:generation_tokens_total"), prompt_tokens=dm("vllm:prompt_tokens_total"),
             md5=[hashlib.md5(r["text"].encode()).hexdigest()[:8] if r else None for r in res])
    print("D53P " + json.dumps(s), flush=True)
    json.dump(s, open(os.path.join(d, "summary.json"), "w"))


def cmp(a, b):
    ids = sorted(int(f[1:3]) for f in os.listdir(a) if re.match(r"^r\d\d\.json$", f))
    diff, missing = [], []
    for i in ids:
        fa, fb = os.path.join(a, "r%02d" % i), os.path.join(b, "r%02d" % i)
        if not os.path.exists(fb + ".json"):
            missing.append(i)
            continue
        ja, jb = json.load(open(fa + ".json")), json.load(open(fb + ".json"))
        ta, tb = open(fa + ".txt").read(), open(fb + ".txt").read()
        if ja.get("status") != 200 or jb.get("status") != 200:
            diff.append("r%02d HTTP %s / %s" % (i, ja.get("status"), jb.get("status")))
        elif ta != tb or ja.get("tokens") != jb.get("tokens") or ja.get("finish") != jb.get("finish"):
            c = next((k for k, (x, y) in enumerate(zip(ta, tb)) if x != y), min(len(ta), len(tb)))
            diff.append("r%02d char %d of %d / %d (tokens %s / %s)" % (i, c, len(ta), len(tb), ja.get("tokens"), jb.get("tokens")))
    ok = bool(ids) and not diff and not missing
    print("D53PCMP %s vs %s: %s" % (os.path.basename(b.rstrip("/")), os.path.basename(a.rstrip("/")),
          ("IDENTICAL %d / %d" % (len(ids), len(ids))) if ok else
          ("%d of %d differ%s: %s" % (len(diff), len(ids), (", missing %s" % missing) if missing else "", "; ".join(diff[:8])))),
          flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    o, what = sys.argv[1], sys.argv[2]
    if what == "plan":
        plan(o)
    elif what == "run":
        run(o, sys.argv[3])
    elif what == "cmp":
        sys.exit(cmp(os.path.join(o, sys.argv[3]), os.path.join(o, sys.argv[4])))
    else:
        sys.exit(__doc__)
