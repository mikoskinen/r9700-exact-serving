#!/usr/bin/env python3
# killload.py URL N SECONDS OUT (tp8 S4 hardware, s4hw-run.sh's kill test): N streaming greedy completions at once, each
# long enough to outlast SECONDS; one JSON line a request to OUT: start / first chunk / last chunk / end (epoch s), the HTTP
# status, the chunks read, how it ended (done / http error / connection error / incomplete stream). Standard library only.
import http.client, json, sys, threading, time, urllib.parse

url, n, secs, out = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
u = urllib.parse.urlparse(url)
rows = [None] * n


def one(i):
    r = dict(i=i, start=time.time(), first=None, last=None, end=None, status=None, chunks=0, how=None, tail="")
    try:
        c = http.client.HTTPConnection(u.hostname, u.port, timeout=secs + 120)
        body = json.dumps(dict(model="deepseek-v4.1-flash", temperature=0, max_tokens=4000, stream=True, ignore_eos=True,
                               reasoning_effort="none",
                               messages=[dict(role="user", content="Write a long story about a lighthouse keeper, part %d." % i)]))
        c.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
        resp = c.getresponse()
        r["status"] = resp.status
        while True:
            line = resp.readline()
            if not line:
                r["how"] = r["how"] or "stream ended"
                break
            s = line.decode(errors="replace").strip()
            if not s:
                continue
            if s.startswith("data:"):
                d = s[5:].strip()
                if d == "[DONE]":
                    r["how"] = "done"
                    break
                r["chunks"] += 1
                r["last"] = time.time()
                if r["first"] is None:
                    r["first"] = r["last"]
                if '"error"' in d:
                    r["how"] = "error chunk"
                    r["tail"] = d[:300]
            else:
                r["tail"] = s[:300]
    except Exception as e:
        r["how"] = "%s: %s" % (type(e).__name__, str(e)[:200])
    r["end"] = time.time()
    rows[i] = r


ts = [threading.Thread(target=one, args=(i,)) for i in range(n)]
for t in ts:
    t.start()
    time.sleep(0.2)
for t in ts:
    t.join(secs + 180)
with open(out, "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
print("KILLLOAD %d requests: %s" % (n, json.dumps([[r["status"], r["chunks"], r["how"]] for r in rows if r])))
