#!/usr/bin/env python3
"""f13p.py (18.11.2026, tp8 loop TEST side, FINDINGS F13 bench) -- the P process's prompt loop.

Distinct ~CTX-token prompts (ncone.py's builder: a nonce first, mb.text, one of mb.TASKS) sent ONE AT A TIME, back to back
(no pause, no /stats between), each answered with ONE token (max_tokens 1), until --dur seconds have passed or the STOP file
exists. One line a prompt to --out: {j, t0, t_end, t_resp, prompt}. Prints "F13P {summary}" over all prompts; f13sum.py
re-reads the lines over D's window.

  f13p.py --mb ~/gpu/ds41/mb.py --url http://127.0.0.1:8091 --ctx 1000 --dur 60 [--stop FILE] --out REQS.jsonl
"""
import argparse, importlib.util, json, os, statistics, sys, time, urllib.request

sys.dont_write_bytecode = True


def load(path):
    spec = importlib.util.spec_from_file_location("mb", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mb", required=True)
    ap.add_argument("--url", default="http://127.0.0.1:8091")
    ap.add_argument("--ctx", type=int, default=1000)
    ap.add_argument("--k0", type=int, default=700)
    ap.add_argument("--dur", type=float, default=60.0)
    ap.add_argument("--stop", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    mb = load(a.mb)
    mb.URL = a.url
    with urllib.request.urlopen(a.url + "/v1/models", timeout=60) as r:
        mb.MODEL = json.load(r)["data"][0]["id"]
    t_start = time.time(); recs = []; j = 0
    with open(a.out, "a") as fo:
        while time.time() - t_start < a.dur and not (a.stop and os.path.exists(a.stop)):
            i, k = j % 8, a.k0 + j // 8
            q = f"# req {time.time_ns()} {i}\n" + mb.text(int(a.ctx * 3.9), i * 11 + k) + "\n\n" + mb.TASKS[(i + k) % len(mb.TASKS)]
            try:
                r = mb.stream([{"role": "user", "content": q}], 1, extra={"temperature": 0.0})
                te = time.time()
                d = dict(j=j, t0=r["t0"], t_end=te, t_resp=te - r["t0"], prompt=r["prompt"], cached=r["cached"], err=None)
            except Exception as e:
                d = dict(j=j, t0=None, t_end=time.time(), t_resp=None, prompt=None, cached=None, err=str(e)[:200])
            recs.append(d); fo.write(json.dumps(d) + "\n"); fo.flush(); j += 1
    ok = [r for r in recs if not r["err"]]
    wall = time.time() - t_start
    tr = [r["t_resp"] for r in ok]
    tps = [r["prompt"] / r["t_resp"] for r in ok if r["prompt"] and r["t_resp"]]
    print("F13P " + json.dumps(dict(n=len(recs), errors=len(recs) - len(ok), wall=round(wall, 2),
                                    prompt_p50=statistics.median([r["prompt"] or 0 for r in ok]) if ok else None,
                                    t_resp_p50=round(statistics.median(tr), 4) if tr else None,
                                    tps_p50=round(statistics.median(tps), 1) if tps else None,
                                    rows_per_wall_s=round(sum(r["prompt"] or 0 for r in ok) / wall, 1) if ok else None,
                                    busy=round(sum(tr) / wall, 3) if tr else None)), flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
