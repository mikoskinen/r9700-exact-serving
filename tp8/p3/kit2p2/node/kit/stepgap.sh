#!/bin/bash
# stepgap.sh TAG [JSON]: optionally POST JSON to fn4, then one 160-token request; print the median gap between the server's single-sequence decode step lines and the request's tok/s
URL=http://127.0.0.1:8090
if [ -n "${2:-}" ]; then
  code=$(curl -s -m 30 -o /tmp/stepgap-set.json -w '%{http_code}' -X POST -H 'Content-Type: application/json' -d "$2" $URL/admin/fn4)
  [ "$code" = 200 ] || { echo "$1: POST $2 -> HTTP $code $(head -c 300 /tmp/stepgap-set.json)"; exit 1; }
  for i in 1 2 3; do curl -s -m 30 -o /dev/null $URL/v1/completions -H 'Content-Type: application/json' -d '{"model": "deepseek-v4.1-flash", "prompt": "Hi", "max_tokens": 2, "temperature": 0}'; done
fi
t0=$(date -u +%Y-%m-%dT%H:%M:%S.%N)
s=$(date +%s.%N)
curl -s -m 120 -o /tmp/stepgap-out.json $URL/v1/completions -H 'Content-Type: application/json' -d '{"model": "deepseek-v4.1-flash", "prompt": "Write a long story about a lighthouse keeper.", "max_tokens": 160, "temperature": 0}'
e=$(date +%s.%N)
docker logs -t --since "$t0" deepseek 2>&1 | grep -E "Z I step [0-9]+ decode n_seq=1 " | python3 -c '
import sys, datetime, statistics
ts=[datetime.datetime.strptime(l[:26], "%Y-%m-%dT%H:%M:%S.%f").timestamp() for l in sys.stdin]
g=[ (b-a)*1000 for a,b in zip(ts, ts[1:])]
print("steps %d, gap p50 %.1f ms" % (len(ts), statistics.median(g) if g else -1), end="")'
python3 -c 'import json,sys; d=json.load(open("/tmp/stepgap-out.json")); n=d["usage"]["completion_tokens"]; print(", %d tokens in %.2f s = %.1f tok/s" % (n, float(sys.argv[2])-float(sys.argv[1]), n/(float(sys.argv[2])-float(sys.argv[1]))))' $s $e
