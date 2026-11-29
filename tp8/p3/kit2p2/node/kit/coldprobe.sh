#!/bin/bash
# coldprobe.sh RUN LABEL JSON [DEPTH] [N] (TEST round 4, 26.11.; on gpu02 against a held pair): POST JSON (read back), then N x (prefix reset + one
# cold prompt of DEPTH, deepq.py 64 tokens); prints TTFT + text md5 a run (determinism probe).
R=$HOME/gpu/ds41/exl3-test/runs/xdsm/tp8loop/$1; LB=$2; JS=$3; D=${4:-16000}; N=${5:-2}; U=http://127.0.0.1:8090; QA=$HOME/gpu/ds41/exl3-test/queue-ar
curl -s -m 30 -o /dev/null -X POST $U/admin/fn4 -H 'Content-Type: application/json' -d "$JS"
for i in $(seq 20); do curl -s -m 10 $U/admin/fn4 > $R/cold/probe-get.json
  python3 -c 'import json,sys; w = json.loads(sys.argv[1]); g = json.load(open(sys.argv[2])).get("switches", {}); sys.exit(0 if all(g.get(k) == v for k, v in w.items()) else 1)' "$JS" $R/cold/probe-get.json && break
  curl -s -m 60 -o /dev/null $U/v1/completions -H 'Content-Type: application/json' -d '{"model": "deepseek-v4.1-flash", "prompt": "Hi", "max_tokens": 2, "temperature": 0}'; sleep 1; done
for k in $(seq $N); do curl -s -m 60 -o /dev/null -X POST -d '' $U/reset_prefix_cache
  (cd $HOME/gpu/ds41 && timeout 900 python3 $QA/deepq.py $R/cold/probe-$LB-$D-$k.txt $D 64 > $R/cold/probe-$LB-$D-$k.out 2>&1)
  echo "$(date -u +%T) probe $LB $D #$k (in force after $i): ttft $(grep -m1 '^DEEPQ ' $R/cold/probe-$LB-$D-$k.out | grep -o '"ttft": [0-9.]*' | cut -d' ' -f2) s, text $(md5sum < $R/cold/probe-$LB-$D-$k.txt | cut -c1-8)" | tee -a $R/cold/probe.log; done
