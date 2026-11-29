#!/bin/bash
# F83 exposure check at the served MML: 21 prompts of 17,603 tokens at once (d53pcell ref phase with the lq247b plan), 150 s; then the E-line count
O=${1:?OUT}; K=$HOME/gpu/ds41/tp8-s4/kit; mkdir -p $O
curl -s -m 60 -o /dev/null -X POST -d '' http://127.0.0.1:8090/reset_prefix_cache
e0=$(docker logs deepseek 2>&1 | grep -c 'E step plan of')
D53_N=32 D53_P=17619 D53_G=256 D53_R=21 timeout 900 python3 -I $K/d53pcell.py $O plan > $O/plan.txt 2>&1
( D53_N=32 D53_P=17619 D53_G=256 D53_R=21 timeout 150 python3 -I $K/d53pcell.py $O run ref > $O/ref.txt 2>&1 ) 
e1=$(docker logs deepseek 2>&1 | grep -c 'E step plan of')
echo "BURST: E step-plan lines during the burst $((e1 - e0)); $(grep -m1 '^D53P ' $O/ref.txt | cut -c1-300); last lane step $(docker logs -t deepseek 2>&1 | grep -E 'lane [0-9] step' | tail -1 | cut -c1-60); metrics $(curl -s -m 5 127.0.0.1:8090/metrics | grep -E '^vllm:num_requests_(running|waiting)' | awk '{printf "%s ", $2}')"
