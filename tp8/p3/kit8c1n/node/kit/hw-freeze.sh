#!/bin/bash
# hw-freeze.sh (s4hw copy: containers stopped, not removed, at the end; review of branch ds41-pp, robustness lens, 17.11.2026) -- NOT RUN (needs a running pair on cards).
#
# Freezes (docker pause = cgroup freezer: the process stops reading, its kernel keeps the TCP connection) or kills
# one node of a RUNNING two-node pipeline in the middle of a long prefill, and times how long the other node takes
# to go down. Settles REVIEW-robustness.md finding 1 (and doubt H3 with MODE kill) on the real link.
#
# Preconditions: a pair up and healthy (s4-run.sh's docker run lines, e.g. printed by its DRYRUN, started by hand
# with one extra  -e RADIANCE_PP_RECV_DEADLINE_MS=60000  on both, so the leader's worst case is 60 s, not the
# default 600 s); --node-link tcp; the coordinator's go and the machine's lock. Run it on the machine that runs the
# containers (gpu03 for the gpu03-alone pp arm). It removes both containers at the end.
#
# Usage: hw-freeze.sh LEADER_CT FOLLOWER_CT URL VICTIM [DELAY_S] [WAIT_S] [WORDS]
#   VICTIM  follower | leader      (docker pause)   or  kill-leader | kill-follower  (docker kill -s KILL)
#   DELAY_S seconds between sending the request and the freeze (1.5 default; vary 1.0 / 1.5 / 2.5 over runs)
#   WAIT_S  how long to wait for the other node (180 default)
#   WORDS   prompt words (12000 default: several 4,160-row chunks, X2 213 MB a chunk)
# Expected by the design (PLAN section 3 "Failure"): the other node exits within ~2-3 s every time.
# This build (finding 1): freezing the follower can leave the leader up to RADIANCE_PP_RECV_DEADLINE_MS (60 s here);
# freezing the leader can leave the follower STILL RUNNING at WAIT_S.
set -u
L=$1; F=$2; URL=$3; V=$4; DELAY=${5:-1.5}; WAIT=${6:-180}; WORDS=${7:-12000}
case $V in
  follower|kill-follower) VC=$F; OC=$L ;;
  leader|kill-leader)     VC=$L; OC=$F ;;
  *) echo "VICTIM: follower | leader | kill-leader | kill-follower"; exit 2 ;;
esac
for c in $L $F; do [ -n "$(docker ps -q -f name=^/$c$)" ] || { echo "container $c is not running"; exit 1; }; done
curl -sf -m 5 $URL/health > /dev/null || { echo "no /health at $URL"; exit 1; }
T=$(mktemp -d /tmp/hwfreeze.XXXX)
python3 -I -c 'import json, sys
n = int(sys.argv[1])
print(json.dumps({"model": "deepseek-v4.1-flash", "prompt": " ".join("w%d" % (i % 997) for i in range(n)),
                  "max_tokens": 8, "temperature": 0}))' $WORDS > $T/req.json
( curl -s -m 900 -o $T/resp.json -w '%{http_code} %{time_total}\n' $URL/v1/completions \
    -H 'Content-Type: application/json' -d @$T/req.json > $T/curl.txt ) &
CP=$!
sleep $DELAY
t0=$(date +%s.%N)
case $V in
  kill-*) docker kill -s KILL $VC > /dev/null ;;
  *)      docker pause $VC > /dev/null ;;
esac
state=running
while :; do
  el=$(python3 -I -c "import time; print(round(time.time() - $t0, 2))")
  [ -z "$(docker ps -q -f name=^/$OC$)" ] && { state="exited $(docker inspect -f '{{.State.ExitCode}}' $OC 2>/dev/null)"; break; }
  python3 -I -c "import sys; sys.exit(0 if $el >= $WAIT else 1)" && { state="STILL RUNNING"; break; }
  sleep 0.5
done
echo "victim $V ($VC) at +$DELAY s: the other node ($OC) $state after $el s; request: $(cat $T/curl.txt 2>/dev/null || echo 'not ended')"
docker logs --tail 40 $OC 2>&1 | grep -E 'node link|two-node pipeline: (the link|step)|follower:|failed' | tail -4 | cut -c1-300
# the cards after a kill (doubt H3): amdgpu lines of the last 3 minutes, if this user may read the kernel log
journalctl -k --since "-3 min" 2>/dev/null | grep -iE 'amdgpu|kfd|mes|reset|fault' | tail -8
case $V in kill-*) ;; *) docker unpause $VC > /dev/null 2>&1 ;; esac
docker stop -t 10 $VC $OC > /dev/null 2>&1   # s4hw: stopped, not removed (s4hw-run.sh keeps both logs, then removes)
wait $CP 2>/dev/null
rm -rf $T
