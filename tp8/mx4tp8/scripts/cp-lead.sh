#!/bin/bash
# cp-lead.sh RANGES (workstation, 26.11.2026, MXFP4 TP8 agent) -- the leader's SPARSE copy of the MXFP4 container: the byte ranges in RANGES
# (mkranges.py: header + every weight but the follower's trunk layers) from gpu03 ~/models/ds41-mx4/<file> (O_DIRECT, ~/ob-tools/rangecopy_send.py)
# -> ONE nc stream over the ConnectX-6 (10.200.0.3 -> 10.200.0.2) -> gpu02 ovis_recv.py into ~/models/ds41-mx4-lead/<file>.partial (ftruncated to
# the full size: the other ranges are holes; fdatasync + page-cache drop every 2 GiB), renamed only when the stream sha256 at both ends agree.
# APPEND=1: write the ranges into the existing (renamed) file instead (a cut change); its mtime is restored afterwards (the n-gram share id
# hashes the mtime). Refuses: a container on either node, a lock that is not MXFP4-TP8's, less than the ranges + 30 GiB free on gpu02.
set -u
RG=${1:?RANGES}; F=deepseek-v4.1-flash-1017-mxfp4-official.rad; SRC=/home/mikoskinen/models/ds41-mx4/$F; DST=/home/mikoskinen/models/ds41-mx4-lead
L=/home/mikoskinen/gpu/ds41/scaling-1113/wmk; LOGF=/home/mikoskinen/gpu/ds41/tp8/mx4tp8/copy.log; RATE=${RATE:-3000}; PORT=${PORT:-5519}
say() { echo "$(date '+%F %T') $*" | tee -a $LOGF; }
for h in GPU02 GPU03; do grep -q "MXFP4-TP8" $L/$h.lock 2>/dev/null || { say "$h.lock is not MXFP4-TP8's: not copying"; exit 1; }; done
for h in gpu02 gpu03; do n=$(ssh -n $h 'docker ps -q | wc -l'); [ "$n" = 0 ] || { say "$h runs $n container(s): no copy during a pair test"; exit 1; }; done
SIZE=$(ssh -n gpu03 "stat -c %s $SRC"); NEED=$(awk '{s += $2} END {print s}' $RG)
FREE=$(ssh -n gpu02 "df -B1 --output=avail / | tail -1 | tr -dc 0-9")
[ $(( FREE - NEED )) -ge $(( 30 * 1024 * 1024 * 1024 )) ] || { say "gpu02 has $FREE B free, the ranges need $NEED + 30 GiB: not copying"; exit 1; }
if [ "${APPEND:-0}" = 1 ]; then OUT=$DST/$F; ssh -n gpu02 "[ -s $OUT ]" || { say "APPEND=1 but no $OUT"; exit 1; }; MT=$(ssh -n gpu02 "stat -c %y $OUT")
else OUT=$DST/$F.partial; ssh -n gpu02 "[ ! -e $DST/$F ]" || { say "$DST/$F exists (APPEND=1 adds ranges): not copying"; exit 1; }; fi
scp -q $RG gpu03:/tmp/mx4-lead.ranges; scp -q /home/mikoskinen/gpu/ds41/vis/ovis/ovis_recv.py gpu02:/tmp/mx4-ovis_recv.py
say "copy $(wc -l < $RG) ranges, $NEED B of $SIZE B: gpu03 $SRC -> gpu02 $OUT (cx6, port $PORT, cap $RATE MB/s); gpu02 free $FREE B; mem gpu02 $(ssh -n gpu02 'free -g | grep Mem')"
ssh -n gpu02 "mkdir -p $DST; nohup bash -c 'nc -l 10.200.0.2 $PORT | python3 -I /tmp/mx4-ovis_recv.py $OUT $SIZE' > /tmp/mx4-recv-$PORT.log 2>&1 &"
sleep 3; T0=$(date +%s)
SENT=$(ssh -n gpu03 "nice -n 19 python3 -I ~/ob-tools/rangecopy_send.py $SRC $RATE < /tmp/mx4-lead.ranges 2> /tmp/mx4-send.err | nc -N 10.200.0.2 $PORT; tail -1 /tmp/mx4-send.err")
until ssh -n gpu02 "grep -q '^done' /tmp/mx4-recv-$PORT.log"; do sleep 5; ssh -n gpu02 "pgrep -f mx4-ovis_recv > /dev/null" || break; done
RECV=$(ssh -n gpu02 "tail -1 /tmp/mx4-recv-$PORT.log"); DT=$(( $(date +%s) - T0 ))
say "sender: $SENT | receiver: $RECV | $DT s ($(( NEED / (DT > 0 ? DT : 1) / 1000000 )) MB/s)"
SS=$(echo "$SENT" | grep -o 'sha256 [0-9a-f]*' | cut -c8-); RS=$(echo "$RECV" | grep -o 'sha256 [0-9a-f]*' | cut -c8-)
[ -n "$SS" ] && [ "$SS" = "$RS" ] || { say "stream sha256 differ or missing (sent $SS, received $RS): $OUT kept, NOT renamed"; exit 1; }
if [ "${APPEND:-0}" = 1 ]; then ssh -n gpu02 "touch -d '$MT' $OUT"; say "appended; mtime restored to $MT"
else ssh -n gpu02 "mv $OUT $DST/$F && echo 'SPARSE leader copy (26.11. MXFP4 TP8): only the ranges of $(basename $RG) hold data ($NEED of $SIZE B; stream sha256 $SS at both ends); the rest are holes = zeros. Serves ONLY a pair leader at the cut of those ranges.' > $DST/SPARSE-README.txt"; fi
say "DONE: $(ssh -n gpu02 "ls -las $DST; df -h / | tail -1; rm -f /tmp/mx4-ovis_recv.py")"
