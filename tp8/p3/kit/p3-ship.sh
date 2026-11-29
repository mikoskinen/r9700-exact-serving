#!/bin/bash
# p3-ship.sh HOST [RATE_MB_S] (P3 build 26.11.2026; FOR THE COORDINATOR -- the builder does not ship) -- builds the P3 image on HOST
# (gpu02 or gpu03) as ONE layer, over the management network, rate-capped (default 10 MB/s), and checks it:
#   gpu03  FROM radiance-local:ds41-vram-m1xo2 (8ef9bab11246) + the P3 files (bin/radiance, the a8 home's deepseek41.so,
#          share/radiance/p3-PROVENANCE.txt)
#   gpu02  at docker's layer limit (COORD 16:16): FROM radiance-local:ds41-dev-eb89cc25 (438 layers) + the whole delta of the m1xo2
#          line over it (taken on gpu02 from its own radiance-local:ds41-vram-m1xo2 by docker cp: the a8 / xmc homes' libr4d.so and the
#          line's provenance files, = the PRB flat kit's files.txt less prb-PROVENANCE) + the P3 files -> 439 layers
# Then on HOST: the image id, its layer count and every /opt/radiance file's md5 against the expected list (image/p3-expected.md5 =
# the PRB image's 335-file list (gpu03 ~/flat-prb) with P3's bin / deepseek41.so / provenance in place of PRB's): 0 differing files
# on both nodes = the same program. Never starts a server.
set -uo pipefail
H=${1:?HOST}; RATE=${2:-10}
P=/home/mikoskinen/gpu/ds41/tp8/p3/image; CTX=$P/ctx; TAG=$(cat $P/TAG)
[ -s $P/p3-expected.md5 ] && [ -d $CTX/opt ] || { echo "no $CTX / p3-expected.md5 (image/mkctx.sh)"; exit 1; }
ssh -n $H "docker image inspect $TAG > /dev/null 2>&1" && { echo "$H already has $TAG"; exit 1; }
send() {   # the context's tar, rate-capped, into a docker build on HOST; $1 = the Dockerfile text
  ( cd $CTX && printf '%s\n' "$1" > Dockerfile && tar -cf - Dockerfile opt ) | zstd -3 -T4 -q | python3 -c '
import sys, time
r = float(sys.argv[1]) * 1e6; i, o = sys.stdin.buffer, sys.stdout.buffer; t0 = time.time(); n = 0
while True:
    b = i.read(1 << 20)
    if not b: break
    o.write(b); n += len(b)
    d = n / r - (time.time() - t0)
    if d > 0: time.sleep(d)
o.flush(); sys.stderr.write("sent %d bytes in %.1f s\n" % (n, time.time() - t0))' $RATE | ssh $H "$2"
}
case $H in
  gpu03)
    GOT=$(ssh -n $H "docker image inspect -f '{{.Id}}' radiance-local:ds41-vram-m1xo2" | cut -c8-19)
    [ "$GOT" = 8ef9bab11246 ] || { echo "$H: radiance-local:ds41-vram-m1xo2 is $GOT, want 8ef9bab11246"; exit 1; }
    send "$(printf 'FROM radiance-local:ds41-vram-m1xo2\nCOPY opt/ /opt/')" "zstd -d -q | docker build -q -t $TAG -" ;;
  gpu02)
    GOT=$(ssh -n $H "docker image inspect -f '{{.Id}} {{len .RootFS.Layers}}' radiance-local:ds41-dev-eb89cc25")
    echo "$H: radiance-local:ds41-dev-eb89cc25 = $GOT (438 layers expected)"
    # the m1xo2 line's files over eb89cc25, out of gpu02's own m1xo2 image, into a build dir with P3's files
    ssh -n $H "set -e; B=\$HOME/gpu/ds41/tp8/p3build; rm -rf \$B; mkdir -p \$B/opt/radiance; cid=\$(docker create radiance-local:ds41-vram-m1xo2);
      for f in share/radiance-a8/kernels/libr4d.so share/radiance-xmc/kernels/libr4d.so share/radiance/mx4a8v2-PROVENANCE.txt \
               share/radiance/mx4m1xo2-PROVENANCE.txt share/radiance/mx4xmc-PROVENANCE.txt share/radiance/mx4xo-PROVENANCE.txt \
               share/radiance/mx4xp3-PROVENANCE.txt share/radiance/vram-PROVENANCE.txt; do
        mkdir -p \$B/opt/radiance/\$(dirname \$f); docker cp -q \$cid:/opt/radiance/\$f \$B/opt/radiance/\$f; done; docker rm \$cid > /dev/null"
    send "$(printf 'FROM radiance-local:ds41-dev-eb89cc25\nCOPY opt/ /opt/')" \
      "B=\$HOME/gpu/ds41/tp8/p3build; zstd -d -q | tar -xf - -C \$B && cd \$B && docker build -q -t $TAG . && rm -rf \$B" ;;
  *) echo "HOST gpu02 or gpu03"; exit 1 ;;
esac
scp -q $P/p3-expected.md5 $H:/tmp/p3-expected.md5
ssh -n $H "docker image inspect -f '{{.Id}} {{len .RootFS.Layers}} layers' $TAG; docker run --rm --network none --entrypoint sh $TAG -c 'cd /opt/radiance && find . -type f | sort | xargs md5sum' > /tmp/p3-got.md5;
  echo \"files \$(wc -l < /tmp/p3-got.md5), differing from the expected list: \$(diff <(sort -k2 /tmp/p3-got.md5) <(sort -k2 /tmp/p3-expected.md5) | grep -c '^[<>]')\"; rm -f /tmp/p3-got.md5 /tmp/p3-expected.md5"
