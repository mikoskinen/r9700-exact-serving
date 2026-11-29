#!/usr/bin/env python3
"""layerranges.py RAD OUT.ranges L... -- (26.11. MXFP4 TP8) the byte ranges of every weight of trunk layers L... (blk.L.*), merged
(gap < 1 MiB): the APPEND=1 input of cp-lead.sh for a cut change (the leader takes those layers)."""
import struct, sys, re
path, outp, Ls = sys.argv[1], sys.argv[2], {int(x) for x in sys.argv[3:]}
f = open(path, "rb")
def rd(o, n): f.seek(o); return f.read(n)
H = struct.unpack("<IIQ5Q18Q8Q", rd(0, 4 + 4 + 8 + 5 * 8 + 18 * 8 + 64))
(str_off, str_bytes, meta_off, meta_n, dir_off, dir_n, pl_off, pl_n) = H[8:16]
blob = rd(str_off, str_bytes); s = lambda o: "" if o == 0 else blob[o:blob.index(b"\0", o)].decode()
db = rd(dir_off, 136 * dir_n); pl = rd(pl_off, 16 * pl_n); R = []
for i in range(dir_n):
    v = struct.unpack_from("<QQQII6qiiiIQQQ2Q", db, 136 * i); m = re.match(r"^blk\.(\d+)\.", s(v[0]))
    if not m or int(m.group(1)) not in Ls: continue
    for p in range(v[14]):
        o, n = struct.unpack_from("<QQ", pl, 16 * (v[15] + p))
        if n: R.append((o, o + n))
R.sort(); M = []
for a, b in R:
    if M and a - M[-1][1] < (1 << 20): M[-1][1] = max(M[-1][1], b)
    else: M.append([a, b])
open(outp, "w").write("".join(f"{a} {b - a}\n" for a, b in M))
print(f"{outp}: layers {sorted(Ls)}: {len(M)} ranges, {sum(b - a for a, b in M) / 1e9:.3f} GB")
