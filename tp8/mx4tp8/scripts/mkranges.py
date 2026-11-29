#!/usr/bin/env python3
"""mkranges.py RAD SKIP_LO SKIP_HI OUT.ranges -- (26.11. MXFP4 TP8) the byte ranges a pair LEADER reads: the header [0, data_off) and
every weight's planes except trunk layers SKIP_LO..SKIP_HI-1 (blk.L.*: the follower's layers at --pp-cut SKIP_LO,SKIP_HI); merged when
the gap between two ranges is < 1 MiB (alignment padding). One 'offset length' line a range (rangecopy_send.py's input)."""
import struct, sys, re
path, lo, hi, outp = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
f = open(path, "rb")
def rd(o, n): f.seek(o); return f.read(n)
H = struct.unpack("<IIQ5Q18Q8Q", rd(0, 4 + 4 + 8 + 5 * 8 + 18 * 8 + 64))
(str_off, str_bytes, meta_off, meta_n, dir_off, dir_n, pl_off, pl_n, enc_off, enc_n, voc_off, voc_bytes, prof_off, prof_n, data_off, data_bytes) = H[8:24]
size = f.seek(0, 2)
assert data_off + data_bytes == size, (data_off, data_bytes, size)
for o in (str_off, meta_off, dir_off, pl_off, enc_off, voc_off, prof_off): assert o < data_off, o
blob = rd(str_off, str_bytes); s = lambda o: "" if o == 0 else blob[o:blob.index(b"\0", o)].decode()
db = rd(dir_off, 136 * dir_n); pl = rd(pl_off, 16 * pl_n)
pat = re.compile(r"^blk\.(\d+)\.")
R = [(0, data_off)]; skip = 0; keep = 0
for i in range(dir_n):
    v = struct.unpack_from("<QQQII6qiiiIQQQ2Q", db, 136 * i); name = s(v[0]); npl, pf = v[14], v[15]
    m = pat.match(name); drop = bool(m) and lo <= int(m.group(1)) < hi
    for p in range(npl):
        o, n = struct.unpack_from("<QQ", pl, 16 * (pf + p))
        if n == 0: continue
        assert data_off <= o and o + n <= size, (name, o, n)
        if drop: skip += n
        else: R.append((o, o + n)); keep += n
R.sort(); M = []
for a, b in R:
    if M and a - M[-1][1] < (1 << 20): M[-1][1] = max(M[-1][1], b)
    else: M.append([a, b])
tot = sum(b - a for a, b in M)
with open(outp, "w") as out:
    for a, b in M: out.write(f"{a} {b - a}\n")
print(f"{outp}: {len(M)} ranges, {tot} B ({tot/1e9:.3f} GB) to send of {size} B; weights kept {keep} B, skipped (layers {lo}..{hi-1}) {skip} B; size {size}")
