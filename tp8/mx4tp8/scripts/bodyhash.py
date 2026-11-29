#!/usr/bin/env python3
"""bodyhash.py RAD MANIFEST.tsv REGEX -- (26.11.) sha256 over the planes (in order) of every weight whose name matches REGEX, compared
with MANIFEST.tsv's sha256 column (rad_manifest_sel.py format). Reads with posix_fadvise DONTNEED after each weight."""
import struct, sys, re, hashlib, os
path, man, rx = sys.argv[1], sys.argv[2], re.compile(sys.argv[3])
want = {}
for l in open(man):
    if l.startswith("#"): continue
    c = l.rstrip("\n").split("\t")
    if len(c) >= 8: want[c[0]] = c[7]
fd = os.open(path, os.O_RDONLY); f = os.fdopen(fd, "rb", buffering=0)
def rd(o, n): f.seek(o); return f.read(n)
H = struct.unpack("<IIQ5Q18Q8Q", rd(0, 4 + 4 + 8 + 5 * 8 + 18 * 8 + 64))
(str_off, str_bytes, meta_off, meta_n, dir_off, dir_n, pl_off, pl_n) = H[8:16]
blob = rd(str_off, str_bytes); s = lambda o: "" if o == 0 else blob[o:blob.index(b"\0", o)].decode()
db = rd(dir_off, 136 * dir_n); pl = rd(pl_off, 16 * pl_n)
same = diff = miss = 0; tot = 0; bad = []
for i in range(dir_n):
    v = struct.unpack_from("<QQQII6qiiiIQQQ2Q", db, 136 * i); name = s(v[0])
    if not rx.match(name): continue
    h = hashlib.sha256()
    for p in range(v[14]):
        o, n = struct.unpack_from("<QQ", pl, 16 * (v[15] + p)); left = n; f.seek(o)
        while left:
            b = f.read(min(left, 64 << 20)); h.update(b); left -= len(b); tot += len(b)
        os.posix_fadvise(fd, o, n, os.POSIX_FADV_DONTNEED)
    w = want.get(name)
    if w is None: miss += 1
    elif w == h.hexdigest(): same += 1
    else: diff += 1; bad.append(name)
print(f"{path}: {same} same, {diff} differ {bad[:5]}, {miss} not in the manifest; {tot/1e9:.2f} GB hashed")
