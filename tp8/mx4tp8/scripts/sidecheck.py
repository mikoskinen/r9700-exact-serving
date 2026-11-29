#!/usr/bin/env python3
"""sidecheck.py SIDECAR_HEADER CONTAINER -- every sidecar entry ('<base>#pf' -> base) is a container entry of the same rank + shape."""
import struct, sys
def dirr(path):
    f = open(path, "rb")
    def rd(o, n): f.seek(o); return f.read(n)
    H = struct.unpack("<IIQ5Q18Q8Q", rd(0, 4 + 4 + 8 + 5 * 8 + 18 * 8 + 64))
    str_off, str_bytes, meta_off, meta_n, dir_off, dir_n = H[8:14]
    blob = rd(str_off, str_bytes); s = lambda o: "" if o == 0 else blob[o:blob.index(b"\0", o)].decode()
    db = rd(dir_off, 136 * dir_n); d = {}
    for i in range(dir_n):
        v = struct.unpack_from("<QQQII6qiiiIQQQ2Q", db, 136 * i); d[s(v[0])] = (v[4], tuple(v[5:5 + min(v[4], 6)]))
    return d
sd, cd = dirr(sys.argv[1]), dirr(sys.argv[2])
bad = []; tw = 0
for n, (r, sh) in sd.items():
    b = n[:-3] if n.endswith("#pf") else n; tw += n.endswith("#pf")
    if b not in cd or cd[b] != (r, sh): bad.append((n, (r, sh), cd.get(b)))
print(f"{sys.argv[1]}: {len(sd)} entries ({tw} twins), {len(bad)} not in the container at that shape {bad[:4]}")
