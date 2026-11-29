#!/usr/bin/env python3
"""sidebind.py SIDECAR OLD_BYTES NEW_BYTES [--write] -- (26.11. MXFP4 TP8) rebind a COPY of a rad-sidecar file to another container of
the same body: rewrite its int metadata 'sidecar.container_bytes' from OLD_BYTES to NEW_BYTES in place (8 bytes in the metadata table).
The engine binds a sidecar by exactly this value + the arch id (core/engine_bringup.cpp open_weight_sidecar); the entries' bytes are not
touched. Valid only when every entry's base weight is byte-identical in both containers (MXFP4 container: 1,981 / 1,981 body weights =
the official EXL3 container's, hero2/MRCR-MXFP4-DS.md section 1). Without --write: report only."""
import struct, sys
path, old, new = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); wr = "--write" in sys.argv
f = open(path, "r+b" if wr else "rb")
def rd(o, n): f.seek(o); return f.read(n)
H = struct.unpack("<IIQ5Q18Q8Q", rd(0, 4 + 4 + 8 + 5 * 8 + 18 * 8 + 64))
str_off, str_bytes, meta_off, meta_n = H[8:12]
blob = rd(str_off, str_bytes); s = lambda o: "" if o == 0 else blob[o:blob.index(b"\0", o)].decode(errors="replace")
mb = rd(meta_off, 24 * meta_n); hit = None
for i in range(meta_n):
    k, t, v = struct.unpack_from("<QQQ", mb, 24 * i)
    if s(k).startswith("sidecar."): print(f"  meta {s(k)} type {t} value {v if t != 3 else s(v)}")
    if s(k) == "sidecar.container_bytes": hit = (i, t, v)
if not hit: sys.exit("no sidecar.container_bytes")
i, t, v = hit
if t != 1: sys.exit(f"type {t}, want 1 (int)")
if v == new: print(f"{path}: already bound to {new}"); sys.exit(0)
if v != old: sys.exit(f"{path}: container_bytes {v}, want {old}")
if wr:
    f.seek(meta_off + 24 * i + 16); f.write(struct.pack("<Q", new)); f.flush()
    f.seek(meta_off + 24 * i + 16); got = struct.unpack("<Q", f.read(8))[0]
    print(f"{path}: sidecar.container_bytes {v} -> {got}")
else: print(f"{path}: would rewrite sidecar.container_bytes {v} -> {new} at byte {meta_off + 24 * i + 16}")
