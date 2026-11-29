#!/usr/bin/env python3
"""radexp.py RAD -- expert count / bytes a layer, the metadata keys with 'expert' / 'profile' / 'n_' in their names (26.11. MXFP4 TP8)."""
import struct, sys, re, collections
path = sys.argv[1]; f = open(path, "rb")
def rd(o, n): f.seek(o); return f.read(n)
H = struct.unpack("<IIQ5Q18Q8Q", rd(0, 4 + 4 + 8 + 5 * 8 + 18 * 8 + 64))
(str_off, str_bytes, meta_off, meta_n, dir_off, dir_n, pl_off, pl_n, enc_off, enc_n, voc_off, voc_bytes, prof_off, prof_n, data_off, data_bytes) = H[8:24]
blob = rd(str_off, str_bytes); s = lambda o: "" if o == 0 else blob[o:blob.index(b"\0", o)].decode(errors="replace")
db = rd(dir_off, 136 * dir_n); pl = rd(pl_off, 16 * pl_n)
E = collections.defaultdict(set); B = collections.Counter()
for i in range(dir_n):
    v = struct.unpack_from("<QQQII6qiiiIQQQ2Q", db, 136 * i); name = s(v[0])
    m = re.match(r"^blk\.(\d+)\.ffn_(gate_up|down)_exps\.(\d+)\.weight$", name)
    if m:
        L = int(m.group(1)); E[L].add(int(m.group(3)))
        npl, pf = v[14], v[15]; B[L] += sum(struct.unpack_from("<QQ", pl, 16 * (pf + p))[1] for p in range(npl))
for L in (0, 10, 39, 40):
    print(f"layer {L}: {len(E[L])} experts, {B[L]/1e9:.3f} GB routed, {B[L]/max(len(E[L]),1)/1e6:.2f} MB an expert (gate_up + down)")
mb = rd(meta_off, 24 * meta_n)
for i in range(meta_n):
    k, t, val = struct.unpack_from("<QQQ", mb, 24 * i); key = s(k)
    if re.search(r"expert|n_|top|profile|layer|ratio|hidden|inter", key): print("meta", key, t, val if t != 3 else s(val))
print("profile entries", prof_n)
