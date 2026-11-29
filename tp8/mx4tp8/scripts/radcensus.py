#!/usr/bin/env python3
"""radcensus.py RAD [CUT_H CUT_T] -- (26.11. MXFP4 TP8) the .rad directory by layer class: bytes of every weight grouped as
trunk-layer L (blk.L.*, L < 40), drafter (blk.L, L >= 40) and global (no blk. prefix); with CUT_H CUT_T: the bytes the leader
(layers [0,H) + [T,40) + every non-trunk weight) and the follower (layers [H,T)) hold. Header layout = rad_manifest_sel.py's."""
import struct, sys, re, collections
path = sys.argv[1]
f = open(path, "rb")
def rd(o, n): f.seek(o); return f.read(n)
H = struct.unpack("<IIQ5Q18Q8Q", rd(0, 4 + 4 + 8 + 5 * 8 + 18 * 8 + 64))
(str_off, str_bytes, meta_off, meta_n, dir_off, dir_n, pl_off, pl_n, enc_off, enc_n,
 voc_off, voc_bytes, prof_off, prof_n, data_off, data_bytes) = H[8:24]
blob = rd(str_off, str_bytes)
s = lambda o: "" if o == 0 else blob[o:blob.index(b"\0", o)].decode()
pl = rd(pl_off, 16 * pl_n); eb = rd(enc_off, 568 * enc_n); db = rd(dir_off, 136 * dir_n)
encs = []
for i in range(enc_n):
    o = 568 * i; n = struct.unpack_from("<i", eb, o + 48)[0]
    encs.append([eb[o+56+64*p:o+56+64*p+24].split(b"\0")[0].decode() for p in range(n)])
pat = re.compile(r"^blk\.(\d+)\.(.*)$")
by = collections.Counter(); cnt = collections.Counter(); kinds = collections.Counter(); qz = collections.Counter()
glob = []
for i in range(dir_n):
    v = struct.unpack_from("<QQQII6qiiiIQQQ2Q", db, 136 * i)
    name = s(v[0]); npl, pf = v[14], v[15]
    planes = [struct.unpack_from("<QQ", pl, 16 * (pf + p)) for p in range(npl)]
    nb = sum(n for _, n in planes)
    m = pat.match(name)
    if m:
        L = int(m.group(1)); key = L
        k = re.sub(r"\.\d+\.", ".E.", m.group(2))
        kinds[(L >= 40, k, "+".join(encs[v[3]]), s(v[1]))] += nb
    else:
        key = "global"; glob.append((name, nb, "+".join(encs[v[3]]), s(v[1])))
    by[key] += nb; cnt[key] += 1
print(f"file {path}: dir_n {dir_n}, data_off {data_off}, data_bytes {data_bytes}, str_off {str_off}")
for k in sorted([k for k in by if k != "global"]): print(f"layer {k}: {cnt[k]} weights {by[k]/1e9:.3f} GB")
print(f"global: {cnt['global']} weights {by['global']/1e9:.3f} GB")
for g in sorted(glob, key=lambda x: -x[1])[:30]: print("  G", g[0], f"{g[1]/1e9:.3f} GB", g[2], g[3])
print("kinds (drafter?, name, planes, quantiser): GB")
for k, v in sorted(kinds.items(), key=lambda x: -x[1])[:60]: print("  K", k, f"{v/1e9:.3f}")
if len(sys.argv) > 3:
    h, t = int(sys.argv[2]), int(sys.argv[3])
    lead = sum(v for k, v in by.items() if k == "global" or k >= 40 or k < h or k >= t)
    fol = sum(v for k, v in by.items() if k != "global" and h <= k < t)
    print(f"cut {h},{t}: leader holds {lead/1e9:.3f} GB of weights, follower-only layers {fol/1e9:.3f} GB")
