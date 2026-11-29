#!/usr/bin/env python3
"""mx4-expstat.py W0.json W1.json -- (26.11. MXFP4 TP8) the leader's routed-expert placement over one cell from two /stats snapshots:
per rank the slab (vram) / pool (pinned) units, the routed dispatches and the share served from VRAM, the bytes streamed from the host
pool, and per engine step (stats 'steps'); one summary line last."""
import json, sys
a, b = (json.load(open(p)) for p in sys.argv[1:3])
ds = max(1, b.get("steps", 0) - a.get("steps", 0))
ra = {r["rank"]: r for r in a.get("experts", {}).get("ranks", [])}; tot = [0, 0, 0.0]; parts = []
for r in b.get("experts", {}).get("ranks", []):
    x = ra.get(r["rank"], {}); dr = r["routed"] - x.get("routed", 0); dh = r["routed_res"] - x.get("routed_res", 0)
    sb = r["stream_bytes"] - x.get("stream_bytes", 0.0); tot[0] += dr; tot[1] += dh; tot[2] += sb
    print("rank %d: slab %d / pool %d units; %d routed, %.1f %% from VRAM; %.2f GB streamed from the pool = %.1f MB a step" % (
        r["rank"], r["vram"], r["pinned"], dr, 100.0 * dh / max(1, dr), sb / 1e9, sb / ds / 1e6))
ea, eb = a.get("experts", {}), b.get("experts", {})
def dv(k):
    va, vb = ea.get(k, 0), eb.get(k, 0)
    return (sum(vb) - sum(va)) if isinstance(vb, list) else (vb - va)
stg = "staged %.2f GB in %s copies (%s units), stage overflow %s, promotions %s" % (dv("staged_bytes") / 1e9, dv("stage_copies"), dv("staged_units"), dv("stage_overflow"), dv("promotions"))
print("EXPSTAT %d steps: routed %d, %.1f %% from VRAM, pool streamed %.2f GB (%.1f MB a step, all 4 ranks), slab %s / pool %s units a rank" % (
    ds, tot[0], 100.0 * tot[1] / max(1, tot[0]), tot[2] / 1e9, tot[2] / ds / 1e6,
    "/".join(str(r["vram"]) for r in b.get("experts", {}).get("ranks", [])), "/".join(str(r["pinned"]) for r in b.get("experts", {}).get("ranks", []))) + "; " + stg)
