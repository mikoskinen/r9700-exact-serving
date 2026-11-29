# ALL track STATE (dev1129 combined image; newest at the bottom)

29.11. 17:40 round 1 start. Read README / COORD (to 17:55) / p3k / kvs / xpf / small / prb STATE.md (prb: no 'PRB FINAL' yet; committed head
8a183112 = d0847b9b + LLP). No 'do not merge' note in any track.
Branches (shared repo ~/gpu/ds41/exl3/radiance; worktrees ~/gpu/ds41/exl3/radiance-all-{core,lib,arch}):
- engine ds41-dev1129-all b8b99d07 = ds41-pp-dev-kvix 64fac292 + merge ds41-prb-core 8a183112 (abea73ca) + ds41-p3k-core ccf254b3 (64b2c559)
  + ds41-kvs-psr 27f82e2f (e69e0744) + ds41-xpf-core cced77c8 (b8b99d07; the one conflict tests/place_test.cpp's end: both kept, 173 TEST
  cases = 168 base + 2 prb + 3 xpf). No other track added an fn4 switch: xpf_klist stays 136 (prb's PLG uses pp_prb_x bits 26-30).
- libr4d ds41-dev1129-all-lib a496ed43 = 659c2ba1 + merge ds41-xpf-lib 11230764 (a3889d6d + its tests-only commit: test_mxfxsp) + ds41-small-lib
  89b44461; tree 26d52825 = small's merge-tree check.
- plugin ds41-dev1129-all-arch 8f2ac486 = 69d5916c + merge ds41-p3k-arch ee5ad57e + ds41-small-arch 715c06b5; tree 37ab4b4c = small's check.
Build dir ~/gpu/ds41/exl3/build/all/bld = reflink of build/p3k/bld (ccf254b3's objects; 31 files differ: worktree mtimes copied from
radiance-p3k-core for the rest). Building bin/radiance + bin/rad-convert + the suite tests (all/build/nj.sh, log all/out/build-1.log).
