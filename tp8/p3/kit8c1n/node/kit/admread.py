#!/usr/bin/env python3
# admread.py LEADER_RUN_DIR CELL... (tp8 loop PREFILL round 72, QUEUE P65) -- a newcomer's wait at the scheduler, split, per cell (the
# marks.jsonl windows, e.g. c16-b1 c32-b1 or an arm file's cell names): from the leader's per-prompt lanes lines (engine-deepseek-p1.log.gz)
# with the P65 suffix ('; tp8 loop P65: its lane's first plan X ms after its arrival, admitted at that lane's plan N; any decode lane's
# first plan Y ms (lane L); BG lanes idle at its arrival K[; taken from lane A's queue (lever WST ...)]'; images from UPDATE 45 on):
#   wait  = 'at the scheduler' (arrival -> the plan that admitted it)
#   home  = X: arrival -> the first plan of the lane it waited in (lever WST's take, when taken)
#   any   = Y: arrival -> the first plan of ANY decode lane (WST's bound: the wait if the first decode plan admitted it)
#   plans = N: the plans of its lane it waited through (1 = the first one admitted it)
#   bgidle= K: BG lanes idle when it arrived (an off-cycle admission's chance)
# and the run's 'lever WST (fn4 pp_wait_steal ...)' line; with --p67, every prompt whose lanes line has the P67 part (chunks kept home beside
# decode rows for a snapshot restore / a cone replay: the follow-up turns of QUEUE P67's cell), one line each, and the run's BG line's
# 'kept home: a prefix restore N' (PREFILL round 74: + each prompt's chunks lent WITH the restore under lever RBG, fn4 pp_bg_restore, and
# the BG line's RBG part); with --long, the prompts of >= 2 chunks too (a long prompt under load: wait, plans, chunks lent).
# tp8 loop P68 (images from UPDATE 46 on): the line's '; tp8 loop P68: its lane's plans that did not admit it: <why> N, ...' -> per cell the
# plans summed by why over the cell's prompts ('whys'). Read-only; no card.
# tp8 loop P70 (PREFILL round 76, lever SNH = fn4 pp_snap_head; images from UPDATE 51 on): with --p70, per named cell the follow-up turns
# (prompts whose lanes line has the P67 part: a prefix hit with a restore) -- plan -> first token mean / p50 / p90 for all of them, for the
# ones 'held for a snapshot's commit' (plans, + the ms the line gives: '; tp8 loop P70: its sequence held X ms for N lent snapshot commit(s)')
# and for the ones whose snapshot was 'saved by node part' (the P70 part: no commit hold), by chunk count; and the run-end 'lever SNH' line.
# tp8 loop P84 (PREFILL round 84; images from UPDATE 62 on): with --p84, per named cell the line's '; tp8 loop P84: its rest R rows; behind a
# refused request N plan(s) (the head refused for ...), room for its rest where the walk stopped in X (up to X'), the first after T ms, with the
# rows the plan then lent from home in Y (up to Y'), the first after U ms; a prefill hold H plan(s), room for its rest in Z (up to Z'), the first
# after V ms' -> the BYPASS BOUND: each prompt's wait if it had been seated at the first plan whose room surely held its rest (behind: a walk
# past the refused head; +lent: that walk with the rows the plan lent from home counted as room; hold: lever DST on the held plan; any: the
# earliest), one-chunk and long prompts apart, + the head's whys summed. An upper bound on what a bypass saves (cards / KV not counted).
# tp8 loop P86 (PREFILL round 85; images from UPDATE 63 on): each cell's one-chunk line adds the prompts lever LBA (fn4 pp_long_bg + 128 x k)
# admitted past a head refused for budget (the lanes line's '; tp8 loop P86' part) and their wait vs the others'; the LBA run line at the end.
# tp8 loop P87 (PREFILL round 87; images from UPDATE 65 on): each cell's one-chunk and long lines add the prompts lever SRB (fn4 sched_bi_srpt)
# admitted ahead (the lanes line's '; tp8 loop P87 (lever SRB): admitted ahead with R rows left') and their wait vs the others', and the plans
# the cell's prompts sat out for a shorter one; the SRB run line ('two-node pipeline: lever SRB (...)') at the end.
import gzip, json, re, sys
from datetime import datetime, timezone
D = sys.argv[1]
def ts(s):
    s = s[:26]
    return datetime.strptime(s, '%Y-%m-%dT%H:%M:%S.%f').replace(tzinfo=timezone.utc).timestamp()
win = {}
for l in open(D + '/marks.jsonl'):
    if l.strip():
        m = json.loads(l); win.setdefault(m['name'], {})[m['ev']] = m['t']
R, wst, P67, bgl, rbg, P70, snh, TL, lba, srb = [], [], [], [], [], [], [], {}, [], []
p67pat = re.compile(r"^(\S+)Z I lanes: request (\d+)'s prompt of (\d+) tokens: (\d+) chunk\(s\).*first token ([0-9.]+) ms; at the scheduler ([0-9.-]+) ms"
                    r".*; tp8 loop P67: (\d+) chunk\(s\) kept home beside decode rows for a snapshot restore, (\d+) for a cone replay")
pat = re.compile(r"^(\S+)Z I lanes: request (\d+)'s prompt of (\d+) tokens: (\d+) chunk\(s\).*first token ([0-9.]+) ms; at the scheduler ([0-9.-]+) ms"
                 r".*; tp8 loop P65: its lane's first plan ([0-9.-]+) ms after its arrival, admitted at that lane's plan (\d+); any decode lane's first "
                 r"plan ([0-9.-]+) ms \(lane (-?\d+)\); BG lanes idle at its arrival (-?\d+)(; taken from lane (\d+))?")
p84pat = re.compile(r"; tp8 loop P84: its rest (\d+) rows; behind a refused request (\d+) plan\(s\) \(the head refused for no free card (\d+), no budget "
                    r"with nothing admitted (\d+), no budget after an admission (\d+), a restore's wait (\d+), the pool (\d+), other (\d+)\), room for its "
                    r"rest where the walk stopped in (\d+) \(up to (\d+)\), the first after (-?\d+) ms, with the rows the plan then lent from home in "
                    r"(\d+) \(up to (\d+)\), the first after (-?\d+) ms; a prefill hold (\d+) plan\(s\), room for its rest in (\d+) \(up to (\d+)\), the "
                    r"first after (-?\d+) ms")
def p84(l):   # tp8 loop P84: the line's part as numbers, or None
    m = p84pat.search(l)
    if not m: return None
    g = [int(x) for x in m.groups()]
    return dict(rest=g[0], beh=g[1], head=g[2:8], bfit=g[8], bup=g[9], bfirst=g[10], lfit=g[11], lup=g[12], lfirst=g[13], hold=g[14], hfit=g[15],
                hup=g[16], hfirst=g[17])
for l in gzip.open(D + '/engine-deepseek-p1.log.gz', 'rt', errors='replace'):
    m = pat.match(l)
    if m:
        why = {}
        if '; tp8 loop P68: ' in l:   # tp8 loop P68: '<why> N' parts up to the next ';' or the line's end
            body = l.split("; tp8 loop P68: its lane's plans that did not admit it: ", 1)[-1].split(';', 1)[0].strip()
            if body != 'none':
                for part in body.split(', '):
                    k, _, v = part.rpartition(' ')
                    if v.isdigit(): why[k] = why.get(k, 0) + int(v)
        R.append(dict(t=ts(m.group(1)), tok=int(m.group(3)), chunks=int(m.group(4)), p2t=float(m.group(5)), wait=float(m.group(6)),
                      home=float(m.group(7)), plans=int(m.group(8)), any=float(m.group(9)), bgidle=int(m.group(11)), taken=m.group(12) is not None,
                      why=why, p68='; tp8 loop P68: ' in l, p84=p84(l),
                      lent=int((re.search(r"planned by its lane -?\d+, (\d+) lent", l) or [0, 0])[1]),
                      lba='; tp8 loop P86: admitted past a head refused for budget' in l,
                      srb='; tp8 loop P87 (lever SRB): admitted ahead' in l,
                      srb_out=int((re.search(r"sat out (\d+) plan\(s\) for a prompt with fewer rows left", l) or [0, 0])[1])))
    elif 'lever WST (fn4 pp_wait_steal ' in l and 'waiting requests' in l:
        wst.append(l.split('Z I ', 1)[-1].strip())
    elif 'two-node pipeline: lever LBA (fn4 pp_long_bg ' in l:   # tp8 loop P86 (PREFILL round 85): the run line
        lba.append(l.split('Z I ', 1)[-1].strip())
    elif 'two-node pipeline: lever SRB (fn4 sched_bi_srpt ' in l:   # tp8 loop P87 (PREFILL round 87): the run line
        srb.append(l.split('Z I ', 1)[-1].strip())
    if 'tp8 loop P67: ' in l:
        m7 = p67pat.match(l)
        if m7: P67.append((m7.group(1)[:23], int(m7.group(2)), int(m7.group(3)), int(m7.group(4)), float(m7.group(5)), float(m7.group(6)), int(m7.group(7)), int(m7.group(8)),
                           int((re.search(r"(\d+) lent to a BG lane with the restore", l) or [0, 0])[1])))
    if '--p70' in sys.argv and 'tp8 loop P67: ' in l:   # tp8 loop P70 (PREFILL round 76): every follow-up turn's line
        m0 = re.match(r"^(\S+)Z I lanes: request (\d+)'s prompt of (\d+) tokens: (\d+) chunk\(s\) planned by its lane -?\d+, (\d+) lent.*?"
                      r"first chunk's plan to its first token ([0-9.]+) ms", l)
        if m0:
            hp = re.search(r"held for a snapshot's commit (\d+)", l); hm = re.search(r"its sequence held ([0-9.]+) ms for (\d+) lent snapshot commit", l)
            sp = re.search(r"tp8 loop P70: (\d+) snapshot\(s\) saved by node part", l)
            P70.append(dict(t=ts(m0.group(1)), rid=int(m0.group(2)), tok=int(m0.group(3)), chunks=int(m0.group(4)) + int(m0.group(5)), p2t=float(m0.group(6)),
                            held=int(hp.group(1)) if hp else 0, held_ms=float(hm.group(1)) if hm else 0.0, saved=int(sp.group(1)) if sp else 0))
    if '--p70' in sys.argv and 'I prefill timeline request ' in l and ' chunks ' in l and 'rows@context' in l:   # tp8 loop P7's per-chunk line
        mt = re.search(r"prefill timeline request (\d+) chunks \S+ \(rows@context[^)]*\): (.*)$", l)
        if mt: TL[int(mt.group(1))] = mt.group(2).strip()
    if 'lever SNH (fn4 pp_snap_head ' in l:
        snh.append(l.split('Z I ', 1)[-1].strip())
    if 'kept home: a prefix restore ' in l:
        bgl.append(re.search(r"kept home: a prefix restore (\d+)", l).group(1))
    if 'lever RBG (fn4 pp_bg_restore ' in l and 'follow-up turns' in l:   # tp8 loop P67 (PREFILL round 74): the BG line's RBG part
        rbg.append(l.split('lever RBG (fn4 pp_bg_restore ', 1)[1].strip())
def q(v, p): v = sorted(v); return v[min(len(v) - 1, int(p * len(v)))] if v else float('nan')
def mean(v): return sum(v) / len(v) if v else float('nan')
print(f"{len(R)} prompts with the P65 split in the log" + ("" if R else " (an image before UPDATE 45?)"))
args = [a for a in sys.argv[2:] if a not in ('--p67', '--long', '--p70', '--p84')]
def whys(rs):
    w = {}
    for r in rs:
        for k, v in r['why'].items(): w[k] = w.get(k, 0) + v
    return ', '.join(f'{k} {v}' for k, v in sorted(w.items(), key=lambda kv: -kv[1])) or ('none' if any(r['p68'] for r in rs) else 'no P68 part (an image before UPDATE 46)')
for name in args:
    if name not in win or 'end' not in win[name]: print(name, 'no window in marks.jsonl'); continue
    rs = [r for r in R if win[name]['start'] <= r['t'] <= win[name]['end'] and r['chunks'] == 1 and r['lent'] <= 1]
    if not rs: print(f"{name}: no one-chunk prompt"); continue
    f = lambda k: f"{mean([r[k] for r in rs]):.1f} / {q([r[k] for r in rs], .5):.1f} / {q([r[k] for r in rs], .9):.1f}"
    pl = {}
    for r in rs: pl[min(r['plans'], 3)] = pl.get(min(r['plans'], 3), 0) + 1
    bi = {}
    for r in rs: bi[r['bgidle']] = bi.get(r['bgidle'], 0) + 1
    print(f"{name}: {len(rs)} one-chunk prompts ({mean([r['tok'] for r in rs]):.0f} tokens); ms mean / p50 / p90: wait {f('wait')}, its lane's first "
          f"plan {f('home')}, any decode lane's first plan {f('any')}; plan -> token p50 {q([r['p2t'] for r in rs], .5):.0f}; admitted at its lane's "
          f"plan 1 / 2 / 3+: {pl.get(1, 0)} / {pl.get(2, 0)} / {pl.get(3, 0)}; BG lanes idle at arrival {dict(sorted(bi.items()))}; taken by WST "
          f"{sum(r['taken'] for r in rs)}; whys (plans, tp8 loop P68): {whys(rs)}" +
          (f"; admitted by lever LBA (tp8 loop P86) {sum(r['lba'] for r in rs)}: their wait mean "
           f"{mean([r['wait'] for r in rs if r['lba']]):.1f} ms vs the others' {mean([r['wait'] for r in rs if not r['lba']]):.1f}" if any(r['lba'] for r in rs) else "") +
          (f"; admitted ahead by lever SRB (tp8 loop P87) {sum(r['srb'] for r in rs)}: their wait mean "
           f"{mean([r['wait'] for r in rs if r['srb']]):.1f} ms vs the others' {mean([r['wait'] for r in rs if not r['srb']]):.1f}" if any(r['srb'] for r in rs) else ""))
    if '--long' in sys.argv:
        ls = [r for r in R if win[name]['start'] <= r['t'] <= win[name]['end'] + 30 and (r['chunks'] >= 2 or r['lent'] >= 2)]
        if ls:
            print(f"  {name} long: {len(ls)} prompts of >= 2 chunks ({mean([r['tok'] for r in ls]):.0f} tokens): wait mean {mean([r['wait'] for r in ls]):.0f} ms, "
                  f"plan -> token mean {mean([r['p2t'] for r in ls]):.0f} ms, admitted at its lane's plan mean {mean([r['plans'] for r in ls]):.1f}; "
                  f"whys (plans): {whys(ls)}" +
                  (f"; lever SRB (tp8 loop P87): admitted ahead {sum(r['srb'] for r in ls)} (wait mean {mean([r['wait'] for r in ls if r['srb']]):.0f} ms), "
                   f"plans sat out for a shorter prompt {sum(r['srb_out'] for r in ls)} over {sum(1 for r in ls if r['srb_out'])} prompts"
                   if any(r['srb'] or r['srb_out'] for r in ls) else ""))
for w in wst[-1:]: print('run-end:', w)
for w in lba[-1:]: print('run-end:', w)   # tp8 loop P86
for w in srb[-1:]: print('run-end:', w)   # tp8 loop P87
if '--p67' in sys.argv:
    print(f"P67: {len(P67)} prompts with a P67 part (kept home for a prefix restore / cone replay, or lent with the restore: lever RBG); the BG "
          f"line's last 'kept home: a prefix restore' = {bgl[-1] if bgl else 'none'}; its last RBG part: {rbg[-1] if rbg else 'none'}")
    for t, rid, tok, ch, p2t, wait, kr, kc, lr in P67:
        print(f"  {t} request {rid}: {tok} tokens, {ch} chunk(s), plan -> first token {p2t:.1f} ms, at the scheduler {wait:.1f} ms; kept home: {kr} restore / {kc} cone-replay chunk(s); lent with the restore (RBG): {lr}")
if '--p70' in sys.argv:
    print(f"P70: {len(P70)} follow-up turns' lines (P67 part); run-end: {snh[-1] if snh else 'no lever SNH line'}")
    for name in args:
        if name not in win or 'end' not in win[name]: continue
        rs = [r for r in P70 if win[name]['start'] - 1 <= r['t'] <= win[name]['end'] + 5]
        if not rs: print(f"  {name}: no follow-up turn"); continue
        g = lambda v: f"{mean(v):.0f} / {q(v, .5):.0f} / {q(v, .9):.0f}" if v else "-"
        hh = [r for r in rs if r['held'] > 0]; sv = [r for r in rs if r['saved'] > 0]
        print(f"  {name}: {len(rs)} turns, plan -> first token ms mean / p50 / p90 {g([r['p2t'] for r in rs])}; held for a commit {len(hh)} turns "
              f"({sum(r['held'] for r in hh)} plans, {sum(r['held_ms'] for r in hh):.0f} ms in all; their p2t {g([r['p2t'] for r in hh])}); saved by node "
              f"part {len(sv)} turns ({sum(r['saved'] for r in sv)} snapshots; their p2t {g([r['p2t'] for r in sv])})")
        # DECODE pre-review note (b): the part-1 save rides behind the head -- each held / saved-by-part turn's P7 chunk line
        # (rows@context: idle before | head ms, idle before | tail ms), to read the head after a snap_head step
        for r in [r for r in rs if r['held'] or r['saved']][:8]:
            print(f"    request {r['rid']}: {r['tok']} tokens, {r['chunks']} chunk(s), p2t {r['p2t']:.0f} ms, held {r['held']} plans / {r['held_ms']:.0f} ms, saved by part {r['saved']}; P7: {TL.get(r['rid'], 'no timeline line')}")
        for ch in sorted({min(r['chunks'], 4) for r in rs}):
            x = [r for r in rs if min(r['chunks'], 4) == ch]
            print(f"    {ch}{'+' if ch == 4 else ''} chunk(s): {len(x)} turns, p2t {g([r['p2t'] for r in x])}; held {sum(1 for r in x if r['held'])}, saved by part {sum(1 for r in x if r['saved'])}")
if '--p84' in sys.argv:   # tp8 loop P84: the bypass bound per cell
    heads = ('no card', 'budget (nothing admitted)', 'budget (after an admission)', "a restore's wait", 'the pool', 'other')
    for name in args:
        if name not in win or 'end' not in win[name]: continue
        for kind, sel in (('one-chunk', lambda r: r['chunks'] == 1 and r['lent'] <= 1), ('long', lambda r: r['chunks'] >= 2 or r['lent'] >= 2)):
            rs = [r for r in R if win[name]['start'] <= r['t'] <= win[name]['end'] + 30 and sel(r) and r['p84']]
            if not rs: print(f"P84 {name} {kind}: no prompt with a P84 part (an image before UPDATE 62?)"); continue
            def bound(r, keys):
                f = [r['p84'][k] for k in keys if r['p84'][k] >= 0]
                return min([r['wait']] + f)
            g = lambda v: f"{mean(v):.0f} / {q(v, .5):.0f} / {q(v, .9):.0f}"
            w = [r['wait'] for r in rs]
            arms = (('behind', ('bfirst',)), ('behind+lent', ('lfirst',)), ('hold (DST)', ('hfirst',)), ('any', ('bfirst', 'lfirst', 'hfirst')))
            hs = [sum(r['p84']['head'][i] for r in rs) for i in range(6)]
            print(f"P84 {name} {kind}: {len(rs)} prompts, rest mean {mean([r['p84']['rest'] for r in rs]):.0f} rows; wait ms mean / p50 / p90 {g(w)} "
                  f"(sum {sum(w) / 1000:.1f} s); behind plans {sum(r['p84']['beh'] for r in rs)} (room surely held the rest in {sum(r['p84']['bfit'] for r in rs)}, "
                  f"up to {sum(r['p84']['bup'] for r in rs)}; +lent {sum(r['p84']['lfit'] for r in rs)} / {sum(r['p84']['lup'] for r in rs)}), the heads: "
                  + ', '.join(f'{h} {n}' for h, n in zip(heads, hs) if n) + f"; hold plans {sum(r['p84']['hold'] for r in rs)} (room {sum(r['p84']['hfit'] for r in rs)}"
                  f" / {sum(r['p84']['hup'] for r in rs)})")
            for a, keys in arms:
                b = [bound(r, keys) for r in rs]
                print(f"    bound if seated at the first plan with room ({a}): wait mean / p50 / p90 {g(b)} ms (sum {sum(b) / 1000:.1f} s, "
                      f"{100.0 * (sum(b) - sum(w)) / max(1e-9, sum(w)):+.1f} %), prompts it would move {sum(1 for x, y in zip(b, w) if x < y)}")
