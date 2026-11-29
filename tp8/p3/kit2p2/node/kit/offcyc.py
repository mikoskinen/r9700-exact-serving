#!/usr/bin/env python3
# offcyc.py LEADER_RUN_DIR CELL... (tp8 loop PREFILL round 77, QUEUE P66) -- an OFF-CYCLE admission's bound, zero card: for each one-chunk
# fresh newcomer (the P65 split lines; no P67 part) its arrival (the line's time - plan -> first token - the wait), the first RADIANCE_LOG_STEPS
# step line of ANY lane after it (a leader-loop round that planned: an admission at the loop's rounds could act there = form (a)), the first
# step line of a DECODE lane (0 / 1) after it, and its wait; the newcomers with a BG lane idle at arrival (form (b): admitted at arrival).
# Lanes 2 / 3 = BG (BEST's --pp-lanes 4, RADIANCE_PP_BG_LANE=2). The line is printed at the first token's commit, so the arrival is that
# time's estimate (+- a few ms). Read-only.
import gzip, json, re, sys, bisect
from datetime import datetime, timezone
D=sys.argv[1]
def ts(s): return datetime.strptime(s[:26],'%Y-%m-%dT%H:%M:%S.%f').replace(tzinfo=timezone.utc).timestamp()
win={}
for l in open(D+'/marks.jsonl'):
    if l.strip():
        m=json.loads(l); win.setdefault(m['name'],{})[m['ev']]=m['t']
pat=re.compile(r"^(\S+)Z I lanes: request (\d+)'s prompt of (\d+) tokens: (\d+) chunk\(s\).*first chunk's plan to its first token ([0-9.]+) ms; at the scheduler ([0-9.-]+) ms.*BG lanes idle at its arrival (-?\d+)")
st=re.compile(r"^(\S+)Z I lane (\d) step (\d+) (\w+) n_seq=(\d+) n_tok=(\d+)")
R=[]; S={0:[],1:[],2:[],3:[]}; SA=[]
for l in gzip.open(D+'/engine-deepseek-p1.log.gz','rt',errors='replace'):
    m=st.match(l)
    if m:
        t=ts(m.group(1)); ln=int(m.group(2)); S[ln].append(t); SA.append(t); continue
    m=pat.match(l)
    if m:
        t=ts(m.group(1)); p2t=float(m.group(5)); w=float(m.group(6))
        R.append(dict(t=t, arr=t-(p2t+w)/1000.0, tok=int(m.group(3)), ch=int(m.group(4)), wait=w, bgidle=int(m.group(7)), warm='tp8 loop P67' in l))
for k in S: S[k].sort()
SA.sort(); SD=sorted(S[0]+S[1])
def nxt(arr, a):
    i=bisect.bisect_right(arr, a); return (arr[i]-a)*1000 if i<len(arr) else None
mean=lambda v: sum(v)/len(v) if v else float('nan')
def pct(v,p):
    v=sorted(v); return v[min(len(v)-1,int(p*len(v)))] if v else float('nan')
for n in sys.argv[2:]:
    if n not in win or 'end' not in win[n]: print(n,'no window'); continue
    rs=[r for r in R if win[n]['start']<=r['arr']<=win[n]['end'] and r['ch']==1 and not r['warm']]
    a_any=[nxt(SA,r['arr']) for r in rs]; a_dec=[nxt(SD,r['arr']) for r in rs]
    a_any=[x for x in a_any if x is not None]; a_dec=[x for x in a_dec if x is not None]
    bi=[r for r in rs if r['bgidle']>0]
    bi_any=[nxt(SA,r['arr']) for r in bi]; bi_any=[x for x in bi_any if x is not None]
    print(f"{n}: {len(rs)} one-chunk fresh newcomers; wait mean/p50/p90 {mean([r['wait'] for r in rs]):.1f}/{pct([r['wait'] for r in rs],.5):.1f}/{pct([r['wait'] for r in rs],.9):.1f} ms; "
          f"next decode-lane step line {mean(a_dec):.1f}/{pct(a_dec,.5):.1f}/{pct(a_dec,.9):.1f}; next step line of ANY lane {mean(a_any):.1f}/{pct(a_any,.5):.1f}/{pct(a_any,.9):.1f}; "
          f"BG idle at arrival {len(bi)}: their wait {mean([r['wait'] for r in bi]):.1f}, next any-lane step line {mean(bi_any):.1f} ms")
