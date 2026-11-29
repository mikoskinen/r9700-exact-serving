#!/usr/bin/env python3
# phold.py LEADER_RUN_DIR (tp8 loop PREFILL round 76, QUEUE P75) -- per marks.jsonl window: the short newcomers (< 8,000 tokens, not follow-up turns) whose
# lanes line names plans of their lane held by --prefill-interleave (tp8 loop P68 why "a prefill hold (--prefill-interleave) N", images from UPDATE 46 on):
# their count, plans, wait at the scheduler vs the others, their share of the window's wait, and the bound if they waited as the others. Read-only.
import gzip, json, re, sys
from datetime import datetime, timezone
D=sys.argv[1]
win={}
for l in open(D+'/marks.jsonl'):
    m=json.loads(l); win.setdefault(m['name'],{})[m['ev']]=m['t']
def ts(s): return datetime.strptime(s[:26],'%Y-%m-%dT%H:%M:%S.%f').replace(tzinfo=timezone.utc).timestamp()
pat=re.compile(r"^(\S+)Z I lanes: request (\d+)'s prompt of (\d+) tokens: (\d+) chunk\(s\) planned by its lane (-?\d+), (\d+) lent.*first token ([0-9.]+) ms; at the scheduler ([0-9.-]+) ms.*?; tp8 loop P65: its lane's first plan ([0-9.-]+) ms after its arrival, admitted at that lane's plan (\d+)")
R=[]
for l in gzip.open(D+'/engine-deepseek-p1.log.gz','rt',errors='replace'):
    m=pat.match(l)
    if m:
        why={}
        if '; tp8 loop P68: ' in l:
            body=l.split("; tp8 loop P68: its lane's plans that did not admit it: ",1)[-1].split(';',1)[0].strip()
            if body!='none':
                for part in body.split(', '):
                    k,_,v=part.rpartition(' ')
                    if v.isdigit(): why[k]=why.get(k,0)+int(v)
        R.append(dict(t=ts(m.group(1)),tok=int(m.group(3)),ch=int(m.group(4))+int(m.group(6)),p2t=float(m.group(7)),wait=float(m.group(8)),why=why,warm='tp8 loop P67' in l))
mean=lambda v: sum(v)/len(v) if v else float('nan')
K='a prefill hold (--prefill-interleave)'
for n in sorted(win):
    if 'end' not in win[n] or not n.startswith(('c','l')): continue
    rs=[r for r in R if win[n]['start']<=r['t']<=win[n]['end'] and r['tok']<8000 and not r['warm']]
    if not rs: continue
    ph=[r for r in rs if K in r['why']]; nh=[r for r in rs if K not in r['why']]
    tot=sum(r['wait'] for r in rs)
    print(f"{n}: {len(rs)} short newcomers; wait mean {mean([r['wait'] for r in rs]):.1f} ms; prefill-held {len(ph)} ({sum(r['why'][K] for r in ph)} plans) wait mean {mean([r['wait'] for r in ph]):.0f} ms; others {mean([r['wait'] for r in nh]):.1f} ms; held share of wait {sum(r['wait'] for r in ph)/max(tot,1)*100:.0f} %; bound (held -> others' mean) {mean([r['wait'] for r in nh] + [mean([r['wait'] for r in nh])]*len(ph)):.1f} ms")
