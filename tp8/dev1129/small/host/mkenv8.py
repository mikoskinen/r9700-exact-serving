#!/usr/bin/env python3
"""mkenv8.py OUT [K=V | -K ...] (track small 29.11.): the owner's gs-t8Z2 env (run-used deepseek.env, then its PPENV from the
START line: later keys win, as docker's -e after --env-file) + edits -> one env file."""
import sys, os, re
H = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(os.path.dirname(H), 'ref8')
out, edits = sys.argv[1], sys.argv[2:]
d = {}
for line in open(os.path.join(R, 'run-used/deepseek/deepseek.env')):
    line = line.rstrip('\n')
    if not line or line.startswith('#'): continue
    k, _, v = line.partition('=')
    d.pop(k, None); d[k] = (v if '=' in line else None)
for kv in open(os.path.join(R, 'ppenv.txt')).read().split():
    k, _, v = kv.partition('=')
    d.pop(k, None); d[k] = v
for e in edits:
    if e.startswith('-'): d.pop(e[1:], None); continue
    k, _, v = e.partition('='); d.pop(k, None); d[k] = v
with open(out, 'w') as f:
    for k, v in d.items(): f.write(k + '\n' if v is None else '%s=%s\n' % (k, v))
print('%d keys' % len(d))
