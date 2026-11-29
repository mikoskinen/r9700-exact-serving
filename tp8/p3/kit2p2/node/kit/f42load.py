import csv, collections, gzip, re, datetime, json, statistics as st
def passes(path):
    P = collections.defaultdict(list)
    for r in csv.reader(open(path)):
        if not r[6].isdigit(): continue
        P[int(r[0])].append((int(r[6]), int(r[7]), r[3], int(r[9])))
    out = []
    for p, rows in P.items():
        s = min(x[0] for x in rows); e = max(x[1] for x in rows)
        recv = sum(x[1]-x[0] for x in rows if "stage_recv" in x[2])
        recv_end = max((x[1] for x in rows if "stage_recv" in x[2]), default=None)
        out.append(dict(p=p, s=s, e=e, tape=rows[0][3], recv=recv, recv_end=recv_end))
    out.sort(key=lambda d: d["s"]); return out
def ppst(path):
    out = []
    for l in open(path):
        w = l.split()
        if len(w) == 5: out.append(dict(k=w[0], lane=int(w[1]), step=int(w[2]), t0=int(w[3]), t1=int(w[4])))
    return out
def steplines(path):
    out = {}
    for l in gzip.open(path, "rt", errors="replace"):
        m = re.match(r"(\S+)Z I lane (\d) step (\d+) (\w+) n_seq=(\d+) n_tok=(\d+)", l)
        if m: out[(int(m.group(2)), int(m.group(3)))] = (datetime.datetime.fromisoformat(m.group(1)[:26]).replace(tzinfo=datetime.timezone.utc).timestamp(), m.group(4), int(m.group(5)), int(m.group(6)))
    return out
