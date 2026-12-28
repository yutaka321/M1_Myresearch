"""Independent event and full-window aggregation of fixed series; re-render plot."""
from pathlib import Path
import csv, math
from itertools import groupby
from statistics import mean
D=Path(__file__).parent/'results'
def get(s):
    with (D/(s+'.csv')).open() as f:return list(csv.DictReader(f))
def save(s,rows):
    with (D/(s+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
b,q,series,src=map(get,['budget','quality','series','sources'])
assert len(b)==1920 and len(q)==16 and len(series)==8 and set(int(r['person']) for r in src)=={0,1}
assert all(int(r['take'])>=42 and int(r['rate'])==8000 for r in src)
ep=[];tot=[];means=[]
for s in series:
    v=[r for r in b if all(r[k]==s[k] for k in ('person','level','arm'))]
    assert [int(r['block']) for r in v]==list(range(240))
    tt=[float(r['true_remaining']) < -1.e-13 for r in v]
    pp=[float(r['est_remaining']) < -1.e-13 for r in v]
    misses=[t and not p for t,p in zip(tt,pp)]
    assert s['arm']!='matched' or tt==pp
    for flag,arr in [('true',tt),('miss',misses)]:
        groups=[list(g) for val,g in groupby(enumerate(arr),key=lambda z:z[1]) if val]
        for g in groups: ep.append(dict(person=s['person'],level=s['level'],arm=s['arm'],event=flag,start_ms=32*g[0][0],end_exclusive_ms=32*(1+g[-1][0]),blocks=len(g)))
        if flag=='true':
            assert len(groups)==int(s['episodes'])
            assert (32*(groups[-1][-1][0]+1) if groups else 0)==int(s['last_true_end_ms'])
    assert list(map(int,[s[k] for k in ('early_true','late_true','early_misses','late_misses')]))==[sum(tt[:5]),sum(tt[5:]),sum(misses[:5]),sum(misses[5:])]
for level in ('down','quiet'):
    for arm in ('matched','omitted'):
        ss=[s for s in series if s['level']==level and s['arm']==arm]
        tot.append(dict(level=level,arm=arm,early_blocks=10,late_blocks=470,**{k:sum(int(s[k]) for s in ss) for k in ('episodes','early_true','late_true','early_misses','late_misses')}))
        for loc in ('control','held'):
            u=[r for r in q if (r['scenario'],r['method'],r['loc'])==(level,arm,loc)]
            assert len(u)==2 and all(int(r['clip_samples'])==0 for r in u)
            for r in u:
                other,=[w for w in q if w['scenario']==level and w['method']!=arm and w['loc']==loc and w['person']==r['person']]
                assert all(r[k]==other[k] for k in ('source_sha256','target_sha256'))
            means.append(dict(level=level,arm=arm,loc=loc,**{k:mean(float(r[k]) for r in u) for k in ('pesq_nb','sdr','si','stoi','all_ac','all_dz','all_bz','max_l1','peak','output','seconds')}))
save('totals',tot);save('means',means)
if ep:save('episodes',ep)
# Timeline panels, zoom to first 320 ms and also explicitly mark any later intervals.
out=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 780 365" role="img"><title>Physical overrun and missed intervals</title><rect width="780" height="365" fill="white"/><g font-family="sans-serif" fill="#163248"><text x="18" y="24" font-size="18">When did the dark-zone budget run out?</text><text x="18" y="48" font-size="12">Omitted echo, two development speakers per level. Blue: physical overrun. Orange: missed by the model.</text>']
for i,(level,person) in enumerate((a,b) for a in ('down','quiet') for b in ('0','1')):
    y=87+i*48; out.append(f'<text x="18" y="{y+5}" font-size="13">{level} / {person}</text><path d="M120 {y}h520" stroke="#c7d2db"/>')
    for r in ep:
        if (r['level'],r['person'],r['arm'])!=(level,person,'omitted'):continue
        x=120+min(r['start_ms'],320)*1.6; w=1.6*(min(r['end_exclusive_ms'],320)-min(r['start_ms'],320)); c=('#205b91' if r['event']=='true' else '#cf681e')
        o=(-7 if r['event']=='true' else 1)
        if w:out.append(f'<rect x="{x}" y="{y+o}" width="{w}" height="6" fill="{c}"/>')
    late=[r for r in ep if (r['level'],r['person'],r['arm'])==(level,person,'omitted') and r['event']=='true' and r['end_exclusive_ms']>320]
    out.append(f'<text x="645" y="{y+4}" font-size="11">{len(late)} past 320 ms</text>')
for t in (0,80,160,240,320):out.append(f'<text x="{113+t*1.6}" y="278" font-size="12">{t}</text>')
out.append('<text x="240" y="304" font-size="13">Time from stream start (ms)</text><text x="18" y="338" font-size="12">32 ms blocks; complete records 7,680 ms. Counts are not independent risk estimates.</text></g></svg>')
(D/'timeline.svg').write_text('\n'.join(out)+'\n')
print('verified',len(b),'blocks,',len(q),'quality rows;',len(ep),'physical/miss intervals')
