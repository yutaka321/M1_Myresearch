"""Recount archived cumulative dark-reserve episodes; no acoustic simulation."""
import csv, itertools, math, hashlib, sys
from pathlib import Path
from xml.sax.saxutils import escape

HERE=Path(__file__).resolve().parent
SRC=HERE.parent/'early-reflection-audit'/'results'
OUT=Path(sys.argv[1]) if len(sys.argv)>1 else HERE/'results'
OUT.mkdir(exist_ok=False,parents=True)
def read(p):
    with p.open(newline='') as f: return list(csv.DictReader(f))
def save(name,rows):
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n'); w.writeheader();w.writerows(rows)
def runs(x):
    return [(k,list(g)) for k,g in itertools.groupby(range(len(x)),key=x.__getitem__) if k]
EPS=1e-13
src=SRC/'budget.csv'
data=read(src); groups={}
for row in data:
    key=(row['scenario'],int(row['person']),int(row['part']),row['arm'])
    groups.setdefault(key,[]).append(row)
assert len(data)==1920 and len(groups)==16
expected={(r['scenario'],r['arm']):r for r in read(SRC/'counts.csv')}
episodes=[]; summary=[]; byseries=[]; segments=[]
for (sc,arm), ref in sorted(expected.items()):
    subset={k:rs for k,rs in groups.items() if (k[0],k[3])==(sc,arm)}
    assert len(subset)==4
    sums=dict(blocks=0,true_blocks=0,pred_blocks=0,miss_blocks=0,episodes=0,continuation_blocks=0,onset_misses=0,continuation_misses=0,fully_missed=0,delayed=0,recovered=0,max_length=0,miss_runs=0,miss_pre_move=0,miss_net_debit=0,miss_persistent_non_debit=0)
    for (s,p,part,a),rs in sorted(subset.items()):
        rs=sorted(rs,key=lambda r:int(r['block'])); assert [int(r['block']) for r in rs]==list(range(120))
        true=[float(r['true_remaining']) for r in rs]; pred=[float(r['pred_remaining']) for r in rs]
        assert all(math.isfinite(v) for v in true+pred)
        t=[v < -EPS for v in true]; e=[v < -EPS for v in pred]; miss=[v and not w for v,w in zip(t,e)]
        init=dict(scenario=s,arm=a,person=p,part=part)
        d={k:0 for k in sums};d.update(blocks=120,true_blocks=sum(t),pred_blocks=sum(e),miss_blocks=sum(miss),miss_runs=len(runs(miss)),miss_pre_move=sum(miss[:60]))
        for _,runs_ in runs(miss):
            segments.append(dict(**init,start=runs_[0],end=runs_[-1],blocks=len(runs_),ms=32*len(runs_)))
        for i,v in enumerate(miss):
            if v:
                if true[i]-(true[i-1] if i else 0)<-EPS: d['miss_net_debit']+=1
                else: d['miss_persistent_non_debit']+=1
        for _,r in runs(t):
            i,j=r[0],r[-1]; hits=[n for n in r if e[n]]; n=len(r)
            d['episodes']+=1;d['max_length']=max(d['max_length'],n);d['continuation_blocks']+=n-1
            d['onset_misses']+=int(not e[i]);d['continuation_misses']+=sum(miss[k] for k in r[1:])
            d['fully_missed']+=int(not hits);d['delayed']+=int(bool(hits) and hits[0]>i);d['recovered']+=int(j+1<len(t))
            episodes.append(dict(**init,start=i,end=j,blocks=n,ms=32*n,missed_blocks=sum(miss[k] for k in r),predicted_at_start=int(e[i]),first_detect_block=hits[0] if hits else '',delay_ms=32*(hits[0]-i) if hits else '',recovered_at=j+1 if j+1<len(t) else '',start_true=true[i],min_true=min(true[k] for k in r)))
        byseries.append(dict(**init,**d))
        for k in d: sums[k]=max(sums[k],d[k]) if k=='max_length' else sums[k]+d[k]
    for k,original in [('blocks','blocks'),('true_blocks','truth'),('pred_blocks','estimated'),('miss_blocks','missed')]: assert sums[k]==int(ref[original])
    assert sums['episodes']+sums['continuation_blocks']==sums['true_blocks']
    assert sums['onset_misses']+sums['continuation_misses']==sums['miss_blocks']
    assert sums['miss_net_debit']+sums['miss_persistent_non_debit']==sums['miss_blocks']
    summary.append(dict(scenario=sc,arm=arm,**sums))
save('summary.csv',summary);save('true_episodes.csv',episodes);save('series.csv',byseries);save('missed_spans.csv',segments)
# Independent edge-count check across whole series, without grouping runs.
for row in byseries:
    key=(row['scenario'],row['person'],row['part'],row['arm'])
    xx=sorted(groups[key],key=lambda r:int(r['block']))
    bits=[float(x['true_remaining']) < -EPS for x in xx]
    edges=[i for i,v in enumerate(bits) if v and not (i and bits[i-1])]
    assert len(edges)==row['episodes'] and sum(bits)-len(edges)==row['continuation_blocks']
    assert sum(not(float(xx[i]['pred_remaining']) < -EPS) for i in edges)==row['onset_misses']
svg=['<svg xmlns="http://www.w3.org/2000/svg" width="730" height="265" viewBox="0 0 730 265"><rect width="100%" height="100%" fill="white"/><g font-family="sans-serif" fill="#17232c"><text x="20" y="26" font-size="17">True cumulative-budget overruns: onset vs continuation</text><text x="20" y="50" font-size="13">8 kHz, 32 ms/block; each row = 4 development sequences x 120 blocks</text>']
for ix,r in enumerate(summary):
    y=70+ix*34; on=r['episodes'];ct=r['continuation_blocks'];level='Normal' if r['scenario']=='down' else 'Quiet'
    svg.append(f'<text x="20" y="{y+13}" font-size="14">{level}, {r["arm"]}</text><rect x="180" y="{y}" width="{34*on}" height="17" fill="#236989"/><rect x="{180+34*on}" y="{y}" width="{34*ct}" height="17" fill="#e49a35"/><text x="{188+34*(on+ct)}" y="{y+13}" font-size="13">{on} onsets + {ct} continuations</text>')
svg+=['<path d="M180 207H520" stroke="#232323"/>']+[f'<text x="{180+n*34}" y="222" text-anchor="middle" font-size="12">{n}</text>' for n in range(0,11,2)]+['<text x="350" y="247" text-anchor="middle" font-size="14">True over-budget blocks (count)</text></g></svg>']
(OUT/'onsets.svg').write_text(''.join(svg)+'\n')
print('Verified source SHA256',hashlib.sha256(src.read_bytes()).hexdigest(),'rows',len(data),'trajectories',len(groups))
