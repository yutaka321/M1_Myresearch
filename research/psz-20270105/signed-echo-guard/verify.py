"""Recompute group counts from the saved ledger and quality records."""
import csv,statistics,math,gzip
from pathlib import Path
D=Path(__file__).resolve().parent;R=D/'results'
def read(f):
    if f.suffix=='.gz':
        with gzip.open(f,'rt') as h:return list(csv.DictReader(h))
    with f.open() as h:return list(csv.DictReader(h))
def main():
    cur=read(R/'blocks.csv' if (R/'blocks.csv').exists() else R/'blocks.csv.gz')
    old=read(D.parent/'long-onset-audit/results/budget.csv');quality=read(R/'quality.csv');assert len(cur)==960 and len(quality)==16
    bars=[]
    for level in ['down','quiet']:
        l=[r for r in cur if r['level']==level]
        o=[r for r in old if r['level']==level and r['arm']=='omitted']
        for a in [o,l]:
            assert len(a)==480
            for i in ('0','1'):assert [int(r['block']) for r in a if r['person']==i]==list(range(240))
        below=lambda x:float(x)<-1e-13
        T=sum(below(r['truth']) for r in l)
        assert all(abs(float(r['eplus'])-float(r['truth']))<1e-13 and float(r['balance'])>=-1e-12 for r in l)
        p=sum(below(r['true_remaining']) for r in o)
        # Before the gate, would full drive break a hypothetical endpoint but not truth?
        fp=sum(below(r['unscaled_minus']) and not below(r['unscaled_plus']) for r in l)
        warn=sum(below(r['unscaled_minus']) or below(r['unscaled_plus']) for r in l)
        results=[len(l),p,T,sum(below(r['true_remaining']) and not below(r['est_remaining']) for r in o),sum(below(r['truth']) and not (below(r['emin']) or below(r['eplus'])) for r in l),warn,fp,sum(float(r['drive_scale'])<1.-1.e-10 for r in l),sum(int(r['feasible'])==0 for r in l)]
        print(level,'blocks baselineTrue signedTrue baselineMiss signedMiss fullWarn falseWarn scaled infeasible',results)
        bars.append((level,p,T))
        for arm in ['direct','signed']:
            q=[r for r in quality if (r['level'],r['arm'],r['loc'])==(level,arm,'held')];assert len(q)==2
            print(arm,*(round(statistics.mean(float(r[k]) for r in q),6) for k in ('pesq_nb','sdr','si','all_ac','seconds')))
    svg='<svg xmlns="http://www.w3.org/2000/svg" width="540" height="205"><rect width="100%" height="100%" fill="white"/><g font-family="sans-serif" font-size="15"><text x="10" y="22">True leakage-budget exceedances (per 480 blocks)</text>'
    for i,(level,b,c) in enumerate(bars):
        for j,(lbl,v,color) in enumerate([('direct',b,'#375b77'),('guard',c,'#13776a')]):
            y=47+70*i+24*j;svg+=f'<text x="10" y="{y+13}">{level} / {lbl}</text><rect x="125" y="{y}" width="{max(0,v*28)}" height="16" fill="{color}"/><text x="{131+v*28}" y="{y+13}">{v}</text>'
    (R/'comparison.svg').write_text(svg+'<text x="10" y="185">Two development streams, 8 kHz. Longer bar = more blocks.</text></g></svg>')
if __name__=='__main__':main()
