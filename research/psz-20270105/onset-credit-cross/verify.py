"""Check grouped counts independently from the analysis implementation. Regenerate diagram."""
import csv,itertools,statistics,math
from pathlib import Path
D=Path(__file__).resolve().parent
def read(path):
    with path.open(newline='') as f:return list(csv.DictReader(f))
def main():
    led=read(D/'results/ledger.csv'); c=read(D/'results/counts.csv'); q=read(D/'results/quality.csv')
    assert (len(led),len(c),len(q))==(1920,48,16)
    src=read(D.parent/'long-onset-audit/results/budget.csv')
    for p,l in itertools.product(('0','1'),('down','quiet')):
        def rows(a,n):return [x for x in a if x.get('person')==p and x.get('level')==l and x.get('onset')==n]
        raw,ramp=[rows(led,n) for n in ('original','ramp')]
        assert len(raw)==len(ramp)==240 and [x['allocation'] for x in raw]==[x['allocation'] for x in ramp]
        ref=[s for s in src if s['person']==p and s['level']==l and s['arm']=='omitted']
        for x,y in zip(raw,ref,strict=True):
            for k in ('block','true_remaining','est_remaining'):assert float(x[k])==float(y[k])
        for n,z in [('original',raw),('ramp',ramp)]:
            init=statistics.mean(float(v['allocation']) for v in raw[:5]); assert init>0
            assert [int(v['block']) for v in z]==list(range(240))
            for v in z:assert math.isclose(float(v['credit']),init,rel_tol=2e-15)
            for s in rows(c,n):
                sel={'all':z,'later':z[7:],'first224':z[:7]}[s['window']]
                inc=init if s['reserve']=='one' else 0.
                true=[v for v in sel if float(v['true_remaining'])+inc < -1.e-13]
                miss=[v for v in true if float(v['est_remaining'])+inc >= -1.e-13]
                assert [len(sel),len(true),len(miss)]==[int(s[k]) for k in ('blocks','true_blocks','missed_blocks')]
            for v in rows(q,n):assert int(v['clip_samples'])==0 and all(math.isfinite(float(v[k])) for k in ('pesq_nb','sdr','si','all_ac'))
    labs=['Original / zero','Original / +1','Ramp / zero','Ramp / +1']; parts=[]
    for j,(n,r) in enumerate(itertools.product(('original','ramp'),('zero','one'))):
        y=72+j*51;parts.append(f'<text x="8" y="{y+14}">{labs[j]}</text>')
        for i,l in enumerate(('down','quiet')):
            g=[v for v in c if (v['onset'],v['reserve'],v['level'],v['window'])==(n,r,l,'all')]
            for k,(m,color) in enumerate([('true_blocks','#237889'),('missed_blocks','#b94c15')]):
                count=sum(int(v[m]) for v in g);x=150+i*205; yy=y+k*17
                parts.append(f'<rect x="{x}" y="{yy}" width="{count*15}" height="12" fill="{color}"/><text x="{x+3+count*15}" y="{yy+11}">{count}</text>')
    svg='<svg xmlns="http://www.w3.org/2000/svg" width="570" height="310"><rect width="570" height="310" fill="white"/><g font-family="sans-serif" font-size="13"><text x="8" y="20">Cumulative dark-zone overrun: 2 streams, 480 blocks per level</text><text x="150" y="47">Normal level</text><text x="355" y="47">Quiet level</text>'+''.join(parts)+'<text x="8" y="284">Bar length: blocks (15 px = 1 block). Teal: true; orange: missed.</text><text x="8" y="302">+1 = external monitor credit (one mean opening block); not controller credit.</text></g></svg>'
    (D/'results/figure.svg').write_text(svg)
    print('verified 1920 ledger rows; 48 count strata; 16 quality rows; original 960 archived blocks identical')
if __name__=='__main__': main()
