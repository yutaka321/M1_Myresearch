import csv,gzip,statistics as S
from pathlib import Path
D=Path(__file__).resolve().parent
def read(f):
    with (f.open() if f.exists() and f.suffix!='.gz' else gzip.open(f if f.exists() else Path(str(f)+'.gz'),'rt')) as h:return list(csv.DictReader(h))
R=D/'results'; led=read(R/'blocks.csv'); q=read(R/'quality.csv')
assert len(led)==1920 and len(q)==32
bars=[]
for level in ['down','quiet']:
    for arm in ['direct','signed','past','oracle']:
        rows=[r for r in q if (r['level'],r['arm'],r['loc'])==(level,arm,'held')];assert len(rows)==2
        ms=[S.mean(float(r[k]) for r in rows) for k in ['pesq_nb','sdr','si','all_ac','output','seconds']]
        if arm=='direct':
            bs=[r for r in read(D.parent/'long-onset-audit/results/budget.csv') if r['arm']=='omitted' and r['level']==level]
            T=sum(float(r['true_remaining']) < -1e-13 for r in bs);count=0
        elif arm=='signed':
            bs=[r for r in read(D.parent/'signed-echo-guard/results/blocks.csv.gz') if r['level']==level]
            T=sum(float(r['truth']) < -1e-13 for r in bs);count=sum(float(r['drive_scale'])<1-1e-10 for r in bs)
        else:
            bs=[r for r in led if r['level']==level and r['arm']==arm]
            T=sum(float(r['truth']) < -1e-13 for r in bs);count=sum(float(r['scale'])<1-1e-10 for r in bs)
            for i in ['0','1']:
                per=[r for r in bs if r['person']==i]
                assert [int(r['block']) for r in per]==list(range(240))
                assert per[0]['mask']==('3' if arm=='past' else '2')
                assert all(a['nextmask']==b['mask'] for a,b in zip(per,per[1:]))
                first=next((int(r['block']) for r in per if r['mask']=='2'),None)
                print('first identified block, zero-based',level,arm,i,first)
        assert len(bs)==480
        print(level,arm,'overs',T,'scaled',count,'PESQ SDR SI AC output seconds',*[round(x,6) for x in ms])
        bars.append((level,arm,count))
svg='<svg xmlns="http://www.w3.org/2000/svg" width="570" height="260"><rect width="100%" height="100%" fill="white"/><g font-family="sans-serif" font-size="15"><text x="10" y="22">Blocks with drive reduction (out of 480 per level)</text>'
for i,(level,arm,c) in enumerate(bars):
    y=36+24*i;svg+=f'<text x="10" y="{y+13}">{level} / {arm}</text><rect x="130" y="{y}" width="{c*.77}" height="16" fill="#14685c"/><text x="{136+c*.77}" y="{y+13}">{c}</text>'
(R/'comparison.svg').write_text(svg+'<text x="10" y="247">Guard intervention only. Two development streams, 8 kHz.</text></g></svg>')
