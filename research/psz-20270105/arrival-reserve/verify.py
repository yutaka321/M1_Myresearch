from pathlib import Path
import csv,gzip,statistics
D=Path(__file__).resolve().parent
def rd(p):
    with (gzip.open(p,'rt') if p.suffix=='.gz' else p.open()) as f:return list(csv.DictReader(f))
summary=rd(D/'results/summary.csv'); b=rd(D/'results/blocks.csv.gz');q=rd(D/'results/quality.csv')
assert len(b)==960 and len(q)==8 and len(summary)==8
for lev in ('quiet','down'):
    sub=[x for x in b if x['level']==lev]
    rr,=[x for x in summary if (x['level'],x['arm'])==(lev,'reserve')]
    assert len(sub)==480 and sum(float(x['true_remaining'])< -1e-13 for x in sub)==int(rr['over'])
    assert sum(float(x['scale'])<1-1e-12 for x in sub)==int(rr['scaled'])
    old=rd(D.parent/'negative-interior-echo/results/quality.csv')
    for who in ('0','1'):
        ref,=[x for x in old if (x['person'],x['level'],x['loc'],x['arm'])==(who,lev,'held','interval')]
        new,=[x for x in q if (x['person'],x['level'],x['loc'])==(who,lev,'held')]
        assert all(new[k]==ref[k] for k in ('source_sha256','target_sha256'))
        print(lev,who,'delta PESQ / SDR:',*[round(float(new[k])-float(ref[k]),6) for k in ('pesq_nb','sdr')])
a=['<svg xmlns="http://www.w3.org/2000/svg" width="820" height="320"><rect width="100%" height="100%" fill="white"/><g font-family="sans-serif" fill="#142736"><text x="20" y="28">Quiet development speech, -0.125 echo at 1 ms: 480 blocks</text><text x="20" y="52">Blue: actual cumulative overruns. Orange: extra drive reductions.</text>']
for i,r in enumerate(x for x in summary if x['level']=='quiet'):
    y=81+i*49;a.append(f'<text x="20" y="{y+12}">{r["arm"]}</text>')
    for j,(k,c) in enumerate([('over','#185e80'),('scaled','#d37d25')]):
        n=int(r[k]);a.append(f'<rect x="125" y="{y+14*j}" width="{n}" height="10" fill="{c}"/><text x="{132+n}" y="{y+10+14*j}" font-size="12">{n}</text>')
a.append('<path d="M125 282h480" stroke="black"/><text x="125" y="303">0</text><text x="310" y="303">Count of 32 ms blocks</text><text x="582" y="303">480</text></g></svg>')
(D/'results/comparison.svg').write_text('\n'.join(a))
