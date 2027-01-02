"""Rebuild figures and the three-arm comparison from frozen exports only."""
from pathlib import Path
import csv,gzip
from xml.etree import ElementTree as ET
D=Path(__file__).resolve().parent
P=D.parent
def rows(p):
    with (gzip.open(p,'rt') if p.suffix=='.gz' else p.open()) as f: return list(csv.DictReader(f))
q=rows(P/'arrival-frozen-speech/results/quality.csv')
b=rows(P/'arrival-frozen-speech/results/blocks.csv.gz')
summary=rows(P/'matched-echo-normal/results/level-comparison.csv')
result=[]
for level,label,ref in [('down','通常','matched-echo-normal'),('quiet','小','matched-echo-fxlms')]:
    rq=next(x for x in rows(P/ref/'results/quality.csv') if x['arm']=='fxrls' and x['loc']=='held')
    for arm,name in [('fxrls','参考'),('interval','区間'),('reserve','確保')]:
        r=rq if arm=='fxrls' else next(x for x in q if x['arm']==arm and x['loc']=='held' and x['level']==level and x['person']=='0')
        assert (r['source_sha256'],r['target_sha256'])==(rq['source_sha256'],rq['target_sha256'])
        if arm=='fxrls':
            over=int(next(x for x in summary if x['method']=='fxrls' and x['level']==('normal' if level=='down' else level))['over'])
        else:
            sub=[x for x in b if x['arm']==arm and x['level']==level and x['person']=='0']
            assert len(sub)==240
            over=sum(float(x['remaining']) < -1e-13 for x in sub)
        ms=('未到達' if arm=='fxrls' and level=='down' else '未集計')
        sec=(('267.89' if level=='down' else '294.49')+'¹' if arm=='fxrls' else f"{float(r['seconds']):.2f}²")
        result.append([label,name,str(over),f"{float(r['pesq_nb']):.3f}",*[f"{float(r[k]):.3f}" for k in ('sdr','si','all_ac')],f"{float(r['all_dz'])*1e7:.3f}",f"{float(r['peak']):.3f}",ms,sec])
table='|音量|方式|超過/240|PESQ NB|SDR dB|SI-SDR dB|AC dB|DZ ×10⁷|最大ゲイン|再収束|計時 s|\n|:--|:--|--:|--:|--:|--:|--:|--:|--:|:--|--:|\n'
for r in result: table+='|'+'|'.join(r)+'|\n'
(D/'comparison.md').write_text(table+'\n開発1人の同一7.68 s発話、1.92 s移動。各音量で入力・評価目標のハッシュを3方式間で照合。参考＝Zhao2022参考実装（予算なし、超過は事後採点）、区間＝現在のみ保護、確保＝次への到着分も保護。DZは未使用暗側の無次元平均二乗音圧×10⁷、ゲインはフィルタのピーク振幅（無次元）。全区間の未使用点音質と、制御点の累積超過を区別する。再収束は移動後の5連続判定、未到達は0秒ではない。¹標本ごとの経路推定・伝搬・評価点を含む。²ブロック制御側の元ログ秒で計時範囲が異なる。共通範囲での計算時間倍率・メモリ比較は未測定。\n')
s=rows(P/'integration-splits/splits.csv'); blocks=[int(next(x for x in s if x['split']==k and x['level']=='quiet' and x['arm']=='interval')['over']) for k in ('development','validation','final')]
assert blocks==[39,8,26] and all(int(x['blocks'])==480 and int(x['over'])==0 for x in s if x['level']=='quiet' and x['arm']=='reserve')
fig=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 750 350" role="img" aria-labelledby="title desc"><title id="title">小音量の暗側累積予算超過：区間法と到着分確保</title><desc id="desc">各群480連続ブロック。開発39対0、検証8対0、最終26対0。横軸は超過ブロック数、縦は各2話者の群。真値の暗側制御点で採点。</desc><rect width="750" height="350" fill="white"/><g font-family="sans-serif" fill="#14283f"><text x="20" y="36" font-size="22">暗側の累積予算を超えた32 msブロック</text><text x="20" y="65" font-size="15">小音量・8 kHz・反射 −0.125／既知 1 ms　各群2話者 × 240ブロック</text><text x="20" y="92" fill="#1a5287">青棒：区間法（現在のみ）</text><text x="360" y="92" fill="#893600">橙丸：到着分確保（3群とも0）</text>']
for i,(grp,n) in enumerate(zip(['開発別テイク','検証','最終'],blocks)):
    y=130+i*58
    fig.append(f'<text x="20" y="{y+12}">{grp}</text><rect x="158" y="{y-5}" width="{n*12}" height="17" fill="#1a5287"/><text x="{165+n*12}" y="{y+10}">{n}</text><circle cx="158" cy="{y+23}" r="5" fill="#a44600"/><text x="169" y="{y+28}" fill="#893600">0</text>')
for n in (0,10,20,30,40):
    x=158+12*n;fig.append(f'<path d="M{x} 285v6" stroke="#777"/><text x="{x}" y="310" text-anchor="middle">{n}</text>')
fig.append('<path d="M158 285h480" stroke="#777"/><text x="395" y="335" text-anchor="middle">超過ブロック数／各480（独立した事故数ではない）</text></g></svg>')
data=''.join(fig)+'\n';ET.fromstring(data);(D/'quiet.svg').write_text(data)
print('Verified 6 paired rows, raw hash/denominator checks and 3 plotted groups. No new acoustic trials.')
