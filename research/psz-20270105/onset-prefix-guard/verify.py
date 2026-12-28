"""Independently accumulate exact decimal quantities and verify public tables."""
from pathlib import Path
from decimal import Decimal as Q
import csv
d=Path(__file__).resolve().parent
def rows(p):
    with p.open(newline='') as f:return list(csv.DictReader(f))
src=rows(d.parent/'onset-credit-cross/results/ledger.csv')
out=d/'results'
tot=rows(out/'screen.csv')
eps=Q('1e-13'); F=Q('1.5625')
for s in tot:
    track=s['track'];level=s['level'];r=[t for t in src if (t['person'],t['level'],t['onset'])==(track,level,'original')][:60]
    allow=Q(0); z=[0]*5
    for t in r:
        allow+=Q(t['allocation']); tr=Q(t['true_remaining']); est=Q(t['est_remaining'])
        bound=allow-F*(allow-est)
        assert bound<=tr+eps
        T=tr < -eps;E=est < -eps;G=bound < -eps
        z=[i+int(j) for i,j in zip(z,(T,T and not E,T and not G,G and not T,G))]
    assert z==[int(s[k]) for k in ('true_over','nominal_missed','guard_missed','guard_false_alarm','guard_flags')]
e,=rows(out/'event.csv')
assert abs(Q(e['history_gap'])+Q(e['current_gap'])-Q(e['total_gap']))<Q('1e-20')
assert int(e['block'])==5
print('verified: four original tracks, 240 prefixes, one 160-192 ms deficit; no audio rendered')
