"""Development-only factorial state substitution at a known movement boundary."""
import sys,inspect,hashlib,csv,gzip,json
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'movement-ledger'))
import run as prev
z=prev.z
BT=prev.prior
src=inspect.getsource(z.simulate)
assert prev.sha((BT/'bright.py').read_bytes())=='18b7a569c4c449eba0625b48f4f5c5746b98a68f871d5b4aac25d4d0bd4ce495'
src=src.replace('correction=correct):','correction=correct,swap=None,donor=None,cap0=0.,cp=None):')
src=src.replace('        if i in (0,60):','''        if i==60:
            if swap=='capture': return (w.copy(),past.copy(),history.copy())
            assert np.array_equal(history,donor[2])
            balance=min(balance,max(0.,cap0))
            cp.update(dark=float(dark),cap=float(balance),old_w=arrhash(w),old_p=arrhash(past),source_history=arrhash(history))
            if swap[0]=='1': w=donor[0].copy()
            if swap[1]=='1': past=donor[1].copy()
            cp.update(new_w=arrhash(w),new_p=arrhash(past))
        if i in (0,60):''')
scope=dict(z.__dict__,arrhash=prev.arrhash)
exec(compile(src,'<state-cross>','exec'),scope); sim=scope['simulate']
data,out=map(Path,sys.argv[1:]);out.mkdir(exist_ok=False)
start=datetime.now(timezone.utc).isoformat()
prevres=D.parent/'movement-ledger'/'results'
baseline=prev.readcsv(prevres/'series.csv');basecp=prev.readcsv(prevres/'checkpoints.csv')
archive=prev.readcsv(prevres/'trajectory.csv.gz')
rows=[];cks=[];hist=[]
keys='pesq_nb sdr si stoi all_ac after_move_bz after_move_beta after_move_scale_loss after_move_residual joint limited rises'.split()
for sc,ref,ratio in [('down','btG2',1.),('quiet','btQ',.5)]:
 old=prev.readcsv(BT/'results'/ref/'blocks.csv.gz')
 for p in (0,1):
  for j in (20,21):
   raw,_,scale=z.signal(data,p,j,'down');x=raw*ratio
   shadow=[{k:float(t[k]) for k in ('output_power','control_dz')} for t in prev.subset(old,p,j,'base')]
   target=next(r for r in basecp if r['scenario']==sc and int(r['person'])==p and int(r['part'])==j and r['arm']=='reduced')
   donor=sim(x,'source',shadow,prev.correct,swap='capture')
   oldtraj=[r for r in archive if r['scenario']==sc and int(r['person'])==p and int(r['part'])==j and r['arm']=='reduced']
   assert len(oldtraj)==120
   for loc in ('control','held'):
    a=next(r for r in baseline if r['scenario']==sc and int(r['person'])==p and int(r['part'])==j and r['method']=='reduced' and r['loc']==loc)
    rows.append(dict(scenario=sc,person=p,part=j,arm='00',loc=loc,**{k:float(a[k]) for k in keys},first=float(oldtraj[60][loc+'_bz']),first5=np.mean([float(t[loc+'_bz']) for t in oldtraj[60:65]])))
   for swap in ('10','01','11'):
    cp={};rec,b,sec=sim(x,'late',shadow,prev.Switch(),swap,donor,float(target['s5_reference']),cp)
    assert cp['old_w']==target['w'] and cp['old_p']==target['past'] and cp['source_history']==target['source_history']
    assert abs(cp['dark']-float(target['dark']))<1e-15 and abs(cp['cap']-float(target['available']))<1e-15
    assert cp['new_w']==(prev.arrhash(donor[0]) if swap[0]=='1' else target['w']) and cp['new_p']==(prev.arrhash(donor[1]) if swap[1]=='1' else target['past'])
    cks.append(dict(scenario=sc,person=p,part=j,arm=swap,**cp))
    _,means,_=z.summarize(x,dict(person=p,part=j,scenario=sc,method=swap,scale=scale*ratio),rec,b,sec)
    z.add_metrics(means,rec)
    for r in means:
     loc=r['loc'];a=next(t for t in baseline if t['scenario']==sc and int(t['person'])==p and int(t['part'])==j and t['method']=='reduced' and t['loc']==loc)
     assert all(r[k]==a[k] for k in ('source_sha256','target_sha256')) and r['clip_samples']==0 and min(r[k] for k in ('pesq_nb_n','sdr_n','si_n'))==8
     have=[t for t in b[60:] if t[loc+'_target']>r['all_target']*1e-4]
     r.update(joint=sum(t[loc+'_ac'] is not None and t[loc+'_ac']>=8 and t[loc+'_bz']<=.35 for t in have),limited=sum(t['kind']!='free' for t in b[60:]),rises=sum(t['after']>t['before']+1e-13 for t in b[60:]))
     rows.append(dict(scenario=sc,person=p,part=j,arm=swap,loc=loc,**{k:r[k] for k in keys},first=b[60][loc+'_bz'],first5=np.mean([t[loc+'_bz'] for t in b[60:65]])))
    for t in b[60:]:hist.append(dict(scenario=sc,person=p,part=j,arm=swap,block=t['block'],norm2=t['norm2'],cap=t['balance'],held_nmse=t['held_bz'],control_nmse=t['control_bz'],gain=t['peak']))
   prev.writecsv(out/'series.csv',rows);prev.writecsv(out/'checkpoints.csv',cks);print(sc,p,j,flush=True)
prev.writecsv(out/'trace.csv',hist)
groups=[]
for sc in ('down','quiet'):
 for loc in ('held','control'):
  for arm in ('00','10','01','11'):
   rr=[r for r in rows if (r['scenario'],r['loc'],r['arm'])==(sc,loc,arm)];assert len(rr)==4
   groups.append(dict(scenario=sc,loc=loc,arm=arm,**{k:(sum if k in ('limited','joint','rises') else np.mean)([r[k] for r in rr]) for k in keys+['first','first5']}))
prev.writecsv(out/'means.csv',groups)
import matplotlib.pyplot as plt
f,ax=plt.subplots(1,3,figsize=(11,3.5),layout='constrained')
for a,key,lbl in zip(ax,('after_move_bz','pesq_nb','sdr'),('Post-movement NMSE','PESQ-NB (full)','SDR (dB; full)')):
 for sc in ('down','quiet'):
  rr=[r for r in groups if r['loc']=='held' and r['scenario']==sc];a.plot([r['arm'] for r in rr],[r[key] for r in rr],'o-',label=sc)
 a.set(xlabel='State (weights, emitted history)',ylabel=lbl);a.legend()
f.savefig(out/'factorial.png',dpi=140)
(out/'manifest.json').write_text(json.dumps(dict(start=start,end=datetime.now(timezone.utc).isoformat(),base='aa685119807dc271eb7a782e3135ee0704c7b61e',archive='movement-ledger/reduced',new_full_runs=24,donor_prefixes=8),indent=2))
