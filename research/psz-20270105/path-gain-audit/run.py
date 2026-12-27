"""Paired path-gain error test. Fixed physical reference, geometry and exogenous budget."""
from pathlib import Path
import sys,inspect,csv
from importlib.util import spec_from_file_location,module_from_spec
import numpy as np
D=Path(__file__).resolve().parent
sp=spec_from_file_location('net',D.parent/'net-descent/run.py')
net=module_from_spec(sp);sp.loader.exec_module(net)
z,m=net.z,net.m
def sim():
    assert m.sha((m.prior/'bright.py').read_bytes())=='18b7a569c4c449eba0625b48f4f5c5746b98a68f871d5b4aac25d4d0bd4ce495'
    s=inspect.getsource(z.simulate)
    changes=[
      ('        a,b=ctrl','''            gains=np.repeat(np.where(np.arange(S)%2==0,1.1,0.9),N)
            estimated=tuple(v.multiply(gains).tocsr() for v in ctrl)
        a,b=estimated'''),
      ('goal=direct+b@history','goal=ctrl[0]@source+ctrl[1]@history'),
      ('correction(mode,pre,u,a,off,x[idx],direct,cap,dark,target)','correction(mode,pre,u,a,off,x[idx],direct,cap,dark,target,w,lam,r,eta,window)'),
      ('        for key,data,reference in (("control",out,goal)', '''        truth=ctrl[0]@un+ctrl[1]@past
        row['pred_dz']=dz
        for key,data,reference in (("control",truth,goal)''')]
    for a,b in changes:
        assert s.count(a)==1,a
        s=s.replace(a,b)
    g=dict(z.__dict__);exec(compile(s,'<path mismatch>','exec'),g)
    return g['simulate']
def main(data,out):
    z.check(data);out.mkdir();fn=sim();rows=[];tr=[]
    old=m.readcsv(D.parent/'net-descent/results/series.csv')
    for sc,ref,ratio in [('down','btG2',1.),('quiet','btQ',.5)]:
        base=m.prior/'results'/ref
        archive=m.readcsv(base/'blocks.csv.gz'); original=m.readcsv(base/'summary.csv')
        for p in (0,1):
            for j in (20,21):
                raw,_,scale=z.signal(data,p,j,'down');x=raw*ratio
                sh=[{k:float(t[k]) for k in ('output_power','control_dz')} for t in m.subset(archive,p,j,'base')]
                assert len(sh)==120
                rec,blocks,sec=fn(x,'source',sh,net.gated)
                _,means,_=z.summarize(x,dict(person=p,part=j,scenario=sc,method='estimate',scale=scale*ratio),rec,blocks,sec)
                z.add_metrics(means,rec)
                allowed=used=pred=0.
                for i,(t,baseblock) in enumerate(zip(blocks,sh)):
                    allowed+=1.25*baseblock['control_dz'];used+=t['control_dz'];pred+=t['pred_dz']
                    assert abs((allowed-pred)-t['dark_balance'])<1.e-12
                    tr.append(dict(scenario=sc,person=p,part=j,block=i,predicted=t['pred_dz'],physical=t['control_dz'],budget=allowed,predicted_remaining=allowed-pred,physical_remaining=allowed-used))
                for q in means:
                    loc=q['loc'];orig,=[v for v in m.subset(original,p,j,'source') if v['loc']==loc]
                    assert all(q[k]==orig[k] for k in ('source_sha256','target_sha256')) and q['clip_samples']==0
                    assert min(q[k] for k in ('pesq_nb_n','sdr_n','si_n'))==8
                    arc,=[v for v in old if (v['scenario'],int(v['person']),int(v['part']),v['loc'],v['arm'])==(sc,p,j,loc,'net')]
                    for arm,stats in [('matched',arc),('mismatch',net.stats(blocks,q,loc))]:
                        rows.append(dict(scenario=sc,person=p,part=j,loc=loc,arm=arm,**{k:float(stats[k]) for k in ('pesq_nb','sdr','si','all_ac','all_dz','early','later','output','seconds')}))
    assert len(rows)==32 and len(tr)==960
    m.writecsv(out/'paired.csv',rows);m.writecsv(out/'budget.csv',tr)
    means=[]
    for sc in ('down','quiet'):
        for loc in ('control','held'):
            for arm in ('matched','mismatch'):
                q=[v for v in rows if (v['scenario'],v['loc'],v['arm'])==(sc,loc,arm)]
                assert len(q)==4
                means.append(dict(scenario=sc,loc=loc,arm=arm,**{k:np.mean([v[k] for v in q]) for k in list(q[0])[5:]}))
        v=[t for t in tr if t['scenario']==sc]
        print(sc, 'cumulative budget excess counts (model,truth,truth-only)',sum(t['predicted_remaining']<-1e-13 for t in v),sum(t['physical_remaining']<-1e-13 for t in v),sum(t['physical_remaining']<-1e-13 and t['predicted_remaining']>=-1e-13 for t in v))
    m.writecsv(out/'means.csv',means)
if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]))
