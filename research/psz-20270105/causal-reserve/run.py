"""Fixed causal fraction of residual output available to bright correction."""
from pathlib import Path
import csv, gzip, sys
from statistics import mean
from datetime import datetime,timezone
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'movement-ledger'))
# avoid collision with this entry point named run.py
from importlib.util import spec_from_file_location,module_from_spec
sp=spec_from_file_location('prior_ledger',D.parent/'movement-ledger/run.py')
m=module_from_spec(sp); sp.loader.exec_module(m)
z=m.z
import numpy as np

def guarded(mode,w,u,a,off,frame,direct,cap,dark,target):
    used=float(u@u/z.N)
    reduced=used+.5*max(0., cap-used)
    cand=m.correct('source',w,u,a,off,frame,direct,min(cap,reduced),dark,target)
    assert float(cand[1]@cand[1]/z.N)<=max(used,reduced)+1e-12
    return cand

def stats(b,r,loc):
    def val(t,key):return float(t[key])
    def window(lo,hi):
        field=loc+'_target'; q=[t for t in b[lo:hi] if val(t,field)>float(r['all_target'])*1e-4]
        return sum(val(t,loc+'_bz')*val(t,field) for t in q)/sum(val(t,field) for t in q)
    return dict(early=window(60,65),later=window(65,120),balance60=val(b[59],'balance'),limited=sum(t['kind']!='free' for t in b[60:]),rises=sum(val(t,'after')>val(t,'before')+1e-13 for t in b[60:]),**{k:float(r[k]) for k in 'after_move_bz pesq_nb sdr si stoi all_ac all_dz output peak max_l1 clip_samples'.split()})
def main(data,out):
    out.mkdir(); z.check(data)
    start=datetime.now(timezone.utc).isoformat()
    series=[]; traces=[]
    for sc,ref,ratio in [('down','btG2',1.),('quiet','btQ',.5)]:
        base=D.parent/'bright-tracking/results'/ref
        arc=m.readcsv(base/'blocks.csv.gz'); old=m.readcsv(base/'summary.csv')
        for p in (0,1):
            for j in (20,21):
                raw,_,scale=z.signal(data,p,j,'down'); x=raw*ratio
                baseb=m.subset(arc,p,j,'base'); src=m.subset(arc,p,j,'source')
                assert len(src)==len(baseb)==120
                shadow=[{k:float(t[k]) for k in ('output_power','control_dz')} for t in baseb]
                rec,b,sec=z.simulate(x,'source',shadow,guarded)
                meta=dict(person=p,part=j,scenario=sc,method='half',scale=scale*ratio)
                _,means,_=z.summarize(x,meta,rec,b,sec);z.add_metrics(means,rec)
                for r in means:
                    loc=r['loc']; prev,=[t for t in m.subset(old,p,j,'source') if t['loc']==loc]
                    assert r['source_sha256']==prev['source_sha256'] and r['target_sha256']==prev['target_sha256']
                    assert min(r[k] for k in ['pesq_nb_n','sdr_n','si_n'])==8 and r['clip_samples']==0
                    for name,bs,su in [('full',src,prev),('half',b,r)]:
                        series.append(dict(scenario=sc,person=p,part=j,loc=loc,arm=name,**stats(bs,su,loc)))
                for t in b: traces.append(dict(person=p,part=j,scenario=sc,**{k:t[k] for k in ['block','balance','t','kind','output_power','control_bz','held_bz','held_target','before','after','limit']}))
                m.writecsv(out/'series.csv',series)
                print(sc,p,j,'complete',flush=True)
    m.writecsv(out/'blocks.csv',traces)
    agg=[]
    for sc in ['down','quiet']:
        for loc in ['control','held']:
            for arm in ['full','half']:
                rr=[t for t in series if (t['scenario'],t['loc'],t['arm'])==(sc,loc,arm)]; assert len(rr)==4
                agg.append(dict(scenario=sc,loc=loc,arm=arm,**{k:(sum if k in ['limited','rises'] else mean)(t[k] for t in rr) for k in rr[0] if k not in ['scenario','person','part','loc','arm']}))
    m.writecsv(out/'means.csv',agg)
    print(start,datetime.now(timezone.utc).isoformat(),len(traces),'blocks')
if __name__=='__main__': main(Path(sys.argv[1]),Path(sys.argv[2]))
