"""Causal full-trajectory comparison against the archived net-descent controller."""
from pathlib import Path
import sys,inspect
from importlib.util import spec_from_file_location,module_from_spec
import numpy as np
D=Path(__file__).resolve().parent
spec=spec_from_file_location('net',D.parent/'net-descent/run.py')
net=module_from_spec(spec);spec.loader.exec_module(net)
m,z=net.m,net.z
tol=1e-13

def pick(old,wn,un,a,off,window,cap,dark,lam,r,eta):
    v=(old@window.T).ravel(); power=v@v/z.N
    if power<=cap+tol:return None
    def cost(w,u):
        e=a@u+off
        return .5*((z.W*e)@e+lam*(r*np.sum(w*w)+(1-r)*np.sum((w-old)**2))+eta*(u@u)/z.N)
    used=cost(wn,un)
    if used<=cost(old,v)+tol:return None
    scale=np.sqrt(max(0.,cap)/power); wc=scale*old; uc=(wc@window.T).ravel()
    ed=(a@uc+off)[z.B:]; dz=ed@ed/z.B
    if dz<=dark+tol and uc@uc/z.N<=cap+tol and cost(wc,uc)<used-tol:
        return wc,uc,dz
    return None

def instrument():
    assert m.sha((m.prior/'bright.py').read_bytes())=='18b7a569c4c449eba0625b48f4f5c5746b98a68f871d5b4aac25d4d0bd4ce495'
    s=inspect.getsource(z.simulate)
    for a,b in [('correction(mode,pre,u,a,off,x[idx],direct,cap,dark,target)','correction(mode,pre,u,a,off,x[idx],direct,cap,dark,target,w,lam,r,eta,window)'),('        power=un@un/N','''        alt=pick(w,wn,un,a,off,window,cap,dark,lam,r,eta)
        if alt is not None:
            wn,un,d0=alt
            which,t='shrink',0.
            ec=(a@un+off)[:B]; ep=(a@u+off)[:B]
            pred=(ec@ec-ep@ep)/B
        power=un@un/N'''),('and diff<=1.e-12','and (which=="shrink" or diff<=1.e-12)')]:
        assert s.count(a)==1;s=s.replace(a,b)
    g=dict(z.__dict__,pick=pick);exec(compile(s,'<stream-shrink>','exec'),g)
    return g['simulate']

def main(data,out):
    z.check(data);out.mkdir()
    fn=instrument(); rows=[]; traces=[];old=m.readcsv(D.parent/'net-descent/results/series.csv')
    for sc,ref,ratio in [('down','btG2',1.),('quiet','btQ',.5)]:
        base=D.parent/'bright-tracking/results'/ref
        arc=m.readcsv(base/'blocks.csv.gz'); prior=m.readcsv(base/'summary.csv')
        for p in (0,1):
            for j in (20,21):
                raw,_,scale=z.signal(data,p,j,'down'); x=raw*ratio
                sh=[{k:float(t[k]) for k in ('output_power','control_dz')} for t in m.subset(arc,p,j,'base')]
                rec,b,sec=fn(x,'source',sh,net.gated)
                meta=dict(person=p,part=j,scenario=sc,method='stream',scale=scale*ratio)
                _,means,_=z.summarize(x,meta,rec,b,sec);z.add_metrics(means,rec)
                for t in b:
                    if t['limit']=='shrink':assert t['balance']>=-tol and t['dark_balance']>=-tol
                    traces.append(dict(scenario=sc,person=p,part=j,**{k:t[k] for k in ('block','limit','balance','dark_balance','after','before','control_dz')}))
                for q in means:
                    loc=q['loc'];pr,=[y for y in m.subset(prior,p,j,'source') if y['loc']==loc]
                    assert q['source_sha256']==pr['source_sha256'] and q['target_sha256']==pr['target_sha256']
                    assert min(q[k] for k in ['pesq_nb_n','sdr_n','si_n'])==8 and q['clip_samples']==0
                    ob,=[y for y in old if (y['scenario'],int(y['person']),int(y['part']),y['loc'],y['arm'])==(sc,p,j,loc,'net')]
                    st=net.stats(b,q,loc)
                    for arm,values,n in [('net',ob,0),('stream',st,sum(t['limit']=='shrink' for t in b))]:
                        rows.append(dict(scenario=sc,person=p,part=j,loc=loc,arm=arm,chosen=n,**{k:float(values[k]) for k in st}))
                print(sc,p,j,'OK',flush=True)
    assert len(traces)==960 and len(rows)==32
    m.writecsv(out/'blocks.csv',traces);m.writecsv(out/'series.csv',rows)
    summ=[]
    for sc in ('down','quiet'):
        for loc in ('control','held'):
            for arm in ('net','stream'):
                rr=[v for v in rows if (v['scenario'],v['loc'],v['arm'])==(sc,loc,arm)]
                summ.append(dict(scenario=sc,loc=loc,arm=arm,**{k:(sum if k in ['chosen','net_rises','limited','rises','corr_rises','rejected'] else np.mean)([v[k] for v in rr]) for k in rr[0] if k not in ('scenario','loc','arm','person','part')}))
    m.writecsv(out/'means.csv',summ)
if __name__=='__main__': main(Path(sys.argv[1]),Path(sys.argv[2]))
