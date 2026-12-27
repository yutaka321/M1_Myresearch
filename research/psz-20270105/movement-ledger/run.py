"""Counterfactual output ledger at the location change; not a deployable controller."""
import csv,gzip,hashlib,inspect,sys,time,json,platform,importlib.metadata as md
from datetime import datetime,timezone
from pathlib import Path
from statistics import mean
D=Path(__file__).resolve().parent
prior=D.parent/'bright-tracking'
sys.path.insert(0,str(prior))
from guarded import correct
import bright as z
from ablate import Switch
import numpy as np
def sha(data):return hashlib.sha256(data).hexdigest()
def arrhash(a):return sha(np.ascontiguousarray(a).tobytes())
def readcsv(path):
    op=gzip.open if path.suffix=='.gz' else open
    with op(path,'rt') as f:return list(csv.DictReader(f))
def writecsv(path,rows):
    with open(path,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def subset(rows,p,j,m):
    return [r for r in rows if int(r['person'])==p and int(r['part'])==j and r['method']==m]
def instrument():
    assert sha((prior/'bright.py').read_bytes())=='18b7a569c4c449eba0625b48f4f5c5746b98a68f871d5b4aac25d4d0bd4ce495'
    s=inspect.getsource(z.simulate)
    def sub(a,b):
        nonlocal s
        assert s.count(a)==1
        s=s.replace(a,b)
    sub('correction=correct):','correction=correct, ledger_limit=None, audit=None):')
    sub('        if i in (0,60):','''        if i==60:
            audit['checkpoint']={'w':arrhash(w),'past':arrhash(past),'source_history':arrhash(history),'dark':float(dark),'original_balance':float(balance)}
            if ledger_limit is not None:
                balance=min(balance,max(0.,ledger_limit))
            audit['available']=float(balance)
        if i in (0,60):''')
    sub('        table.append(row)',"""        audit['trace'].append((arrhash(wn),arrhash(un),float(wn[5,0]),float(np.linalg.norm(wn-w))))
        table.append(row)""")
    g=dict(z.__dict__,arrhash=arrhash)
    exec(compile(s,'<instrumented bright.simulate>','exec'),g)
    return g['simulate']
def main(data,out):
    assert not out.exists()
    out.mkdir()
    start=datetime.now(timezone.utc).isoformat()
    tic=time.monotonic()
    simulate=instrument()
    z.check(data)
    series=[];trace=[];checkpoints=[];origerr=0.
    for sc,ref,test,ratio in [('down','btG2','btEarly',1.),('quiet','btQ','btQuiet',.5)]:
        arc=prior/'results'
        old=readcsv(arc/ref/'blocks.csv.gz')
        published=readcsv(arc/test/'summary.csv')
        for p in (0,1):
            for j in (20,21):
                raw,_,scale=z.signal(data,p,j,'down')
                x=raw*ratio
                shadow=[{k:float(t[k]) for k in ('output_power','control_dz')} for t in subset(old,p,j,'base')]
                budget=float(subset(old,p,j,'source')[59]['balance']);assert len(shadow)==120
                for name,limit in [('intact',None),('reduced',budget)]:
                    audit={'trace':[]}
                    rec,b,sec=simulate(x,'late',shadow,Switch(),ledger_limit=limit,audit=audit)
                    if limit is None:refaudit=audit;refrecords=rec;rtab=b
                    else:
                        assert audit['checkpoint']==refaudit['checkpoint'] and audit['trace'][:60]==refaudit['trace'][:60]
                        for loc in rec:assert np.array_equal(rec[loc][0][:,:60*z.N],refrecords[loc][0][:,:60*z.N])
                    cp=audit['checkpoint']
                    checkpoints.append(dict(scenario=sc,person=p,part=j,arm=name,**cp,available=audit['available'],s5_reference=budget))
                    debit=cp['original_balance']-audit['available'];assert debit>=0
                    cumout=np.cumsum([t['output_power'] for t in b]);cumref=1.25*np.cumsum([t['output_power'] for t in shadow])
                    residual=cumref-cumout;residual[60:]-=debit
                    assert np.max(np.abs(residual-np.array([t['balance'] for t in b])))<1e-12 and min(residual)>-1e-12
                    _,means,_=z.summarize(x,dict(person=p,part=j,scenario=sc,method=name,scale=scale*ratio),rec,b,sec)
                    z.add_metrics(means,rec)
                    for r in means:
                        loc=r['loc'];other=next(t for t in subset(published,p,j,'late') if t['loc']==loc)
                        assert all(r[k]==other[k] for k in ('source_sha256','target_sha256'))
                        if limit is None:
                            err=max(abs(float(r[k])-float(other[k])) for k in ('pesq_nb','sdr','si','stoi','after_move_bz','all_ac','output'));origerr=max(origerr,err);assert err<1e-8,err
                        have=[t for t in b[60:] if t[loc+'_target']>r['all_target']*1e-4]
                        joint=sum(t[loc+'_ac'] is not None and t[loc+'_ac']>=8 and t[loc+'_bz']<=.35 for t in have)
                        keys='person part scenario method loc source_sha256 target_sha256 pesq_nb sdr si stoi all_ac all_dz output peak max_l1 max_emit clip_samples move_ms after_move_bz after_move_beta after_move_scale_loss after_move_residual pesq_nb_n sdr_n si_n'.split()
                        row={k:r[k] for k in keys}
                        row.update(joint=joint,active=len(have),limited=sum(t['kind']!='free' for t in b[60:]),rises=sum(t['after']>t['before']+1e-13 for t in b[60:]))
                        assert all(row[k]==8 for k in ('pesq_nb_n','sdr_n','si_n')) and row['clip_samples']==0
                        series.append(row)
                    for t,v in zip(b,audit['trace']):
                        trace.append(dict(scenario=sc,person=p,part=j,arm=name,block=t['block'],coeff_hash=v[0],emission_hash=v[1],tap_s5=v[2],delta_w=v[3],norm2=t['norm2'],balance=t['balance'],output=t['output_power'],constraint=t['kind'],gain=t['peak'],held_bz=t['held_bz'],control_bz=t['control_bz']))
                print(sc,p,j,'paired verified',flush=True)
                writecsv(out/'series.csv',series);writecsv(out/'checkpoints.csv',checkpoints)
    with gzip.GzipFile(filename=str(out/'trajectory.csv.gz'),mode='wb',mtime=0) as g:
        import io
        buf=io.StringIO();w=csv.DictWriter(buf,fieldnames=trace[0]);w.writeheader();w.writerows(trace);g.write(buf.getvalue().encode())
    aggregate=[]
    for sc in ('down','quiet'):
        for loc in ('control','held'):
            for arm in ('intact','reduced'):
                rr=[r for r in series if (r['scenario'],r['loc'],r['method'])==(sc,loc,arm)];assert len(rr)==4
                aggregate.append(dict(scenario=sc,loc=loc,arm=arm,**{k:mean(r[k] for r in rr) for k in 'pesq_nb sdr si stoi all_ac all_dz output after_move_bz after_move_beta after_move_scale_loss after_move_residual'.split()},**{k:sum(r[k] for r in rr) for k in ['joint','active','limited','rises']},converged=sum(r['move_ms'] is not None for r in rr)))
    writecsv(out/'means.csv',aggregate)
    print(json.dumps(dict(archive_max_error=origerr,series_rows=len(series),trajectory_rows=len(trace),runtime_s=time.monotonic()-tic),sort_keys=True))
    (out/'manifest.json').write_text(json.dumps(dict(start=start,end=datetime.now(timezone.utc).isoformat(),archive_max_error=origerr,base='2ebac284d240735a0748e727c87d27e31a6c7bef',python=platform.python_version(),packages={k:md.version(k) for k in ['numpy','scipy','pesq','mir_eval','pystoi']},script_sha256=sha(Path(__file__).read_bytes()),deterministic=True,blocks=len(trace)),indent=2)+'\n')
if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]))
