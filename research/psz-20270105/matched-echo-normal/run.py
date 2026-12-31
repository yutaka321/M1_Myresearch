"""One matched normal-level development stream. Existing sample-FxLMS / dense RLS update unchanged."""
from pathlib import Path
from importlib.util import spec_from_file_location,module_from_spec
from datetime import datetime
import sys,inspect,csv,gzip,hashlib
import numpy as np
D=Path(__file__).resolve().parent
def load(name,path):
    s=spec_from_file_location(name,path); m=module_from_spec(s);s.loader.exec_module(m);return m
a=load('prior',D.parent/'arrival-frozen-speech/run.py')
f,p=a.f,a.p
sys.path[:0]=[str(D.parent/'speech-dynamics'), str(D.parent/'wall-tracking')]
ref=load('ref22',D.parent/'speech-dynamics/reference.py')
def reflected(h):
    h=h.copy().reshape(2*ref.M,ref.S,ref.N)
    assert not np.any(h[:,:,-8:])
    h[:,:,8:]+=f.G*h[:,:,:-8].copy()
    return h.reshape(2*ref.M,-1)
def run(data,out):
    assert f.G==-.125;f.z.check(data);out.mkdir()
    x,_,gain=p.widen(p.speech.source,T=p.T)(data/'recordings',0,33)
    x*=.75+.25*np.cos(np.pi*np.clip((np.arange(p.T)-30*f.N)/39.,0,1))
    prev=[r for r in csv.DictReader((a.D/'results/quality.csv').open()) if (r['person'],r['level'],r['arm'])==('0','down','reserve')]
    assert hashlib.sha256(x.tobytes()).hexdigest()==prev[0]['source_sha256']
    _,sh,_=p.simulator('base')(x,'base')
    code=inspect.getsource(ref.run)
    for old,new in [('range(120)','range(240)'),('paths=[operator(shift,a) for a in (0.,np.pi/M)]','drymat=[h,ht]; h,ht=map(reflected,drymat); drypaths,paths=zip(*(f.paths(shift,b) for b in (0.,np.pi/M)))'),('target[:,t]=mat[:M','target[:,t]=drymat[int(key=="held")][:M'),('abs((a@goal.ravel()+b@history)','abs((drypaths[int(key=="held")][0]@goal.ravel()+drypaths[int(key=="held")][1]@history)'),('19,59,79,119','0,19,59,119,179,239')]:
        assert code.count(old)==1,old
        code=code.replace(old,new)
    ns=dict(ref.__dict__,T=p.T,f=f,reflected=reflected);exec(code,ns)
    print('start',datetime.now().astimezone().isoformat(),flush=True)
    rec,b,t=ns['run'](x,'rls')
    pts,q,_=f.z.summarize(x,dict(person=0,part=33,scenario='down',method='fxrls',scale=gain),rec,b,t)
    cum=0.; outcum=0.;bb=[]
    for i,(v,base) in enumerate(zip(b,sh)):
        cum+=1.25*base['control_dz']-v['control_dz']
        outcum+=1.25*base['output_power']-v['output_power']
        bb.append(dict(block=i,dark_remaining=cum,output_remaining=outcum,path_error=v['path_error'],check=v['check'],min_denominator=v['min_denom']))
    assert len(bb)==240
    rows=[]
    for row,old in zip(q,prev):
        assert row['loc']==old['loc'] and row['source_sha256']==old['source_sha256'] and row['target_sha256']==old['target_sha256']
        assert row['clip_samples']==0 and row['pesq_nb_n']==row['sdr_n']==8
        for arm,entry in [('fxrls',row),('reserve',old)]:
            rows.append(dict(arm=arm,**{k:entry[k] for k in ['loc','pesq_nb','sdr','si','all_ac','all_dz','output','peak','source_sha256','target_sha256']}))
    extra=[dict(loc=r['loc'],seconds=t,**{k:r.get(k) for k in ('all_bz','start_ms','move_ms','peak','all_dz','max_l1','max_emit','clip_samples','stoi')}) for r in q]
    p.m.writecsv(out/'baseline-diagnostics.csv',extra)
    p.m.writecsv(out/'quality.csv',rows);p.m.writecsv(out/'blocks.csv',bb);p.m.writecsv(out/'points.csv',pts)
    print('dark overrun',sum(v['dark_remaining']< -1e-13 for v in bb),'output overrun',sum(v['output_remaining']< -1e-13 for v in bb), 'max_check',max(v['check'] for v in bb));print('end',datetime.now().astimezone().isoformat())
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
