"""Rate-explicit propagation and adaptive block driver; frozen 8 kHz parity test."""
from pathlib import Path
from importlib.util import spec_from_file_location,module_from_spec
from functools import lru_cache
from types import SimpleNamespace
from datetime import datetime,timezone
import sys,csv,gzip,hashlib
import numpy as np
from scipy.sparse import vstack
D=Path(__file__).resolve().parent
def mod(name,path):
    spec=spec_from_file_location(name,D.parent/path); m=module_from_spec(spec);spec.loader.exec_module(m);return m
q=mod('archived','arrival-frozen-speech/run.py');op=mod('native','native-rate-audit/check.py').op
f,p,h=q.f,q.p,q.h;z=f.z; bind=p.widen
def provision(base):
    def apply(ops,past,new,rem):
        return base([(vstack((a,b),format='csr'),vstack((b,b*0.),format='csr')) for a,b in ops],past,new,rem)
    return apply
def drivers(fs,T,arm="interval"):
    assert fs in (8000,16000)
    N=fs*32//1000;B=N*z.M; K=T//N;assert K*N==T and K>60
    dry=lru_cache(None)(op(fs,0)); echo=lru_cache(None)(op(fs,fs//1000))
    @lru_cache(None)
    def paths(shift,theta):
        d=dry(shift,theta); e=echo(shift,theta)
        pos=tuple((a+.25*b).tocsr() for a,b in zip(d,e))
        return d,tuple((a+f.G/.25*(b-a)).tocsr() for a,b in zip(d,pos))
    @lru_cache(None)
    def ends(shift):
        return [tuple((a+g*b)[B:,:].tocsr() for a,b in zip(dry(shift,0.),echo(shift,0.))) for g in (-.25,.25)]
    W=np.repeat([1.,2.5],B)/(2*B)
    sg=z.step.__globals__; arg=dict(N=N,W=W)
    choose=bind(sg['choose'],**arg,gram=bind(sg['gram'],**arg),line_limit=bind(sg['line_limit'],N=N))
    step=bind(z.step,**arg,choose=choose,gram=bind(sg['gram'],**arg))
    vss=bind(z.parameters,track=bind(z.parameters.__globals__['track'],N=N))
    def params(x,method):
        return np.full(K,1e-4) if method=='base' else vss(x,method)
    keys=dict(**arg,T=T,B=B,operator=dry,step=step,parameters=params,range=lambda *v:range(K) if v==(120,) else range(*v))
    if fs==16000:
        class FFT:
            def rfft(self,a,n):
                assert n==8192
                return np.fft.rfft(a,2*n)
        class GridNP:
            fft=FFT()
            def __getattr__(self,key):return getattr(np,key)
        keys['np']=GridNP()
    shadow=bind(p.simulator('base'),**keys)
    guarded=bind(f.make(arm,827),**keys,paths=paths,endpoints=ends,project=provision(bind(h.project,B=B)))
    gate=bind(p.e.net.gated,z=SimpleNamespace(W=W,N=N),m=SimpleNamespace(correct=bind(p.e.net.m.correct,N=N,B=B)))
    return shadow,guarded,gate
def clock():return datetime.now(timezone.utc).isoformat()
def d(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def main(data,out):
    z.check(data); raw,_,gain=bind(p.speech.source,T=p.T)(data/'recordings',0,33)
    raw*=.75+.25*np.cos(np.pi*np.clip((np.arange(p.T)-30*f.N)/39.,0,1));x=raw*.5
    meta=dict(person=0,part=33,scenario='quiet',method='reserve',scale=gain*.5)
    t0=clock();print('start',t0,flush=True)
    base=h.project
    _,sh,_=p.simulator('base')(x,'base')
    h.project=provision(base)
    try: rec,rr,_=f.make('interval',827)(x,'source',sh,p.e.net.gated)
    finally:h.project=base
    print('frozen complete',clock(),flush=True)
    shadow,guard,gate=drivers(8000,len(x));_,ss,_=shadow(x,'base'); rc,bb,sec=guard(x,'source',ss,gate)
    _,qs,_=z.summarize(x,meta,rc,bb,sec)
    def select(rows):return [r for r in rows if (r['person'],r['level'],r['arm'])==('0','quiet','reserve')]
    with gzip.open(q.D/'results/blocks.csv.gz','rt') as fp:blk=select(csv.DictReader(fp))
    with (q.D/'results/quality.csv').open() as fp:qual={r['loc']:r for r in select(csv.DictReader(fp))}
    assert len(bb)==len(rr)==len(blk)==len(ss)==len(sh)==240
    total=0.; results=[]
    for i,(b,r,a,t,s) in enumerate(zip(bb,rr,blk,ss,sh)):
        assert all(t[k]==s[k] for k in ('output_power','control_dz'))
        total+=1.25*t['control_dz']-b['control_dz']
        assert b['drive_scale']==r['drive_scale']==float(a['scale']) and total==float(a['remaining'])
        assert abs(total-b['poly_true'])<1e-13 and b['lo']<=f.G<=b['hi'] and b['balance']>=-1e-12
    for v in qs:
        loc=v['loc'];o=qual[loc];assert v['clip_samples']==0
        pair=zip(rec[loc],rc[loc]);assert all(np.array_equal(y,w) for y,w in pair)
        nums='pesq_nb sdr si all_ac all_dz peak output'.split()
        assert all(v[k]==float(o[k]) for k in nums)
        assert all(v[k]==o[k] for k in ('source_sha256','target_sha256'))
        results.append(dict(fs=8000,blocks=len(bb),loc=loc,matched_scales=len(bb),matched_balances=len(bb),wave_max_abs=0.,target_max_abs=0.,all_output_sha256=d(rc[loc][0]),**{k:v[k] for k in nums+['source_sha256','target_sha256']}))
    with out.open('x') as fp:
        w=csv.DictWriter(fp,fieldnames=results[0]);w.writeheader();w.writerows(results)
    print('verified',results,'end',clock(),flush=True)
if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]))
