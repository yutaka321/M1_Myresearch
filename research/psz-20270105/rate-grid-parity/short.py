"""Paired, shortened native development case. Not a replacement for a 7.68 s trial."""
from pathlib import Path
import sys,csv,warnings
import numpy as np
from scipy.signal import resample_poly
from pesq import pesq
from mir_eval.separation import bss_eval_sources
import check as c
def main(archive,out):
    print('start',c.clock(),flush=True)
    assert sys.argv[3]=='short-audit'
    hh,frames,raw=c.mod('native_short','native-rate-audit/check.py').probe(archive)
    assert hh=='3909a6c5ae93112518681fcbf0a74df43615a4f88bd6d5cd788775255296e3f6' and len(raw)==78336
    raw*=min(.075/np.sqrt(np.mean(raw**2)),.7/np.max(abs(raw)));rows=[]
    for fs,x in [(8000,resample_poly(raw,1,2,window=('kaiser',8.6))),(16000,raw)]:
        K=153;n=fs*32//1000;assert len(x)==n*K
        shadow,unprotected,gate=c.drivers(fs,len(x),'direct'); _,sh,_=shadow(x,'base');del _
        _,guard,_gate=c.drivers(fs,len(x)); mode='nb' if fs==8000 else 'wb'
        refhash=None
        for label,ctl,g in [('direct',unprotected,gate),('reserve',guard,_gate)]:
            rec,bb,t=ctl(x,'source',sh,g); assert len(bb)==K
            y,r=rec['held']; h=c.d(r);assert refhash is None or refhash==h;refhash=h
            peak=max(np.max(abs(a)) for a in (y,r,x));assert peak<1
            vals=[]
            for u,v in zip(r,y[:8]):
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore',FutureWarning)
                    vals.append([pesq(fs,u,v,mode),bss_eval_sources(u[None,:],v[None,:],compute_permutation=False)[0][0],c.p.speech.sisdr(u,v)])
            assert np.isfinite(vals).all()
            pe,sd,si=np.mean(vals,axis=0); ledger=np.cumsum([1.25*j['control_dz']-b['control_dz'] for j,b in zip(sh,bb)])
            assert np.max(abs(ledger-np.array([b['poly_true'] for b in bb])))<1e-13
            row=dict(fs=fs,mode=mode,arm=label,seconds=len(x)/fs,blocks=K,over=int(np.sum(ledger< -1e-13)),scaled=sum(b['drive_scale']<1.-1e-12 for b in bb),min_balance=min(ledger),held_pesq=pe,held_sdr=sd,held_si=si,held_ac=10*np.log10(np.mean(y[:8]**2)/np.mean(y[8:]**2)),held_leak_power=np.mean(y[8:]**2),output=np.mean([b['output_power'] for b in bb]),peak=peak,source_sha256=c.d(x),held_target_sha256=h)
            print(label,fs,row['over'],pe,sd,flush=True);rows.append(row)
    with out.open('x') as fp:
        w=csv.DictWriter(fp,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    print('end',c.clock(),flush=True)
if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]))
