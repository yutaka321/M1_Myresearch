"""Pair a native development excerpt with its anti-aliased half-rate copy.
Audit the existing array's direct and reflected propagation, not control performance.
Input: bounded gzip prefix of the OpenSLR 12 dev-clean archive. No audio is exported.
"""
import ast, csv, hashlib, io, json, subprocess, sys, tarfile
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
from scipy.signal import resample_poly
from scipy.sparse import csr_matrix
from pesq import pesq
D=Path(__file__).resolve().parent
def sha(b): return hashlib.sha256(b).hexdigest()
def probe(archive):
    with tarfile.open(archive,'r|gz') as t:
        for m in t:
            if not m.isfile() or not m.name.startswith('LibriSpeech/dev-clean/') or not m.name.endswith('.flac'): continue
            b=t.extractfile(m).read()
            info=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_streams','-of','json','-i','pipe:0'],input=b))['streams'][0]
            assert info['codec_name']=='flac' and int(info['sample_rate'])==16000 and info['channels']==1
            pcm=subprocess.check_output(['ffmpeg','-v','error','-i','pipe:0','-f','s16le','-acodec','pcm_s16le','pipe:1'],input=b)
            raw=np.frombuffer(pcm,dtype='<i2')
            if sys.argv[3]=='short-audit':
                assert len(raw)//512>60
                return sha(b),len(raw),raw[:(len(raw)//512)*512].astype('float64')/32768
            if len(raw)>=122880: return sha(b),len(raw),raw[:122880].astype('float64')/32768
    raise ValueError('No eligible member')
def op(fs,delay):
    file=D.parent/'path-diversity/speech.py'; tree=ast.parse(file.read_text())
    fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='operator')
    src=ast.get_source_segment(file.read_text(),fn)
    assert src.count('t=F*r/343')==1
    g=dict(np=np,csr_matrix=csr_matrix,S=10,M=8,F=fs,N=fs*32//1000,delay=delay)
    exec(src.replace('t=F*r/343','t=F*r/343+delay'),g)
    return g['operator']
def run(archive,out):
    print('start',datetime.now(timezone.utc).isoformat(),flush=True)
    h,frames,x=probe(archive); x*=min(.075/np.sqrt(np.mean(x*x)),.7/np.max(abs(x)))
    assert np.max(abs(x))<1
    rows=[]
    for fs,signal in [(16000,x),(8000,resample_poly(x,1,2,window=('kaiser',8.6)))]:
        n=fs*32//1000;lag=fs//1000;K=len(signal)//n;assert len(signal)==K*n
        past=np.zeros((10,n)); assembled=[]; maximum=0.;energy=0.
        for k in range(K):
            if k in (0,60):
                shift=.28 if k else 0
                a,b=op(fs,0)(shift,np.pi/8); c,d=op(fs,lag)(shift,np.pi/8)
                last=None
            u=np.zeros_like(past);u[0]=signal[k*n:(k+1)*n]
            dry=(a@u.ravel()+b@past.ravel()).reshape(16,n)
            echo=(c@u.ravel()+d@past.ravel()).reshape(16,n)
            err=np.max(abs(echo[:,lag:]-dry[:,:-lag]));maximum=max(maximum,float(err))
            if last is not None: maximum=max(maximum,float(np.max(abs(echo[:,:lag]-last))))
            last=dry[:,-lag:].copy(); y=dry-.125*echo
            assembled.append(y[8:].copy());energy+=np.mean(y[8:]**2);past=u
        yy=np.concatenate(assembled,axis=1);e0=np.mean(yy**2)
        assert maximum<1e-12 and abs(energy/K-e0)<1e-14
        mode='wb' if fs==16000 else 'nb'
        ident=float(pesq(fs,signal,signal,mode)); assert np.isfinite(ident) and ident>4
        rows.append(dict(fs=fs,source_frames_native=frames,source_flac_sha256=h,clip_frames=len(signal),block_samples=n,echo_samples=lag,movement_block=60,blocks=K,source_rms=float(np.sqrt(np.mean(signal**2))),source_peak=float(np.max(abs(signal))),held_dark_power_fixed_drive=float(e0),delay_identity_max_abs=maximum,block_power_difference=float(abs(energy/K-e0)),identity_pesq=ident,mode=mode))
    with out.open('x') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    print(rows);print('end',datetime.now(timezone.utc).isoformat())
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
