"""Frozen second utterance, paired 8/16 kHz; no additional audio retrieval."""
from pathlib import Path
import csv,json,hashlib,subprocess,sys,tarfile
from types import SimpleNamespace
import numpy as np
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'rate-grid-parity'))
import short
c=short.c
def select(archive):
    with tarfile.open(archive,'r|gz') as t:
        first=None
        for m in t:
            if not m.isfile() or not m.name.startswith('LibriSpeech/dev-clean/') or not m.name.endswith('.flac'):continue
            buf=t.extractfile(m).read()
            h=hashlib.sha256(buf).hexdigest()
            if first is None:
                first=h;assert first=='3909a6c5ae93112518681fcbf0a74df43615a4f88bd6d5cd788775255296e3f6'
                continue
            if h==first:continue
            info=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_streams','-of','json','-i','pipe:0'],input=buf))['streams'][0]
            assert info['codec_name']=='flac' and int(info['sample_rate'])==16000 and info['channels']==1
            s=subprocess.check_output(['ffmpeg','-v','error','-i','pipe:0','-f','s16le','-acodec','pcm_s16le','pipe:1'],input=buf)
            a=np.frombuffer(s,dtype='<i2')
            if len(a)>=78336:return h,len(a),a[:78336].astype(float)/32768
    raise ValueError('no second eligible recording')
def run(archive,out):
    h,n,raw=select(archive);print('selected',h,n,flush=True)
    # Reuse the pinned estimator verbatim except for the predeclared input selector.
    src=(D.parent/'rate-grid-parity/short.py').read_bytes()
    assert hashlib.sha256(src).hexdigest()=='3f2cdec8498503d808046935286734c0ed4b0c47f15436e7eae1f8925d2863b1'
    src=src.decode().replace("c.mod('native_short','native-rate-audit/check.py').probe(archive)","(selected_hash,frames_native,selected_raw.copy())").replace("hh=='3909a6c5ae93112518681fcbf0a74df43615a4f88bd6d5cd788775255296e3f6'","hh==selected_hash")
    marker="            row=dict(fs=fs"
    assert src.count(marker)==1
    src=src.replace(marker,"            for k,b in enumerate(bb): blocks.append([fs,label,k,k*32,b['drive_scale'],ledger[k],b['control_dz'],np.mean((y[:8,k*n:(k+1)*n]-r[:,k*n:(k+1)*n])**2)])\n"+marker)
    g=dict(__name__='replay',selected_hash=h,frames_native=n,selected_raw=raw,blocks=[])
    exec(compile(src,'frozen-paired','exec'),g);g['main'](archive,out/'short.csv')
    with (out/'blocks.csv').open('x') as f:
        w=csv.writer(f);w.writerow(['fs','arm','block','start_ms','scale','true_balance','true_dark_power','held_bright_mse']);w.writerows(g['blocks'])
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
