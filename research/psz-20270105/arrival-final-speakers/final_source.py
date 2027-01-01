"""Final evaluation only: frozen preprocessing and reserved part 33. Development loader remains locked."""
import hashlib
import numpy as np
from scipy.io import wavfile
F=8000
T=240*256
def source(folder,person,part):
    labels=sorted({p.stem.split("_")[1] for p in folder.glob("*.wav")})
    assert len(labels)==6 and person in (4,5) and part==33
    idx=10+part
    items=[]
    data=[]
    length=0
    for k in range(40):
        digit=k%10
        take=idx+2*(k//10)
        f=folder/f"{digit}_{labels[person]}_{take}.wav"
        rate,x=wavfile.read(f)
        assert rate==F and x.dtype==np.int16 and x.ndim==1 and len(x)>80
        a=x.astype(float)/32768
        edge=np.sin(np.linspace(0,np.pi/2,40))**2
        a[:40]*=edge
        a[-40:]*=edge[::-1]
        data.extend((a,np.zeros(320)))
        items.append(dict(person=person,part=part,digit=digit,take=take,rate=rate,
             original_frames=len(x),start=length,used_frames=min(len(x),T-length),
             sha256=hashlib.sha256(f.read_bytes()).hexdigest()))
        length+=len(a)+320
        if length>=T:
            break
    assert length>=T
    x=np.concatenate(data)[:T]
    mult=min(.075/np.sqrt(np.mean(x*x)),.7/np.max(abs(x)))
    return x*mult,items,mult


