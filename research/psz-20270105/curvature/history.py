"""Independent prefix-energy check and paired input-history intervention."""
import csv
import sys
from pathlib import Path
import numpy as np
from scipy.signal import butter, sosfilt
from probe import SEEDS, table

N = 128
sos = butter(6, [100,1000], fs=4000, btype="bandpass", output="sos")


def path_coeffs(rows, position):
    def xyz(kind):
        return np.array([[float(r[c+"_m"]) for c in "xyz"] for r in rows
                         if r["kind"]==kind and int(r["position"])==position])
    distance = np.linalg.norm(xyz("control")[:,None,:]-xyz("speaker")[None,:,:],axis=-1)
    tau = distance*4000/343
    d = np.floor(tau).astype(int)
    L = N-d
    assert L.min() > 1
    # Sum the three products separately, accounting for truncation of both paths.
    w = np.repeat([1.,2.5],8)[:,None]/(16*N)
    a = (1-(tau-d))/(4*np.pi*distance)
    b = (tau-d)/(4*np.pi*distance)
    return L, w*a*a, w*b*b, 2*w*a*b, d


def diagonal(x, paths):
    # x is [127 earlier samples, N current samples]. Each prefix starts at emission 0.
    X = np.lib.stride_tricks.sliding_window_view(x, N)[::-1]
    L, aa, bb, ab, _ = paths
    E = np.cumsum(X*X,axis=1)
    R = np.cumsum(X[:,1:]*X[:,:-1],axis=1)
    terms = aa*E[:,L-1]+bb*E[:,L-2]+ab*R[:,L-2]
    return terms.sum(axis=1).T + 1e-4


def run(src, out):
    out.mkdir(exist_ok=False)
    with (src/"coordinates.csv").open() as f:
        coords = list(csv.DictReader(f))
    paths=[path_coeffs(coords,p) for p in (0,1)]
    traces=np.load(src/"traces.npz")
    worst=0.
    for seed in SEEDS:
        x=sosfilt(sos,np.random.default_rng(seed).standard_normal(120*N))
        padded=np.pad(x,(N-1,0))
        profiles=np.stack([diagonal(padded[i*N:i*N+2*N-1],paths[i>=60]) for i in range(120)])
        worst=max(worst,abs(profiles-traces[f"diag_{seed}"]).max())
    assert worst <= 1e-12
    print("independent max abs error",worst)
    gains={"no_history":(0,1),"continuous":(1,1),"past_x2":(2,1),"present_x2":(1,2)}
    samples=[]
    combined=[]
    for pos,path in enumerate(paths):
        print("position",pos,"integer delay range",path[-1].min(),path[-1].max())
        for label,(prev,now) in gains.items():
            pairs=[]
            for seed in range(260001,260065):
                # Warm up the bandpass before splitting. Only the specified side changes.
                x=sosfilt(sos,np.random.default_rng(seed).standard_normal(1024+2*N-1))[1024:]
                x[:N-1]*=prev
                x[N-1:]*=now
                h=diagonal(x,path)
                first, last = h[:,0].mean(), h[:,-1].mean()
                if not prev:
                    assert np.all(h[:,-1]==1e-4)
                pairs.append([first,last])
                samples.append(dict(seed=seed,position=pos,condition=label,first=first,last=last))
            head,tail=np.array(pairs).T
            gap=tail-head
            row=dict(position=pos,condition=label,n=len(gap),tail_wins=int(sum(gap>1e-12)),
                     first=head.mean(),last=tail.mean(),mean_gap=gap.mean(),sd_gap=gap.std(ddof=1))
            combined.append(row)
            print(pos,label,row["tail_wins"],"of",len(gap),"mean",head.mean(),tail.mean())
    table(out/"history.csv",samples)
    table(out/"paired.csv",combined)


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
