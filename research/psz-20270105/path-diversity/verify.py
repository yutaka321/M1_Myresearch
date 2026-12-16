"""Check replay equality and an independent scalar delay / gain calculation."""
from pathlib import Path
from statistics import mean
import sys
import numpy as np
from speech import S,M,N,F,operator,save,read


def main(out,root):
    out.mkdir()
    result=[]
    for folder,other,name in (("pd1","pdR","rotate"),("pdL1","pdLR","blocks_261741")):
        a,b=[read(root/f/"data"/(name+".csv")) for f in (folder,other)]
        print(name,len(a),a==b)
        assert a==b
    for kind in ("blocks","points","sources","summary"):
        combined=[]
        for folder in (("pdS",) if kind=="sources" else ("pdS","pdE")):
            combined.extend(r for r in read(root/folder/"data"/(kind+".csv")) if
                            r["person"]=="0" and r["part"]=="0")
        replay=read(root/"pdSR/data"/(kind+".csv"))
        if kind=="summary":
            for r in combined+replay:
                del r["seconds"]
        print(kind,len(combined),combined==replay)
        assert combined==replay
    for i in (1,2,3):
        rows=read(root/f"pd{i}/data/summary.csv")[:3]
        for k in ("first_energy","second_energy"):
            assert np.ptp([float(r[k]) for r in rows])<1.e-10
        assert all(float(r["budget_error"])<1.e-12 for r in rows)
    rng=np.random.default_rng(261765)
    for shift in (0.,.28):
        for angle in (0.,np.pi/M):
            a,b=operator(shift,angle)
            x=rng.standard_normal((S,2*N))
            y=rng.standard_normal(2*M*N)
            obs=a@x[:,N:].ravel()+b@x[:,:N].ravel()
            direct=np.zeros((2*M,N))
            for m in range(2*M):
                phase=2*np.pi*(m%M)/M+angle
                mic=np.array([4.6+.8*(m//M)+.2*np.cos(phase),4.5+shift+.2*np.sin(phase)])
                for s in range(S):
                    theta=s*np.pi/5
                    distance=np.linalg.norm(mic-[5+2*np.cos(theta),4+2*np.sin(theta)])
                    t=np.arange(N,2*N)-distance*F/343
                    direct[m]+=np.interp(t,np.arange(2*N),x[s])/(4*np.pi*distance)
            delta=abs(obs-direct.ravel()).max()
            adj=abs((a@x[:,N:].ravel())@y-x[:,N:].ravel()@(a.T@y))
            result.append(dict(shift=shift,angle=angle,absolute=delta,adjoint=adj))
            print(shift,angle,delta,adj)
            assert max(delta,adj)<1.e-9
    save(out/"checks.csv",result)


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
