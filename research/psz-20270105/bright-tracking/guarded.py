"""Bounded alternatives using the current controlled microphones only."""
from experiment import run
from bright import np,sys,Path,B,N,G,upper


def correct(mode,w,u,a,offset,frame,direct,cap,dark,target):
    field=a@u
    e=field+offset
    eb,yd=e[:B],e[B:]
    y=eb+target[:B]
    bz,tar,p,d0,pb=eb@eb,target[:B]@target[:B],u@u,yd@yd,y@y
    reject=(w,u,0.,"skip",0.,d0/B)
    if tar<=0 or bz<=.35*tar or p==0:
        return reject
    ac=min(10**.8,pb/d0) if d0 else 10**.8
    assert mode in ("scale","source","pair")
    choices=[]
    for name in (["scale","source"] if mode=="pair" else [mode]):
        if name=="scale":
            v,resp=u,field
            gain=G/abs(w).sum(axis=1).max()-1.
        else:
            v=np.zeros_like(u)
            v[5*N:6*N]=frame
            resp=direct
            gain=G-abs(w[5,1:]).sum()-w[5,0]
        front,dd=resp[:B],resp[B:]
        f2,slope,v2=front@front,eb@front,v@v
        if slope>=0 or f2==0 or v2==0:
            continue
        limits=(-slope/f2,upper(v2,u@v,max(0.,N*cap-p)),
                upper(dd@dd,yd@dd,max(0.,B*dark-d0)),max(0.,gain),.25*np.sqrt(p/v2))
        t=min(limits)
        why=("objective","output","dark","gain","norm")[limits.index(t)]
        c0,c1,c2=max(0.,pb-ac*d0),2*(y@front-ac*(yd@dd)),f2-ac*(dd@dd)
        if c0+t*(c1+t*c2)<0:
            lo,hi=0.,t
            for _ in range(42):
                mid=(lo+hi)/2
                if c0+mid*(c1+mid*c2)<0:
                    hi=mid
                else:
                    lo=mid
            t,why=lo,"ac"
        if t<=0:
            continue
        hit=bz+t*(2*slope+f2*t)<=.34*tar
        if hit and mode=="pair":
            gap=bz-.34*tar
            t=min(t,gap/(-slope+np.sqrt(max(0.,slope*slope-f2*gap))))
            why="goal"
            # A non-convex contrast constraint can have a forbidden interval.
            if c0+t*(c1+t*c2)<-1.e-14:
                continue
        diff=t*(2*slope+f2*t)
        key=(0,t*t*v2) if hit else (1,diff)
        if name=="scale":
            wn=(1+t)*w
        else:
            wn=w.copy()
            wn[5,0]+=t
        y1=y+t*front
        d1=yd+t*dd
        assert y1@y1>=ac*(d1@d1)-1.e-12 and t*t*v2<=.0625*p+1.e-12
        choices.append((key,(wn,u+t*v,t,name+"_"+why,diff/B,d0/B)))
    return min(choices,key=lambda item:item[0])[1] if choices else reject


if __name__=="__main__":
    run(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],sys.argv[4:] or ["scale","source","pair"],correct)
