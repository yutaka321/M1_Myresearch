"""Independent geometry and numerical checks for the two power-constrained searches."""
from controller import np,Path,sys,save,line_limit,plane_min,choose,step,N,S,M,W,operator,project

SEED=2026121712


def main(out):
    out.mkdir()
    rng=np.random.default_rng(SEED)
    report=[]
    grid=np.linspace(0.,1.,1001)
    n=0
    for cat in ("cross","outside","constant","grazing"):
        missed=0
        worst=0.
        for j in range(250):
            u=rng.normal(size=12)
            v=rng.normal(size=12)
            if cat=="cross":
                v+=u
                cap=u@u*1.1/N
            elif cat=="outside":
                cap=.1*u@u/N
            elif cat=="constant":
                v[:]=0.
                cap=.5*u@u/N
            else:
                v=-2*u
                cap=1.e-10*(u@u)/N
            if (u+v)@(u+v)/N<=cap:
                continue
            sol=line_limit(u,v,cap)
            vals=np.sum((u+grid[:,None]*v)**2,axis=1)/N
            feasible=grid[vals<=cap]
            n+=1
            if sol is None:
                assert len(feasible)==0
                missed+=1
            else:
                assert 0<=sol<=1 and (not len(feasible) or feasible[-1]-sol<=1.e-10)
                worst=max(worst,abs((u+sol*v)@(u+sol*v)/N-cap))
        assert worst<1.e-8
        report.append(dict(test=cat,attempts=250,no_intersection=missed,max_violation=worst))
    print("lines tested",n)
    th=2*np.pi*np.arange(8192)/8192
    circle=np.stack([np.cos(th),np.sin(th)])
    violations=[]
    for j in range(256):
        D=rng.normal(size=(8,2))
        H=D.T@D+.01*np.eye(2)
        E=rng.normal(size=(6,2))
        C=E.T@E
        f=rng.normal(size=2)
        free=np.linalg.solve(H,f)
        cap=(free@C@free)*rng.uniform(.01,.95)
        a,b,_=plane_min(H[0,0],H[0,1],H[1,1],*f,C[0,0],C[0,1],C[1,1],cap)
        z=np.array([a,b])
        ell=np.linalg.solve(np.linalg.cholesky(C).T,circle*np.sqrt(cap))
        value=.5*z@H@z-f@z
        best=np.min(.5*np.sum(ell*(H@ell),axis=0)-f@ell)
        violations.append(max(abs(z@C@z-cap),value-best))
    assert max(violations)<1.e-8
    print("ellipse versus 8192 samples",max(violations))
    report.append(dict(test="ellipse",attempts=len(violations),no_intersection=0,max_violation=max(violations)))
    A=operator(0.,0.)[0]
    for mode in ("line","plane"):
        projected=0
        checks=[]
        for j in range(48):
            w=project(rng.normal(size=(S,N)))
            x=rng.normal(size=2*N-1)*.05
            win=np.lib.stride_tricks.sliding_window_view(x,N)[:,::-1].copy()
            off=rng.normal(size=2*M*N)*.1
            cap=.0003*(j%5)
            lam,eta=1.e-6,.001
            z,u,info=step(A,off,win,w,lam,1.,eta,mode,cap)
            old,v,d,mu,kind,t,pred,proj,c1,c2,g=info
            projected+=proj
            def obj(z):
                sig=(z@win.T).ravel()
                e=A@sig+off
                return .5*((W*e)@e+lam*np.sum(z*z)+eta/N*(sig@sig))
            checks.append(max(abs(z).sum(axis=1).max()-2,u@u/N-cap,
                       abs((z@win.T).ravel()-u).max(),
                       obj(w+d)-obj(w)+.25*np.sum(d*d)/mu,
                       abs(obj(z)-obj(w)-pred) if pred is not None else 0.))
        assert projected and max(checks)<1.e-12
        print("projection",mode,projected,max(checks))
        report.append(dict(test="projected_"+mode,attempts=len(checks),no_intersection=None,
                           max_violation=max(checks)))
    save(out/"tests.csv",report)


if __name__=="__main__":
    main(Path(sys.argv[1]))
