"""Probe longer, reprojected steps on untouched inputs. No changes to compare.py."""
import sys
from pathlib import Path
import numpy as np
from probe import ref, table, RIDGE


class Extend:
    preserve_loss = True

    def __call__(self, w, candidate, A, b, matrix, offset, cap):
        r = A@w-b
        g = A.T@r+RIDGE*w
        ag = A@g
        norm = g@g
        assert norm>0
        step = norm/(ag@ag+RIDGE*norm)
        before = .5*(r@r+RIDGE*(w@w))

        def test(mu):
            v = ref.project(w-mu*g,cap)
            e = A@v-b
            J = .5*(e@e+RIDGE*(v@v))
            return v, J, J-before+.25*np.sum((v-w)**2)/mu

        for _ in range(41):
            v, J0, gap = test(step)
            if gap<=1e-14:
                break
            step *= .5
        assert gap<=1e-14 and np.allclose(candidate,v,rtol=0.,atol=1e-13)
        best, cost, factor = v, J0, 1.
        for scale in (1.5,2.):
            alt, J, diff = test(scale*step)
            if diff<=1e-14 and J<cost-1e-16:
                best,cost,gap,factor = alt,J,diff,scale
        assert cost<=J0+1e-14 and gap<=1e-14
        return best, dict(factor=factor, saving=J0-cost, gap=gap)


def run(out):
    out.mkdir(exist_ok=False)
    raw, rows = [], []
    metrics=("holdout_bz_nmse","holdout_ac_db","holdout_dz_power","bz_nmse","ac_db","dz_power")
    for seed in range(261201,261205):
        for cap in (.25,2.):
            result=ref.run(cap,16.,seed=seed,initial_gain=.1,evaluate_holdout=True,
                           precomputed_fixed_step=1.,base_methods=("theoretical",),
                           theoretical_refiners={"extended":Extend()})
            for method, blocks in result["blocks"].items():
                factors=[b.get("factor",1.) for b in blocks]
                gain=max(b["peak_gain"] for b in blocks)
                assert gain <= cap+1e-12
                row=dict(seed=seed,cap=cap,method=method,steps15=factors.count(1.5),
                         steps20=factors.count(2.),gain=gain,seconds=result["method_elapsed_seconds"][method],
                         **{k:np.mean([b[k] for b in blocks[-10:]]) for k in metrics})
                rows.append(row)
                for i,b in enumerate(blocks):
                    raw.append(dict(seed=seed,cap=cap,method=method,block=i,step=b["step"]*factors[i],
                                    factor=factors[i],saving=b.get("saving",0.),gap=b.get("gap",""),
                                    loss_after=b["loss_after"],backtracks=b["backtracks"],
                                    **{k:b[k] for k in metrics}))
            print(seed,cap,row["steps15"],row["steps20"],flush=True)
    table(out/"projected.csv",rows)
    table(out/"per_block.csv",raw)
    for cap in (.25,2.):
        both=[[r for r in rows if r["cap"]==cap and r["method"]==m] for m in ("theoretical","extended")]
        for key in (*metrics,"seconds"):
            x,y=(np.array([r[key] for r in group]) for group in both)
            print(cap,key,x.mean(),y.mean(),"paired delta",y-x)


if __name__=="__main__":
    run(Path(sys.argv[1]))
