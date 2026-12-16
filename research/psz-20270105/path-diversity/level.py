"""Level sensitivity on other recordings from the development speakers."""
import sys
import subprocess
from pathlib import Path
import numpy as np
from speech import source,analyze,save,geometry,REV


def main(out,folder):
    geometry()
    assert subprocess.check_output(["git","-C",str(folder),"rev-parse","HEAD"],text=True).strip()==REV
    out.mkdir()
    sources,points,summary,checks=[],[],[],[]
    for person in (0,1):
        for part in (10,11):
            x,items,factor=source(folder/"recordings",person,part)
            sources.extend(items)
            for name,lam in (("fixed",1.e-4),("low",2.e-5)):
                for level,mult,ridge in (("nominal",1.,lam),("half",.5,lam),("scaled",.5,lam*.25)):
                    meta=dict(person=person,part=part,method=name,level=level,scale=factor*mult,ridge=ridge)
                    p,r,b=analyze(x*mult,meta,ridge,2.5,1)
                    points.extend(p)
                    summary.extend(r)
                    if level=="nominal":
                        base=b
                    elif level=="scaled":
                        gain=max(abs(a["peak"]-t["peak"]) for a,t in zip(base,b,strict=True))
                        energy=max(abs(a["output_power"]-4*t["output_power"]) for a,t in zip(base,b,strict=True))
                        checks.append(dict(person=person,part=part,method=name,gain=gain,energy=energy))
                        print(person,part,name,gain,energy,flush=True)
            for name,rows in (("sources",sources),("points",points),("summary",summary),("checks",checks)):
                save(out/(name+".csv"),rows)
    print("criteria",all(max(r["gain"],r["energy"])<1.e-8 for r in checks))


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
