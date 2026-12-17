"""Development-only timing ablation. Known movement time, not a controller for deployment."""
from guarded import run,correct,sys,Path,B


class Switch:
    def __init__(self):
        self.i=0

    def __call__(self,mode,w,u,a,offset,frame,direct,cap,dark,target):
        part="early" if self.i%120<60 else "late"
        self.i+=1
        if mode==part:
            return correct("source",w,u,a,offset,frame,direct,cap,dark,target)
        d=(a@u+offset)[B:]
        return w,u,0.,"off",0.,d@d/B


if __name__=="__main__":
    assert sys.argv[3] in ("dev","quiet")
    switch=Switch()
    run(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],["early","late"],switch)
    assert switch.i==960
