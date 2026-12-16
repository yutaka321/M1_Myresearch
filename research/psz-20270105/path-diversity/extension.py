"""Additional predeclared ridge values, with no changes to the controller."""
import sys
from pathlib import Path
from speech import main,BASE

EXTRA={"low":("low",2.5,1),"plus":("plus",2.5,1)}
if __name__=="__main__":
    group=sys.argv[3]
    main(Path(sys.argv[1]),Path(sys.argv[2]),group,
         EXTRA if group=="dev" else {**BASE,**EXTRA})
