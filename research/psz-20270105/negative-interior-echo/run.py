"""Paired negative-interior echo test; no changes to the controller."""
import sys
from pathlib import Path
from importlib.util import module_from_spec, spec_from_file_location
p = Path(__file__).resolve().parent.parent / 'interior-echo-interval' / 'run.py'
s = spec_from_file_location('frozen_interval', p)
m = module_from_spec(s)
s.loader.exec_module(m)
assert m.G == 0.125
m.G = -0.125  # simulation and independent assertions only
if __name__ == '__main__':
    m.main(Path(sys.argv[1]), Path(sys.argv[2]))
