"""Fast, data-free regression of device operations on the CPU backend."""
import numpy as np,types,sys,torch
import gpu_ops as g
g.device='cpu'
torch.set_num_threads(1)
from pathlib import Path
import json
src=json.loads(Path('abc11/workers').read_text())
orig=types.ModuleType('original')
exec(src['original.py'],vars(orig))
rng=np.random.default_rng(310019)
for rep in range(5):
 p=rng.normal(size=(2400,5));p[:,4]=np.arange(len(p))%8;p[:,3]=rng.integers(0,256,len(p))
 p[8]=p[0]
 u=orig.extract_corners(p);v=g.corners(p)
 assert np.array_equal(u[1],v[1]) and u[2]==v[2]
print('identical picks,5/5')
