"""Run from a disposable directory containing the published analysis scripts, with R2 read access."""
from store15 import *
from argparse import ArgumentParser
p=ArgumentParser()
p.add_argument('--inputs',action='store_true',help='Recover hashed Validation dependencies for offline checks')
a=p.parse_args()
d=get(load('evidence.ref'))
for name,ref in d['files'].items():
 if not a.inputs and name not in {'sample.json','prior.json'}:continue
 assert Path(name).name==name and name not in ('store15.py','restore.py')
 b=read(ref)
 if Path(name).exists():assert Path(name).read_bytes()==b
 else:Path(name).write_bytes(b)
Path('red').mkdir(exist_ok=True)
from summarize import batch
for key,ref in d['artifacts'].items():
 f=Path('red',key+'.json')
 if f.exists():raise FileExistsError('Use a clean scratch directory to avoid stale reductions')
batch([(k.split('-')[0],int(k.split('-')[1]),v) for k,v in d['artifacts'].items()])
