"""ABC-v1.1. Lossless expansion of the registered task space. No performance filters."""
import itertools,hashlib,json
from pathlib import Path
V='ABC-v1.1'
BASE='e63a9e632d045d989d7e458dbb19742c3c63ae0d'
PROTOCOL='8ae2937a3eb661b7c26e574bcb3dab14599feee3960c46b578ca011d177dd044'
SEEDS=tuple(range(20261219,20261224))
A=[f'C{m}-A{k}' for m in (0,2) for k in range(4)]
B=[f'{x}.{s}' for x in ('B1','B2') for s in SEEDS]
C=[f'C-N.{s}' for s in SEEDS]
TIMED=['O','C2-Open']+A+B+C
AXES=['+x','-x','+y','-y','+z','-z']
EV=['original','zero']+[p+t for p in ('0.5','5') for t in AXES]
CFG=dict(protocol=PROTOCOL,version=V,base=BASE,model_seeds=SEEDS,data_seed=20261218,schedule_seed=310019,events=EV,
 fit=list(range(72)),inner=list(range(72,84)),validation=list(range(24)),angles_deg=[0,.5,1.5,5,8],mass=[.15,.2,.25,.25,.15],
 widths={'B':[42,64,32,3],'C':[57,64,32,2]},adamw=dict(base=[.001,8,32,90],hard=[.0003,3,24,120,40],decay=.0001,clip=5),
 paired=TIMED,native='natural',calls=12,budget_s=.174775165,guard=.006614010500044287,reserve_select=.010366783899979736,
 retry_wait_s=[60,300],test_locked=True,private=True,accelerator='none',cpu_threads=1,max_session_s=14400,grant_s=19800,provider_parallel_limit=4)
def blocks():
 for e in [0]:
  for r in range(5):
   for i in range(24):yield i,e,r
 for r in range(3):
  for e in range(1,14):
   for i in range(24):yield i,e,r
def graph():
 d={}
 def add(tag,parts,dep=()):
  d[tag]=dict(parts=list(parts),requires=list(dep))
 add('check',['first'])
 add('identity',[str(i) for i in range(108)],['check'])
 add('A',range(72,84),['identity'])
 add('base',range(72),['A'])
 add('trainB',SEEDS,['base'])
 add('mine',[f'{s}_{i}' for s in SEEDS for i in range(72)],['trainB'])
 add('adapt',SEEDS,['mine'])
 add('B',range(72,84),['adapt'])
 add('negative',range(72,84),['B'])
 add('trainC',SEEDS,['negative'])
 add('C',range(72,84),['trainC'])
 add('original',[f'{i}_{e}_{r}' for i,e,r in blocks() if not e],['C'])
 add('controlled',[f'{i}_{e}_{r}' for i,e,r in blocks() if e],['original'])
 add('summary',['all'],['controlled'])
 return d
def expected():
 for i in range(72,84):
  for e in range(14):
   for m in A+B+C+['Hold']:yield 'inner',i,e,0,m
 for i,e,r in blocks():
  for m in TIMED:yield 'validation',i,e,r,m
  if not r:yield 'validation',i,e,0,'Hold'
def check_plan():
 a=list(expected());assert len(a)==len(set(a))==4032+26400+336
 assert len(list(blocks()))==1056 and len(TIMED)==25
 return dict(frame_count=40,event_cells=len(a),inner=4032,timed=26400,hold=336,base=14400,mine=360,negative=1680,
    training={'trainB':[5,8,90,32,5],'adapt_max':[5,3,120,24,5],'trainC':[5,8,90,32,5]})
if __name__=='__main__':
 import csv
 root=Path(__file__).parent
 assert hashlib.sha256((root/'PROTOCOL.md').read_bytes()).hexdigest()==PROTOCOL
 for k,v in [('config',CFG),('task_manifest',graph()),('coverage_expected',check_plan())]:
  (root/(k+'.json')).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')

