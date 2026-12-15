from store15 import *
from review import save
import numpy as np
from scipy.spatial.transform import Rotation as R
def one(f):
 key,i=f.stem.split('-');i=int(i)
 d=get(load(f)['ref'])
 assert d['scale_sha256']==load('template.json')['scale_sha256'] and d['f4_admission_sha256']==load('template.json')['f4_admission_sha256']
 out=[]
 for c in d['frames']['cases']:
  if key=='q':
   if not c['protocol'].startswith('Q3_'):continue
   streak=0;ever=False
   for j,x in enumerate(c['trace']):
    out.append(dict(i=i,j=j,arm=c['selector'],slot=c['budget'],confirmed_before=ever,**{k:x.get(k) for k in ['coarse_calls','verification_calls','coarse_queries','verify_queries','early_exit','fresh_output','exact_acceptance','so3_degrees','worker_wall_seconds','budget_expired','deadline_miss','output_latency']}))
    if x['fresh_output']:
     streak=streak+1 if x['so3_degrees']<=1 else 0;ever=ever or streak>=5
  if key=='mech':
   prev=R.identity()
   for j,x in enumerate(c['trace']):
    rot=R.from_rotvec(x['theta'])
    out.append(dict(i=i,j=j,arm=c['kind'],p=c['ratio'],module=c['module'],condition=c.get('perturb',c.get('lam',c.get('steps'))),angle=float(np.degrees((prev.inv()*rot).magnitude())),**{k:x.get(k) for k in ['before','error','move','calls','elapsed','full','fresh','shift','accepted','prep','selection']}))
    prev=rot
  if key=='u':
   z=c['local'];ref=z['reference'];y=z['cert'];path=y['path']
   out.append(dict(i=i,j=c['frame'],p=c['ratio'],error=z['error'],visible=y['visible'],saved=y['certified'],trials=y['verify'],accepted=y['accepted'],check=y['check_s'],refresh=y['refresh_s'],control_check=ref['check_s'],control_refresh=ref['refresh_s'],loss_relief=y['initial']-y['final'],moves=sum(float((R.from_rotvec(a[1]).inv()*R.from_rotvec(b[1])).magnitude()) for a,b in zip(path,path[1:])),rho=c['correlation']['rho']))
 dump('extra/'+f.stem+'.json',out)
Path('extra').mkdir(exist_ok=True)
for k in ['mech','q','u']:
 fs=sorted(Path('red').glob(k+'-*.json'))
 if k=='u':fs=[f for f in fs if int(f.stem.split('-')[1]) in (0,6,12,18)]
 list(ThreadPoolExecutor(4).map(one,[f for f in fs if not Path('extra/'+f.name).exists()]))
 save(k+'_detail',[r for f in fs for r in load('extra/'+f.name)])
 print(k,len(fs),flush=True)
