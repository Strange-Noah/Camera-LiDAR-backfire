import numpy as np,json,collections,csv
from pathlib import Path
from statistics import median,mean
out=Path('review');out.mkdir(exist_ok=True)
def load(f):return json.loads(Path(f).read_text())
def save(n,rows):
 with open(out/(n+'.csv'),'w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),lineterminator='\n');w.writeheader()
  for r in rows:w.writerow({k:round(float(v),8) if isinstance(v,(float,np.floating)) else v for k,v in r.items()})
def by(rows,f):
 g=collections.defaultdict(list)
 for r in rows:g[f(r)].append(r)
 return g
def avg(x,k):return mean(r[k] for r in x if r.get(k)!=None)
def tot(x,k):return sum(r[k] for r in x if r.get(k)!=None)
def med(x,k):return median(r[k] for r in x if r.get(k)!=None)
def sample():
 d=load('sample.json');print(d['checks'],d['hardware'],d['numpy'])
 for k in ['results','eff','bench']:save(k,d[k])
 save('similarity',[dict(zip(('i','j','p','rolling','A','B','Jaccard'),v)) for v in d['pairs']])
 save('quadrants',[dict(zip(('i','j','p','policy','stress','dL','de'),v)) for v in d['states']])
 print('sort',[(k,round(med(d['bench'],k),5)) for k in d['bench'][0]])
 for p in (.025,.05):
  e=[x for x in d['eff'] if x['p']==p];print(p,[(k,round(avg(x,'eta'),3),min(a['positive'] for a in x)) for k,x in by(e,lambda x:x['mode']).items()])
  for k,x in by([r for r in d['results'] if r['p']==p],lambda x:(x['name'],x['rolling'])).items():
   if k[0]!='F2MLP' and k[1]:continue
   print(k,*[round(avg(x,a),3) if any(r[a]!=None for r in x) else '-' for a in ('recall','random','invalid','cos','relative','amp','ties')],sum(r['cos']==None for r in x))
 print('state',collections.Counter((int(np.sign(r[-2])) if abs(r[-2])>1e-8 else 0,int(np.sign(r[-1])) if abs(r[-1])>1e-8 else 0) for r in d['states']))
 for name,x in by([v for v in d['results'] if v['gate_delta']!=None],lambda x:x['name']).items():print('rank',name,len(x),sum(r['gate_delta']<0 and r['t2_delta']>0 for r in x))
def pairs(rows):
 g=by(rows,lambda x:x['key']);pr=[];details=[]
 rng=np.random.default_rng(1213)
 bs=(6*rng.integers(4,size=(10000,4,1))+rng.integers(6,size=(10000,4,6))).reshape(-1,24)
 def compare(a,b,prior=None):
  A={r['i']:r for r in g[a]};B={r['i']:r for r in g[b]}
  ids=sorted(A.keys()&B.keys())
  if not ids:return
  same=np.array([A[i]['cpu']==B[i]['cpu'] for i in ids]);q=dict(A=a,B=b,n=len(ids),cpu_n=int(same.sum()))
  for j,k in enumerate('RHE'):
   d=np.array([(A[i][k]-B[i][k])*(1 if k=='E' else -1) for i in ids])
   q[k]=d.mean();q[k+'win']=int((d<0).sum());q[k+'lose']=int((d>0).sum())
   if same.any():q[k+'cpu']=d[same].mean()
   if len(ids)==24:
    q[k+'95']=np.quantile(d[bs].mean(1),.95)
    scenes=d.reshape(4,6).mean(1)
    for h in range(4):q[k+str(h)]=scenes[h]
    q[k+'no8']=np.delete(d,8).mean()
    for tag,x in [('scene',scenes),('track',d)]:
     v=(x.sum()-x)/(len(x)-1);q[k+tag+'min']=min(v);q[k+tag+'max']=max(v)
     for idx,dy in enumerate(v):details.append(dict(A=a,B=b,metric=k,omit=tag,index=idx,delta=dy))
  if len(ids)==24:q['NI']=bool(q['R95']<=.05 and q['E95']<=.1)
  pr.append(q)
 for a in sorted(g):
  if a.startswith('U/') and len(g[a])>4:
   b=a.rsplit('/',1)[0]+'/T2_A0'
   if a!=b:compare(a,b)
   if a.endswith('D0.25'):compare(a,b.replace('A0','G0.25'))
   if a.endswith('PF2C'):compare(a,a[:-2]+'3C')
 for p in ('.025','.05'):
  for k in ('A0','B0'):
   if p=='.05':compare('U/0.05/T2_'+k,'U/0.025/T2_'+k)
 for a in sorted(g):
  if a.startswith('q/'):
   _,m,p,b=a.split('/');compare(a,('ow' if m=='OW' else 'ou')+'/'+m+'/0.025/'+b)
 for b in ('0.023165933','0.05'):compare('ou/OU/0.025/'+b,'ow/OW/0.025/'+b)
 save('paired',pr);save('omit',details)
def analyze():
 rows=[];groups=collections.defaultdict(list)
 for f in sorted(Path('red').glob('*.json')):
  v=load(f);rows+=v['rows'];groups[f.stem.split('-')[0]]+=v['ex']
 assert len(set((r['i'],r['key']) for r in rows))==len(rows)
 for k in ('u','gate','q','mech'):
  if groups[k]:save(k+'_frames',groups[k])
 for n in ('u','q','gate','mech','ow','ou'):
  part=[r for r in rows if (r['key'].split('/')[0] in {'U3','U5','U6'} if n=='mech' else r['key'].split('/')[0].lower()==n)]
  if part:save(n+'_tracks',part)
 rows=[r for r in rows if not r.get('missing')];pairs(rows);s=[]
 for k,t in sorted(by(rows,lambda r:r['key']).items()):
  e=[x['E'] for x in t];a=dict(key=k,n=len(t),R=tot(t,'R'),H=tot(t,'H'),E=mean(e),median=median(e),p90=np.quantile(e,.9),worst=max(e))
  for j in ['confirm_frame','seconds','post','postmax','late','first_relapse','fresh','changes','physical','calls','ms','accepted','full','need','wrong_hold','worse','damaged','coarse_calls','verification_calls','exact_acceptance','no_candidate_check','delay_14','delay_20','delay_28']:
   x=[v[j] for v in t if v.get(j)!=None and (j not in ['post','late'] or v['R'])]
   if x:a[j]=mean(x)
  for i in range(4):
   z=[v for v in t if v['i']//6==i]
   if z:a['scene'+str(i)]=f"{tot(z,'R')}/{tot(z,'H')}/{avg(z,'E'):.5f}"
  s.append(a)
 save('conditions',s)
 for p,u in by(groups['u'],lambda x:x['p']).items():
  print(p,len(u),*[round(avg(u,k),5) for k in ('vis','recall','sameA','sameB','vis_keep')],sum(x['miss'] for x in u))
  z=[r for r in u if 'cert' in r];print('cert',*[round(tot(z,k),6) for k in ['attempts','hits','checks','refresh','calls_saved','raw','cert']],max(r['loss_diff'] for r in z),max(r['pose_diff'] for r in z))
 for b,t in by(groups['gate'],lambda x:x['slot_allowance']).items():
  print('clock',b,len(t),sum(x['wall_s']>b for x in t),tot(t,'deadline_miss'),tot(t,'fresh_output'),tot(t,'budget_expired'),sum(x['finish_time']-x['available_time']>b for x in t),sum(x.get('changed_publications',0)>0 for x in t),sum(x['finish_time']>y['available_time'] for x,y in zip(t,t[1:]) if x['observation']<40),*[round(med(t,k)*1000,4) for k in ['descriptor_s','forward_s','select_s','compact_s','objective_wall_s','wall_s','output_latency']],med(t,'loss_calls'),med(t,'queries'))
if __name__=='__main__':sample();analyze()
