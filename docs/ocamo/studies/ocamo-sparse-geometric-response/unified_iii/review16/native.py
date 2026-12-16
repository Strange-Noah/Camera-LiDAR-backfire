from control import *
from metrics import evaluate
import numpy as np, pandas as pd
folder=Path('ctx/natural');d=load(folder/'receipt');out=Path('review16')
def recover(i):
 k=str(i)+'native';p=folder/k
 if p.with_suffix('.verified').exists():
  b=p.with_suffix('.gz').read_bytes();v=load(p.with_suffix('.verified'))
 else:
  ok=json.loads(raw(d['keys'][k+'ok']));assert ok['id']==d['id'] and ok['key']==d['keymap'][k]
  v=dict(key=d['keys'][k],**ok['ref']);b=read(v)
 assert len(b)==v['bytes'] and sha(b)==v['sha256']
 x=json.loads(gzip.decompress(b))
 assert x['code']==d['code'] and x['key']==d['keymap'][k] and x['batch']==d['id'] and x['native_parity'] and x['input']==T[i]['tokens']
 p=Path('joint')/('pilot' if i in reps else 'more')/str(i);b=p.with_suffix('.gz').read_bytes()
 assert sha(b)==load(p.with_suffix('.verified'))['sha256'];x['truth']=json.loads(gzip.decompress(b))['truth']
 return x,v
records=[];tracks=[];refs={};machines=set()
for x,v in ThreadPoolExecutor(3).map(recover,range(24)):
 i=x['i'];refs[str(i)]=v;machines.add((x['cpu'],x['affinity'],tuple(x['versions'])))
 assert sorted(c['a']['repeat'] for c in x['cases'])==[0,1,2]
 for c in x['cases']:
  rep=c['a']['repeat'];accepted=0;u=evaluate(x,c)
  tracks.append({k:u[k] for k in ['i','repeat','confirm','held','confirmation','after','final','mean','over1','first_update','coverage','change','rise_count','cross']})
  for j,z in enumerate(c['trace']):
   accepted+=int(z['accepted'])
   assert z['j']==j and z['accepted_count']==accepted and z['parity'] and z['budget'] is None
   assert z['calls']==z['physical']==len(z['trials'])==7*int(z['accepted'])
   if z['accepted'] and accepted<=10:assert z['status']=='BURN_IN'
   assert z['fresh']==(z['status']=='UPDATED')
   assert 0<=z['features']<=z['built']<=z['returned']
   records.append(dict(i=i,j=j,rep=rep,scene=i//6,ms=z['returned']*1000,cpu=z['cpu_total']*1000,from_features=z['from_features']*1000,from_tree=z['tree_ready']*1000,gate=z['gate'],calls=z['calls'],status=z['status'],pose_delta=z['pose_delta'],motion=z['motion'],arrival=z['arrival'],done=z['t_done'],t0=z['t0'],pub=z['publication']))
assert len(machines)==1 and len(records)==2880
f=pd.DataFrame(records);g=pd.DataFrame(tracks);g.to_csv(out/'native_rows.csv',index=False,float_format='%.10g')
assert f.groupby(['i','j']).status.nunique().max()==1
rows=[]
for rep,h in f.groupby('rep'):
 for scene,sub in [('all',h),*h.groupby('scene')]:
  for group,df in [('arrivals',sub),('seven',sub[sub.calls==7]),('updates',sub[sub.status=='UPDATED']),('burn',sub[sub.status=='BURN_IN']),('reject',sub[sub.status=='REJECTED']),('failure',sub[~sub.status.isin(['BURN_IN','REJECTED','UPDATED'])])]:
   r=dict(rep=rep,scene=scene,stratum=group,n=len(df))
   for col in ['ms','cpu','from_features','from_tree']:
    for q in (50,95,99,100):r[col+str(q)]=df[col].quantile(q/100)
   rows.append(r)
s=pd.DataFrame(rows);s.to_csv(out/'native.csv',index=False,float_format='%.10g')
b=s[s.scene=='all'];B=b[b.stratum=='seven'].ms95.median()
print(machines,B,f.pose_delta.max());print(b[['rep','stratum','n','ms50','ms95','ms99','ms100','cpu50','from_features95','from_tree95']].round(3).to_string(index=False))
print(g.groupby('repeat').agg(R=('confirm','sum'),H=('held','sum'),A=('mean','mean'),E=('final','mean'),over=('cross','sum')))
print(f[f.rep==0].groupby('i').motion.apply(lambda t:(t>0).sum()).to_list())
dump(out/'native.ref',persist('SGR_O_NATIVE_ACCEPTANCE',dict(worker=d['entry'],data=refs,B_O_ms=B,versions=list(machines),max_pose_difference=f.pose_delta.max(),status='development CPU, natural clock only')))
