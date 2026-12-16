"""Run from the authorized restored controller directory. No learning, submission or replay."""
from matrix import *
from metrics import paired
import numpy as np,pandas as pd
from scipy.spatial.transform import Rotation as Rot
dest=Path('closure16'); dest.mkdir(exist_ok=True)
def save(df,name):df.to_csv(dest/(name+'.csv'),index=False,float_format='%.9g')
def analyze():
 data=pd.read_csv(base/'individual.csv')
 assert len(data)==3456 and not data.duplicated(['condition','i']).any()
 records=[];frames=[];info=[];fit=value('fit',0)
 audit=load(dest/'audit')
 for label in ('natural','fixed','short'):
  hardware=set()
  for f in sorted((base/label).glob('*.verified')):
   x=value(label,f.stem);i=x['i'];q=Path('joint')/('pilot' if i in reps else 'more')/str(i)
   b=q.with_suffix('.gz').read_bytes();assert sha(b)==load(q.with_suffix('.verified'))['sha256']
   truth=Rot.from_rotvec(json.loads(gzip.decompress(b))['truth'])
   hardware.add((x['cpu'],x['affinity'],tuple(x['versions'])))
   info.append(dict(worker=label,cpu=x['cpu'],core=x['affinity'],versions=' '.join(x['versions']),i=i,stage=x['stage'],init_s=x['init'],warmup_s=x['warmup'],elapsed_s=x['elapsed'],cases=len(x['cases'])))
   for case in x['cases']:
    a=case['a'];tr=case['trace'];assert len(tr)==40
    th=np.array([r['theta'] for r in tr]);be=np.array([r['before'] for r in tr])
    assert np.array_equal(be[1:],th[:-1]) and np.all(be[0]==0)
    errors=np.rad2deg((truth.inv()*Rot.from_rotvec(th)).magnitude())
    initial=np.rad2deg((truth.inv()*Rot.from_rotvec(be)).magnitude())
    assert np.isfinite(errors).all()
    eid=hashid(a);count=0;conf=None;bad=0;post=0
    use=[];s=np.array([r['arrival'] for r in tr]);ends=np.r_[s[1:],s[-1]+np.median(np.diff(s))]
    integ=0.;exc=0.;fresh=0;new=0;unchanged=0;prior_time=None
    for j,r in enumerate(tr):
     assert r['j']==j and abs(r['t_done']-r['t0']-r['returned'])<1e-7
     if a['clock']=='B_O':assert abs(1000*r['budget']-audit['native_ms'])<1e-9
     if r['budget'] is not None:assert r['over']==(r['returned']>r['budget'])
     if r['fresh']:
      assert 0<=r['publication']<=r['returned'] and (r['budget'] is None or r['publication']<=r['budget'])
      fresh+=1;new+=int(r['motion']>0);unchanged+=int(r['motion']==0)
      if conf is None:
       count=count+1 if errors[j]<=1 else 0
       if count>=5:conf=j;prior_time=s[j]+r['publication']
      else:post+=1;bad+=int(errors[j]>1)
     else:assert r['before']==r['theta']
     dt=ends[j]-s[j];wait=min(dt,r['publication']) if r['fresh'] else dt
     integ+=wait*initial[j]+(dt-wait)*errors[j];exc+=wait*(initial[j]>1)+(dt-wait)*(errors[j]>1)
     if 'kept' in r:
      k=r['V'] if a['p']==1 else min(r['V'],int(np.ceil(a['p']*r['N'])))
      assert r['kept']==k and .5*k-1e-7<=r['mass']<=1.5*k+1e-7
      use.append(r)
     frames.append(dict(worker=label,i=i,clock=str(a['clock']),p=a['p'],model=a['model'],lag=a['lag'],repeat=a['repeat'],j=j,error=errors[j],**{k:r.get(k) for k in ('arrival','next_arrival','decoded','points','features','built','setup','solver','returned','cpu_total','publication','first_publish','solve_at','calls','physical','fresh','over','motion','N','V','kept','uniform','short','mass','neff','zero_loss','flat','queries')}))
    def avg(key):return np.mean([r[key] for r in use]) if use else np.nan
    records.append(dict(i=i,condition=eid,initial=initial[0],R=int(conf is not None),H=int(conf is not None and bad==0),hc=conf,post=post,bad=bad,integral=integ/ends[-1],excess=exc/ends[-1],last=errors[-1],tc=prior_time if prior_time is not None else ends[-1],n_fresh=fresh,n_change=new,n_same=unchanged,n_select=len(use),S_ms=1000*avg('setup'),mass=avg('mass'),eff=avg('neff'),keep=avg('kept'),pool_short=sum(r['short'] for r in use),fallback=sum(r['uniform'] for r in use)))
  assert len(hardware)==1
 save(pd.DataFrame(info),'workers')
 d=data.merge(pd.DataFrame(records),on=['condition','i'],validate='one_to_one')
 for p,q in [('R','confirm'),('H','held'),('integral','mean'),('last','final'),('tc','confirmation'),('excess','over1'),('post','after'),('bad','rise_count')]:
  assert np.allclose(d[p],d[q],rtol=0,atol=1e-8),p
 ff=pd.DataFrame(frames)
 assert len(ff)==138240
 save(ff,'frames_private')
 save(d.drop(columns=['worker']),'detail_private')
 keys=['clock','p','model','lag']
 rows=[]
 for k,g in ff.groupby(keys):
  z=dict(zip(keys,k));z.update(frames=len(g),published=int(g.fresh.sum()),changes=int((g.motion>0).sum()),overruns=int(g.over.sum()),reached_features=int(g.features.count()),built_tree=int(g.built.count()),selection=int(g.setup.count()),started_solver=int(g.solve_at.count()),all_zero=int(g.zero_loss.eq(True).sum()),flat=int(g.flat.eq(True).sum()))
  for col in ('returned','cpu_total','points','features','built','setup','solver','publication'):
   v=g[col].dropna()*1000
   for pc in [50,95,99,100]:z[col+str(pc)]=v.quantile(pc/100) if len(v) else np.nan
  rows.append(z)
 save(pd.DataFrame(rows),'clock')
 metrics='confirm held mean final over1 confirmation after rise_count coverage change calls queries cpu_ms S_ms mass eff keep pool_short fallback first_update first_done n_fresh n_change n_same'.split()
 tr=d.groupby(keys+['i'],as_index=False)[metrics].mean()
 pop=[]
 for k,g in tr.groupby(keys):
  assert len(g)==24
  sub=d[(d.clock==k[0])&(d.p==k[1])&(d.model==k[2])&(d.lag==k[3])]
  for scope,a in [('all',g),('four',g[g.i.isin(reps)]),('twenty',g[~g.i.isin(reps)]),*list(g.groupby(g.i//6))]:
   u=sub[sub.i.isin(a.i)]
   pop.append(dict(zip(keys,k))|dict(scope=scope,n=len(a),repeats=len(u)//len(a),r_sum=a.confirm.sum(),h_sum=a.held.sum(),median_E=a.final.median(),p90_E=a.final.quantile(.9),max_E=a.final.max(),overruns=u.over.sum(),late=u.late.sum(),cross=u.cross.sum(),post_per_confirmation=u.after.sum()/u.confirm.sum() if u.confirm.sum() else np.nan)|a[metrics].mean().to_dict())
 pop=pd.DataFrame(pop);save(pop[pop.scope=='all'],'summary')
 save(pop[pop.scope!='all'][keys+['scope','n','r_sum','h_sum','mean','final','confirmation','coverage','overruns']],'strata')
 pairs=[]
 for key,g in tr.groupby(keys):
  clock,p,m,lag=key;g=g.sort_values('i').reset_index(drop=True)
  for ref in (['same'] if lag else ['C0']+(['C2'] if m=='C5' else [])+(['O'] if clock=='B_O' else [])):
   v=tr[(tr.clock==('natural' if ref=='O' else clock))&(tr.p==(1 if ref=='O' else p))&(tr.model==(m if lag else ref))&~tr.lag].sort_values('i').reset_index(drop=True)
   if len(v)!=24 or (m==ref and not lag):continue
   cols=['confirm','final','held']
   row=dict(zip(keys,key))|dict(reference=ref)
   diff=(g[metrics]-v[metrics])
   pairs.append(row|paired(g[cols].values,v[cols].values)|diff.mean().to_dict())
   if ref=='C0':
    for name in ['confirm','held','final','mean','confirmation','S_ms']:
     tr.loc[(tr.clock==clock)&(tr.p==p)&(tr.model==m)&~tr.lag,'delta_'+name]=diff[name].values
 save(pd.DataFrame(pairs),'paired')
 for name,g in tr.groupby('clock'):
  save(g[keys+['i','confirm','held','mean','final','over1','confirmation','after','rise_count','coverage','cpu_ms','S_ms','calls','delta_confirm','delta_held','delta_final','delta_mean','delta_confirmation','delta_S_ms']],'track_'+name)
 save(d[d['confirm']==1][keys+['i','repeat','initial','hc','confirmation','after','rise_count','rise_time','max_post','held','final','mean']],'confirmations')
 print(len(d),len(tr),len(frames),len(pairs))
if __name__=='__main__':analyze()
