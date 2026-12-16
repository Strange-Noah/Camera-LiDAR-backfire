from pathlib import Path
import pandas as pd, numpy as np,json,gzip
j=Path('joint');p=Path('review16')
def save(df,f):df.to_csv(p/(f+'.csv'),index=False,float_format='%.10g')
a=pd.read_csv(j/'all_metrics.csv',low_memory=False)
x=a[a.queue.str.startswith('curve')].copy()
assert len(x)==11232 and not x.duplicated(['arch','i','origin','clock','repeat']).any()
assert (x.groupby(['arch','origin','clock','i']).size()==3).all()
key=['arch','origin','clock'];v=x.groupby(key+['i'],as_index=False).agg(worker=('queue','first'),cpu=('cpu','first'),R=('confirm','mean'),H=('held','mean'),A=('mean','mean'),F=('over1','mean'),E=('final','mean'),after=('after','mean'),RMST=('confirmation','mean'),pub=('coverage','mean'),over=('over','sum'),late=('late','sum'),wall=('ms95','mean'),cpu_ms=('cpu_ms','mean'),cross=('cross','sum'),no_frame=('coverage',lambda w:sum(w==0)))
v['scene']=v.i//6
idm=x.drop_duplicates('arch').sort_values('arch')[['arch','model','p','solver','weight','pool','engine','base']].copy()
idm['id']=['V%02d'%n for n in range(len(idm))];save(idm,'architecture')
ids=dict(zip(idm.arch,idm.id));v['id']=v.arch.map(ids);v['clock']=v.clock.astype(float)
save(v.drop(columns='arch'),'traces')
def table(group,f):
 t=v.groupby(['origin','clock','id']+group,as_index=False).agg(n=('i','size'),R=('R','mean'),H=('H','mean'),A=('A','mean'),F=('F','mean'),E=('E','mean'),post=('after','mean'),RMST=('RMST','mean'),fresh=('pub','mean'),over=('over','sum'),late=('late','sum'),cross=('cross','sum'),cpu_ms=('cpu_ms','mean'),mean_track_p95=('wall','mean'))
 save(t,f)
table(['worker','cpu'],'strata');table(['scene'],'scenes')
s=pd.read_csv(j/'curve_front.csv');s['id']=s.arch.map(ids)
s=s.rename(columns={'ms':'mean_track_p95','R':'mean_confirmed_of_24','H':'mean_retained_of_24','pareto':'descriptive_front'})
save(s.drop(columns='arch'),'curves')
w=pd.read_csv(j/'III_paired.csv');w.candidate=w.candidate.map(ids);w.reference_id=w.reference_id.map(ids);assert w.candidate.notna().all() and w.reference_id.notna().all()
save(w,'paired')
t=v[(v.origin=='cold_edges')&(v.clock==50)]
f=t.groupby('i',as_index=False).agg(confirm=('R','sum'),held=('H','sum'),A=('A','mean'),E=('E','mean'),fresh=('pub','mean'),over=('over','sum'),worker=('worker','first'))
save(f,'failures');print(f[f.i.isin([8,14,20])].round(3));print(idm.iloc[:,1:].to_string(index=False))
print(t.groupby('id').agg(R=('R','sum'),H=('H','sum'),A=('A','mean'),E=('E','mean')).round(3).sort_values('R').tail())
train=json.load(gzip.open('ctx/fit/0.gz'));rows=[]
for name,u in train['models'].items():
 for ep in train['curves'][name]:
  rows.append(dict(model=name,base=u['base'],params=u['parameters'],epoch=ep['epoch'],selected=ep['epoch']==u['epoch'],train=np.mean(ep['train']),held_BCE=np.mean(ep['held']),std=np.mean(ep['sd']),grad=np.mean(ep['grad']),seconds=ep['seconds']))
save(pd.DataFrame(rows),'fit')
t=pd.concat([pd.DataFrame(q).assign(model=k) for k,q in train['scores'].items()])
save(t.groupby(['model','p'],as_index=False).agg(n=('i','size'),R=('confirm','sum'),H=('held','sum'),A=('mean','mean'),E=('final','mean'),CPU_ms=('cpu_ms','mean')),'inner')
print(t.groupby('model')[['confirm','held','mean','final']].mean().round(3))
print(a[a.queue=='events'].groupby('state')[['recovery14','recovery28']].count())
