"""Offline delivery from the closed private archive on an approved analysis host.
Only pseudonymous scalar derivatives leave the private results prefix.
"""
from readback11 import *
import csv,io,gzip
from statistics11 import read,avg
def output(directory,table,rows):
 rows=list(rows)
 if not rows:raise ValueError(table+' has no records')
 with (directory/(table+'.csv')).open('x',encoding='utf-8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for x in rows for k in x)))
  w.writeheader()
  for x in rows:w.writerow({k:json.dumps(v,sort_keys=True,allow_nan=False) if isinstance(v,(list,dict)) else v for k,v in x.items()})
def build(reference,dest):
 dest.mkdir(mode=0o700,parents=True,exist_ok=False)
 audit=check(reference)
 assert not audit['submitted'] and not audit['pending'] and not any(audit['coverage_diff'].values())
 dump(dest/'coverage_diff.json',audit['coverage_diff'])
 raw=get(reference)
 summary=json.loads(gzip.decompress(read_data(raw['accepted']['summary/all'])))
 assert summary['matched']==len(audit['coverage_observed'])==30768
 header=['split','track','e','repeat','method']
 output(dest,'coverage_observed',(dict(zip(header,s)) for s in audit['coverage_observed']))
 output(dest,'coverage_expected',(dict(zip(header,s)) for s in expected()))
 output(dest,'event_metrics',({k:v for k,v in row.items() if k!='worker'} for row in summary['event_metrics']))
 for name in ['paired_deltas','clock_variability','timing','negative','raw_counts']:
  output(dest,name,summary[name])
 output(dest,'train_history',(dict(task=row['task'],epoch=epoch,step=step,loss=loss,gradient=gradient,examples=examples) for row in summary['training'] if not (row['task'].startswith('adapt') and not row['hard']) for epoch,step,loss,gradient,examples in row['history']))
 for group in ['table','contrasts']:
  for key,v in summary[group].items():output(dest,group+'_'+key,v)
 def frames():
  for key,ref in raw['accepted'].items():
   if key.split('/')[0] not in ['A','B','C','original','controlled']:continue
   item=json.loads(gzip.decompress(read_data(ref)))
   for case in item['events']:
    for j,r0 in enumerate(case['trace']):
     yield dict(task=key,e=case['e'],m=case['method'],repeat=case['repeat'],frame=j,**{k:r0.get(k) for k in ('arrival','begin','available','delivery','finish','solver_end','done','cpu','queue','over','kind','reason','queries','calls','e_before','e_after','valid','reliable')})
 output(dest,'frame_metrics',frames())
 figure(summary,dest)
def read_data(ref):
 from runtime11 import read as verified
 return verified(ref)
def figure(summary,dest):
 import matplotlib as mpl
 mpl.use('Agg')
 import matplotlib.pyplot as plt
 table=summary['table']['trajectory_mean']
 for split in ['inner','validation']:
  rows={(x['arm'],x['band']):x for x in table if x['split']==split}
  labels=sorted({m for m,b in rows if m!='Hold'})
  f,ax=plt.subplots(1,2,figsize=(12,6),sharey=True,layout='constrained')
  for j,(field,band,title) in enumerate([('stable','five','Stable recovery at 5°'),('active','half','Active preservation at 0.5°')]):
   ax[j].barh(labels,[100*rows[m,band][field] for m in labels],color=['#157267','#365d99'][j])
   ax[j].set(title=title,xlabel='Share (%)',xlim=(0,100));ax[j].grid(axis='x',alpha=.2)
  f.suptitle(split+'  |  All trajectories, six directions averaged within trajectory')
  f.savefig(dest/(split+'_stability.svg'));plt.close(f)
  if split!='validation':continue
  hardware=sorted({x['cpu'] for x in summary['timing']})
  for j,cpu in enumerate(hardware):
   f,ax=plt.subplots(figsize=(10,6),layout='constrained')
   for m in labels:
    subset=[q for q in summary['timing'] if q['cpu']==cpu and q['band']=='original' and q['m'].split('.')[0]==m]
    if not subset:continue
    # Each point uses exactly the same hardware, model, repeat and event scope.
    xx=[];yy=[]
    for q in subset:
     events=[r for r in summary['event_metrics'] if r['split']=='validation' and r['cpu']==cpu and r['method']==q['m'] and r['repeat']==q['rep'] and r['band']=='original']
     xx.append(q['p95']);yy.append(avg([z['A'] for z in events]))
    ax.scatter(xx,yy,label=m,alpha=.75)
   ax.axvline(174.775165,ls='--',color='grey');ax.set(title=cpu+'  |  Original starts',xlabel='All-frame wall P95 (ms) per replica and repeat',ylabel='Time-averaged error (degrees)');ax.legend(ncol=2)
   f.savefig(dest/f'clock_{j}.svg');plt.close(f)
if __name__=='__main__':build(load(sys.argv[1]),Path(sys.argv[2]))

