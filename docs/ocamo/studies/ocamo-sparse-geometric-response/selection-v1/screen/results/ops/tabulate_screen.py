"""Paired reduction of the frozen task outputs. Only aggregate statistics leave the controller."""
from audit import *
import collections,csv,itertools,math
from collections import Counter,defaultdict
PUB=HERE/'results'
G=['original','0.5','5']
def valid(a):return [float(v)for v in a if v is not None]
def mean(a):
 a=valid(a);return sum(a)/len(a)if a else None
def pct(a,k):
 a=valid(a);return float(np.percentile(a,k))if a else None
def med(a):return pct(a,50)
def total(a):return sum(int(v)for v in a if v is not None)
def diff(a,b):return a-b if a is not None and b is not None else None
def fmt(v):
 if v is None:return ''
 if isinstance(v,(float,np.floating)):return format(v,'.9g')
 return int(v) if isinstance(v,(bool,np.bool_))else v
def table(k,rows):
 assert rows,k
 p=PUB/(k+'.csv')
 cols=list(dict.fromkeys(z for r in rows for z in r))
 with p.open('w',newline='')as f:
  w=csv.DictWriter(f,cols,lineterminator='\n')
  w.writeheader()
  for r in rows:w.writerow({a:fmt(v)for a,v in r.items()})
 return rows
def by(rows,*keys):
 d=defaultdict(list)
 for r in rows:d[tuple(r[k] for k in keys)].append(r)
 for a in sorted(d,key=str):yield dict(zip(keys,a)),d[a]
def col(rs,k):return [r.get(k) for r in rs]
def averages(rs,*keys):return {k:mean(col(rs,k)) for k in keys}
def delta(a,b):return [x-y for x,y in zip(a,b)if x is not None and y is not None]
def counts(d,tag):
 return {tag+'_n':len(d),tag+'_mean':mean(d),tag+'_median':med(d),tag+'_lower':sum(x<-1e-8 for x in d),tag+'_tie':sum(abs(x)<=1e-8 for x in d),tag+'_higher':sum(x>1e-8 for x in d)}
def scopes(x):
 for y in x:
  yield {**y,'area':'pooled'}
  yield {**y,'area':y['scene']}
def identity(x):
 i=x['task']['track']
 return dict(group=group(x['task']),scene='S'+str(x['scene']-11),track='T%02d'%(i-71))
def loops(xs):
 events=[];comparisons=[];cold=[];reasons=[];fail=[]
 for x in xs:
  z=identity(x);L=x['loops']
  for a,q in L.items():
   m=q['metrics'];tr=q['trace'];dt=col(tr,'done')
   cnt=Counter(t['kind']for t in tr)
   active_move=None if m['active']is None else m['active'] and m['moves']>0
   e=dict(**z,arm=a,**{k:m.get(k)for k in ('initial','H','stable','entry','cap','confirm','rises','after','active','preserved','breach','maximum','moves','harm','fresh','no_result','A','E','good','gap','over','p95','reason')},
    moved_safe=active_move,move=cnt['MOVE'],keep=cnt['KEEP'],p50=med(dt),max_s=max(dt),history_used=sum(t['history']>0 for t in tr),elapsed=sum(dt))
   events.append(e)
   for key,n in Counter(t.get('reason','unknown')for t in tr).items():reasons.append(dict(**z,arm=a,reason=key,n=n))
   if z['group']=='clock':
    fr=col(tr,'front_s');cold.append(dict(**z,arm=a,n=len(dt),front50=med(fr),front95=pct(fr,95),front_max=max(fr),wall_mean=mean(dt),wall50=med(dt),wall95=pct(dt,95),wall_max=max(dt),queue_max=max(col(tr,'queue')),over=m['over'],fresh=m['fresh'],late=sum(t['delivery']is not None and t['delivery']>=m['H'] for t in tr),none=m['no_result'],keep=cnt['KEEP'],move=cnt['MOVE'],initial=m['initial'],A=m['A'],E=m['E']))
   refs={'all'}
   if a in ('d1','d2','d3','d4'):refs.add('random')
   if a=='cross':refs.add('self')
   if a in ('past','current'):refs.add(a+'_direct')
   if a=='past':refs.add('current')
   if a=='past_direct':refs.add('current_direct')
   for b in sorted((refs&set(L))-{a}):
    base=L[b]['metrics']
    comparisons.append(dict(**z,arm=a,ref=b,**{k:diff(m[k],base[k])for k in ['A','E','stable','entry','cap','active','preserved','moves','harm','p95','fresh']}))
 table('events',events);table('decisions',reasons);table('event-pairs',comparisons)
 if cold:table('clock',cold)
 agg=[];pairs=[]
 for key,r in by(scopes(events),'area','group','arm'):
  f=[e for e in r if e['stable']is not None];n=[e for e in r if e['active']is not None]
  times=[t['done']for x in xs if group(x['task'])==key['group']and key['area']in ('pooled',identity(x)['scene']) and key['arm']in x['loops'] for t in x['loops'][key['arm']]['trace']]
  agg.append(dict(**key,n=len(r),far=len(f),near=len(n),stable=total(col(f,'stable')),cap=mean(col(f,'cap')),entry=mean(col(f,'entry')),confirm=total(col(f,'confirm')),rebound=sum(bool(v['confirm'] and v['rises']) for v in f),active=total(col(n,'active')),preserved=total(col(n,'preserved')),moved_safe=total(col(n,'moved_safe')),moved_any=sum(e['moves']>0 for e in n),first_breach=mean(col(n,'breach')),peak=mean(col(n,'maximum')),**averages(r,'A','E','good','initial'),**{k:total(col(r,k))for k in ('moves','harm','keep','move','fresh','no_result','history_used')},p50=med(times),p95=pct(times,95),max_s=max(times),gap=max(col(r,'gap'))))
 for key,r in by(scopes(comparisons),'area','group','arm','ref'):
  pairs.append(dict(**key,**counts(col(r,'A'),'A'),**counts(col(r,'E'),'E'),far=len(valid(col(r,'stable'))),near=len(valid(col(r,'active'))),**averages(r,'stable','cap','active','preserved','moves','harm','p95','fresh')))
 table('arms',agg);table('pairs',pairs)
 return agg,pairs,cold
def fixed(xs):
 ranking=[];windows=[];refs=[];dec=[];miss=[];anchors=[];f4=[];bank=[];margin=[];stats=[]
 for x in xs:
  z=identity(x)
  if z['group']=='clock':continue
  a=x['static'];n=0
  for r in a['records']:
   if r['status']!='ok':
    miss.append(dict(**z,reason=r['status'],frame=r['frame']+1));continue
   n+=1;v=r['methods'];base=v['all'];random=v['random']
   for k,w in v.items():
    if w is None or w['error']is None:miss.append(dict(**z,reason='no_winner_'+k,frame=r['frame']+1));continue
    anchor={'cross':'self','past':'current'}.get(k,'all')
    ranking.append(dict(**z,method=k,error=w['error'],hold=w['hold_error'],excess=w['excess'],rank=w['rank_nearest'],hit=w['hit'],all=diff(w['error'],base['error']),random=diff(w['error'],random['error']),ref=anchor,paired=diff(w['error'],v[anchor]['error'])if v[anchor]else None,covered=a['covered1'],hist=r['history_n']))
   windows.append(dict(**z,history=r['history_n'],full=r['history_n']==5,repeat=r.get('false_peak_repeat'),corr=r.get('rank_corr'),nearest_rank=base['rank_nearest'],all=base['error'],**r['temporal']))
   for k,u in r['reference'].items():
    if u is None:continue
    if k=='past' and not r['history_n']:continue
    b=v.get(k)
    if k in ('A','B'):b=v.get('self')
    score=b['error'] if b else None
    d=u['direct'];bin_='<=0.5' if d<=.5 else '(0.5,1]' if d<=1 else '(1,2]' if d<=2 else '>2'
    refs.append(dict(**z,method=k,bin=bin_,direct=d,projected=u['projected'],weighted=score,paired=diff(score,d),gain=int(d>1+1e-8 and score<=1+1e-8)if score is not None else None,loss=int(d<=1+1e-8 and score>1+1e-8)if score is not None else None))
   for kind in ('deciles','mean_over_wrong'):
    for k,arr in r.get(kind,{}).items():
     for j,p in enumerate(arr):
      if p:dec.append(dict(**z,contrast=kind,method=k,decile=j+1,n=p[0],abs=p[1],pos=p[2],neg=p[3],net=p[4]))
   if 'paired'in r:
    for k,w in r['paired']['rows'].items():
     anchors.append(dict(**z,scale='half' if k.startswith(('group_G','self','cross'))else 'full',method=k,status=w['status'],lp=w.get('lp_s'),**{s:w.get('variants',{}).get('strict',{}).get(s)for s in ['qp_s','accepted','violation']},wall=w.get('elapsed'),points=w.get('m'),equal=(w.get('equal')or {}).get('error'),selected=(w.get('selected')or{}).get('error')))
    stats.append(dict(**z,**{k:(b or {}).get('error')for k,b in r['paired']['merged'].items()}))
   if 'study'in r:f4.append((z,r['study']))
  bank.append(dict(**z,frames=n,nearest=a['nearest'],covered=a['covered1'],D=a['D'],H=a['H'],initial=a['start_error']))
 table('coverage',bank)
 if miss:table('unavailable',miss)
 agg=[]
 for key,r in by(scopes(ranking),'area','group','method','ref'):
  agg.append(dict(**key,n=len(r),covered=total(col(r,'covered')),hits=total(col(r,'hit')),**averages(r,'error','hold','excess','rank','all','random','paired'),median_rank=med(col(r,'rank')),**counts(valid(col(r,'paired')),'contrast'),hist_n=sum(q['hist']>0 for q in r),hist_error=mean(q['error']for q in r if q['hist'])))
 table('ranking',agg)
 table('ranking-tracks',[dict(**k,n=len(r),hits=total(col(r,'hit')),**averages(r,'error','hold','excess','rank','all','random','paired'))for k,r in by(ranking,'scene','group','track','method','ref')])
 time=[]
 for key,r in by(scopes(windows),'group','area'):
  for ix,u in [('all',r),('nonfirst',[q for q in r if q['history']]),('full',[q for q in r if q['full']])]:
   for a in ['mean','median','medoid','rank']:
    d=delta(col(u,a),col(u,'all'))
    time.append(dict(**key,window=ix,method=a,n=len(u),**averages(u,'repeat','corr','all','nearest_rank'),repeat_n=len(valid(col(u,'repeat'))),error=mean(col(u,a)),**counts(d,'paired')))
 table('windows',time)
 table('reference',[dict(**k,n=len(r),**averages(r,'direct','projected','weighted'),gain=total(col(r,'gain')),loss=total(col(r,'loss')),**counts(valid(col(r,'paired')),'difference'))for k,r in by(scopes([*refs,*[{**v,'bin':'all'}for v in refs]]),'area','group','method','bin')])
 if dec:
  table('deciles',[dict(**k,frames=len(r),points=total(col(r,'n')),**averages(r,'abs','pos','neg','net'))for k,r in by(scopes(dec),'area','group','contrast','method','decile')])
 if anchors:table('controls',anchors);table('checkerboard',stats)
 if f4:oracle(f4)
 return len(miss)
def oracle(groups):
 rows=[];cross=[];pairs=[];failed=[]
 for z,study in groups:
  for q in study:
   name=q['center']
   size=next((k for k in ['0.01','0.5','2','5'] if name.startswith(k)),name)
   if q['status']!='lp_ok':failed.append(dict(**z,center=name,version='LP',status=q['status']));continue
   versions={}
   for version,v in q['variants'].items():
    if not v['accepted']:failed.append(dict(**z,center=name,version=version,status=v['status']));continue
    g=study[0].get('variants',{}).get(version,{})
    cost=diff(v['excess'],g.get('excess'))
    before=q['equal_G_minus_Z'];after=v['G_minus_Z'];tol=1e-7
    side=lambda a: 'G' if a>tol else 'Z' if a<-tol else 'tie'
    row=dict(**z,center=name,category=size,version=version,offset=q['reference_error'],coverage=q['nearest_Z'],equal=before,weighted=after,order=side(before)+'>'+side(after),
     lp=q['gamma_lp'],low=int(q['gamma_lp']<=2e-5),gamma=v['gamma_qp'],floor=v['floor'],weak=min(v['min_sides']),both=v['held_positive_pairs'],both_equal=q['equal_two_sided']*64,at_G=v['GT_held_positive_pairs'],selected=v['selected_error_deg'],extra=v['excess'],cost=cost,uniform=v['rms_uniform'],rms=v.get('rms_to_G'),overlap=v.get('overlap'),mass=v['mass'],local=v['local']['e_after'],local_change=v['local']['e_after']-v['local']['e_before'],local_to_Z=v['local']['z_after']-v['local']['z_before'],m=q['m'],lp_s=q['lp_s'],qp_s=v['qp_s'],fit_s=q['elapsed'],wall_s=q['wall_s'])
    rows.append(row);versions[version]=row
    for tag,p in v.get('cross',{}).items():
     cross.append(dict(**z,center=name,category=size,version=version,support=tag,overlap=p['overlap'],tie=p['tie'],**{k:p[k]['error'] for k in ('equal','wG','wZ')}))
   if len(versions)==2:
    u,v=versions['strict'],versions['relaxed']
    pairs.append(dict(**z,center=name,category=size,**{k:diff(v[k],u[k]) for k in ['cost','selected','rms','uniform','overlap','both','gamma','local','weak']},strict=u['cost'],relaxed=v['cost']))
 if failed:table('failures',failed)
 if rows:
  table('centers',rows)
  table('center-summary',[dict(**k,n=len(r),near_tolerance=total(col(r,'low')),GtoZ=col(r,'order').count('G>Z'),ZtoG=col(r,'order').count('Z>G'),favorZ=sum(x['weighted']<-1e-7 for x in r),favorG=sum(x['weighted']>1e-7 for x in r),**averages(r,'equal','weighted','offset','coverage','lp','gamma','weak','both','both_equal','at_G','selected','cost','uniform','rms','overlap','mass','local','local_change','local_to_Z'))for k,r in by(scopes(rows),'area','version','category')])
 if pairs:
  table('relaxation',pairs)
  table('relaxation-summary',[dict(**k,n=len(r),**averages(r,'strict','relaxed','gamma','uniform','rms','overlap','both','selected','local'),**counts(valid(col(r,'cost')),'cost'))for k,r in by(scopes(pairs),'area','category')])
 if cross:
  table('support',[dict(**k,n=len(r),ties=sum(x['tie']>1 for x in r),**averages(r,'equal','wG','wZ','overlap'))for k,r in by(scopes(cross),'area','category','version','support')])
def timing(xs):
 def metrics(vals):
  a=valid(vals);return dict(n=len(a),mean=mean(a),median=med(a),p95=pct(a,95),maximum=max(a)if a else None,total=sum(a))
 times=defaultdict(list);usage=[]
 for x in xs:
  z=identity(x);th=x['threads']
  usage.append(dict(**z,setup=x['setup_s'],wall=x['wall_s'],rss_kib=x['rss_kib'],threads_after=th['after'],threads_before=th['before'],active_threads=th['active_ticks'],ticks=total(th['cpu_ticks'].values())))
  times[z['group']+'.wall'].append(x['wall_s'])
  times[z['group']+'.setup'].append(x['setup_s'])
  for a,b in x['loops'].items():
   for r in b['trace']:
    prefix='clock' if z['group']=='clock' else 'fixed'
    times[prefix+'.'+a].append(r['done'])
    times[prefix+'.all_arms'].append(r['done'])
    if prefix=='clock':times['front'].append(r['front_s'])
  if z['group']=='clock':continue
  for r in x['static']['records']:
   if r['status']!='ok':continue
   times['bank'].append(r['bank_s'])
   if r['frame']!=19:times['static'].append(r['total_s'])
   def add(label,q):
    if 'lp_s'in q:times[label+'.lp'].append(q['lp_s'])
    for k,v in q.get('variants',{}).items():times[label+'.'+k].append(v['qp_s'])
    if 'elapsed'in q:times[label+'.fit'].append(q['elapsed'])
    if 'wall_s'in q:times[label+'.overhead'].append(q['wall_s']-q['elapsed'])
   for k,q in r.get('paired',{}).get('rows',{}).items():add('half' if k.startswith(('self','cross','group_G'))else 'full',q)
   for q in r.get('study',[]):add('1B',q)
 table('usage',usage)
 table('timing',[dict(module=k,**metrics(a))for k,a in sorted(times.items())])
 if 'full.fit'in times and 'front'in times:
  m=lambda k:mean(times[k])
  overhead=m('1B.overhead')
  forecast=dict(setup_proxy=36*m('original.setup'),static=20160*m('static'),oracle=5364*(m('1B.fit')+overhead)+(1944-5364*len(times['1B.relaxed'])/len(times['1B.fit']))*m('1B.relaxed'),half=120960*m('half.fit'),full=32760*m('full.fit'),work=524160*m('fixed.all_arms'),online=1098240*m('clock.all_arms'))
  forecast={k:v/3600 for k,v in forecast.items()}
  admit=json.loads(get(P+'admission.json'))
  speed=min(2,admit['speed'])if admit['jobs']==2 else 1
  serial=sum(forecast.values())
  parallel=(serial-forecast['online']-forecast['setup_proxy'])/speed+forecast['online']+forecast['setup_proxy']
  budget=dict(hours=forecast,serial=serial,parallel=parallel,parallel_speed_proxy=speed,hourly=.08+8*.10/730,contingency=.15)
  (PUB/'forecast.json').write_bytes(pretty(budget))
def reduce_all():
 iv=inventory()
 PUB.mkdir(mode=0o700,exist_ok=True)
 xs=load_tasks(iv)
 assert xs
 inp=read_inputs()
 checks={x['task']['id']:verify(x,*inp)for x in xs}
 total_checks=dict(sum((Counter(v) for v in checks.values()),Counter()))
 print('verified',len(xs),total_checks,flush=True)
 loops(xs)
 if any('static'in x for x in xs):total_checks['static_missing']=fixed(xs)
 timing(xs)
 (PUB/'audit.json').write_bytes(pretty(dict(execution=REV,registration=plan.REG,plan=sha(enc(plan.make())),observed=len(xs),expected=38,checks=total_checks,missing=[t['id']for t in plan.tasks()if t['id']not in checks],by_task=checks,numpy=np.__version__,scipy=__import__('scipy').__version__)))
if __name__=='__main__':reduce_all()
