from dispatch import *
base=Path('ctx')
def value(label,i):
 p=base/label/str(i);b=p.with_suffix('.gz').read_bytes()
 assert sha(b)==load(p.with_suffix('.verified'))['sha256']
 return json.loads(gzip.decompress(b))
def schedule(label):
 if label=='motion':
  cams=[job('III',i)[0]['camera'] for i in range(24)]
  return 'motion',[(dict(i=0,stage='motion',conditions=[],tracks=T,allow={s:1 for t in T for s in t['tokens']},intrinsics=[[c['intrinsics'] for c in tr] for tr in cams]),load(base/'metadata.refs'))]
 if label=='fit':
  d=load(base/'prep/receipt');refs=dict(norm=norm)
  for i in range(84):
   v=value('prep',i)['cache']
   refs['t'+str(i)]=dict(key=d['keys'][str(i)+'cache'],bytes=v['bytes'],sha256=v['sha256'])
  return 'fit',[(dict(i=0,stage='fit',conditions=[],outputs=['C%d_%d'%(j,k) for j in range(6) for k in range(1,5)]),refs)]
 fit=value('fit',0);pack=value('motion',0)['packets'];raw=load(base/'raw.json');gate=load(base/'filter')
 shots=list(reps)+[i for i in range(24) if i not in reps]
 def config(name,p,b,k,lag=False):
  return cfg(name,p,0,'paper' if name=='O' else 'O0',2,pool='all' if name=='O' else 'visible',weight='uniform' if name=='O' else '1+.5tanh',clock=b,seed=20261127)|load('joint/deadline.json')|dict(lag=lag,repeat=k,origin='raw_jpeg_bin_motion',start='in-memory native messages')
 def entry(i,stage,conditions):
  t=T[i];cams=job('III',i)[0]['camera']
  assert [p['token'] for p in pack[str(i)]]==t['tokens']
  refs=dict(raw[str(i)],gate=gate,norm=norm,warmim=raw['-1']['im0'],warmpc=raw['-1']['pc0'])
  return dict(i=i,index=str(i)+stage,stage=stage,track=t,camera=cams,packets=pack[str(i)],models=fit['models'] if stage!='native' else {},conditions=conditions),refs
 def cases(i,clocks):
  rows=[]
  for p in [1.,.025,.05]:
   for name in fit['models']:
    winner=name==fit['shortlist'][str(p)]
    for b in clocks:
     if not winner and b in [5,10,15,20]:continue
     for k in range(3 if winner and b!='calls' else 1):
      rows.append(config(name,p,b,k))
     if name!='C0' and b=='calls':rows.append(config(name,p,b,0,True))
  return rows
 if label=='natural':
  return 'validation',[entry(i,'native',[config('O',1.,'natural',r) for r in range(3)]) for i in shots]+[entry(i,'matched',cases(i,['B_O'])) for i in shots]
 if label=='fixed':
  return 'validation',[entry(i,label,cases(i,['calls',23.165933,50])) for i in shots]
 if label=='short':
  return 'validation',[entry(i,label,cases(i,[5,10,15,20])) for i in shots]
 raise ValueError(label)
