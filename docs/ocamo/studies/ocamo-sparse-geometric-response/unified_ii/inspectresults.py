from review import *
def loadcsv(n):
 def val(v):
  if not v:return None
  if v=='True':return 1
  if v=='False':return 0
  try:return float(v)
  except:return v
 return [{k:val(v) for k,v in x.items()} for x in csv.DictReader(open(out/(n+'.csv')))]
def printg(x,f,keys):
 for k,z in by(x,f).items():print(k,len(z),*[round(avg(z,a),4) if any(x.get(a)!=None for x in z) else '-' for a in keys.split()])
if __name__=='__main__':
 printg(loadcsv('selection_geometry'),lambda x:x['kind'],'visible bins lmin match margin')
 printg(loadcsv('lazy_hash'),lambda x:x['equal']==0,'ms')
 d=loadcsv('mech_detail')
 printg([x for x in d if x['module']=='U3'],lambda x:x['arm'],'prep selection')
 printg([x for x in d if x['module']=='U6'],lambda x:x['arm'],'fresh full calls')
 for k,z in by([x for x in d if x['module']=='U6'],lambda x:x['arm']).items():
  print(k,*[sum(y for y in l) for l in ([v['before']>1 for v in z],[v['before']>1 and not v['fresh'] for v in z],[v['fresh'] and v['error']>v['before']+1e-9 for v in z],[v['before']<=1 and v['error']>1 for v in z],[v['fresh'] and v['angle']<1e-9 for v in z])])
 printg([v for v in loadcsv('conditions') if v['key'].startswith('U3')],lambda x:x['key'].split('/')[2],'R H E')
 z=loadcsv('q_detail')
 for k,t in by(z,lambda x:(x['arm'],x['slot'])).items():
  print(k,len(t),*[tot(t,a) for a in ['coarse_calls','verification_calls','verify_queries','coarse_queries','exact_acceptance']],sum((x['verification_calls'] or 0)<2 for x in t),*[round(avg([x for x in t if x['confirmed_before']==b],'exact_acceptance'),3) for b in [0,1]])
 for k,t in by(loadcsv('u_detail'),lambda x:(x['p'],x['error']<=1)).items():print(k,len(t),round(tot(t,'saved')/tot(t,'visible'),3),round(avg(t,'moves'),4))
 for p in [.025,.05]:
  rows=[x for x in loadcsv('u_tracks') if x['i'] in [0,6,12,18] and x['key']==f'U/{p}/T2_A0']
  print('ref',p,tot(rows,'R'),tot(rows,'H'),avg(rows,'E'),avg(rows,'ms'))
  v=[x for x in load('VALIDATION_METRICS.json')['rows'] if x['name']=='F2MLP' and x['p']==str(int(p==.05))]
  print('cache',len(v),avg(v,'recall'))
