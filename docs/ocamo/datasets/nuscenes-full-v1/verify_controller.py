"""Metadata verification after R2 ingestion. Only run in an approved cloud project."""
from indexed_controller import *
def verifyjob(tag,assignment,worker,group,partial=False):
 import collections
 inlinks={'index':s.generate_presigned_url('get_object',Params={'Bucket':bucket,'Key':os.environ['NUSCENES_PRIOR_INDEX_KEY']},ExpiresIn=3000)}
 sources={}
 def loadone(i):
  run=new+'runs/'+assignment[i]+'/'
  receipt=json.loads(get(run+files[i]['name']+'.json'))
  assert receipt['file']==files[i] and receipt['source_etag_verified']
  if i in (11,12):
   if i==11:assert receipt['sha256']=='c5f5169875eead4874fc345235e3fc9a4b60dcad42a18386a824a1d1d58f3ed6'
   if i==12:assert receipt['sha256']==mh
   return i,sign(key(i,0),False,3000),receipt['sha256']
  names=run+files[i]['name']+'.names'
  summary=receipt['members']
  assert summary['problem'] is None and summary['nonempty']>0 and s.head_object(Bucket=bucket,Key=names)['ContentLength']==16*summary['nonempty']
  return i,sign(names,False,3000),summary['sha256']
 ids=[i for i in assignment if i!=13]
 with cf.ThreadPoolExecutor(6) as pool:rows=list(pool.map(loadone,ids))
 for i,url,dg in rows:
  split='test' if i in (10,11) else 'trainval'
  if split not in sources:sources[split]={'sets':{}}
  if i in (11,12):
   inlinks['meta-'+split]=url
   sources[split]['meta']=dg
  else:
   inlinks['names-'+str(i)]=url
   sources[split]['sets'][str(i)]=dg
 if not partial:
  assert set(sources['trainval']['sets'])==set(map(str,range(10))) and set(sources['test']['sets'])=={'10'}
 out=new+'runs/'+tag+'/'
 assert not s.list_objects_v2(Bucket=bucket,Prefix=out,MaxKeys=1)['KeyCount']
 outlinks={k:(sign(out+k,True,3000),sign(out+k,False,3000)) for k in ['matched.json','failure.json']}
 env=dict(links=inlinks,outlinks=outlinks,group=group,sources=sources)
 job=pack(env,'links,outlinks,group,sources=[envelope[k] for k in ("links","outlinks","group","sources")]\n'+worker)
 put(out+'spec.json',dump(dict(tag=tag,assignment=assignment,sources=sources,worker=sha(worker.encode()),group=sha(dump(group)),utc=utc())))
 submit(tag,job,2400)

if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser()
 p.add_argument('--tag',required=True)
 p.add_argument('--split',choices=['all','test','trainval'],default='all')
 p.add_argument('--assignment',type=pathlib.Path,required=True,help='JSON file mapping archive indices to verified private job tags')
 p.add_argument('--groups',type=pathlib.Path,required=True,help='JSON file with public splits from groups.mjs')
 args=p.parse_args()
 if not re.fullmatch('[a-z0-9-]+',args.tag):p.error('bad tag')
 assignment={int(i):t for i,t in json.loads(args.assignment.read_text()).items()}
 if set(assignment)!=set(range(14)) or not all(re.fullmatch('[a-z0-9-]+',t) for t in assignment.values()):p.error('bad assignment')
 group=json.loads(args.groups.read_text())
 if args.split=='test':assignment={k:v for k,v in assignment.items() if k in (10,11)}
 if args.split=='trainval':assignment={k:v for k,v in assignment.items() if k<10 or k==12}
 verifyjob(args.tag,assignment,(root/('verify_test.py' if args.split=='test' else 'verify_members.py')).read_text(),group,partial=args.split!='all')
