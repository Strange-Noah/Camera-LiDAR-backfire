"""Read-only independent receipt check. Run under the d28a environment.
Exit 0 requires both recovery receipts, full merged proof and all route checks.
Exit 2 means at least one proof is still missing. Does not open grants or raw inputs.
"""
import concurrent.futures as cf
import sys,datetime,time,json
import gateway as g

if __name__!='__main__':raise RuntimeError('standalone only')
if not __debug__:raise RuntimeError('assertions required')
g.connect()
import resume_five as v,parallel_d28a as p
from cloudio import digest,enc
r=v.ROOT
cfg=v.load(r+'five-v1.json','d0c46fe0f30dd27ae508a9b013d372a9bfcba4ec791510026e8a932cbbeb9aba')
assert cfg['cap']==5 and cfg['replay_processes']==1 and cfg['replay']==v.r.gate.fingerprint(v.replay_source(v.speed.worker()))
assert cfg['code']==v.load_pin()
record=v.load(v.RECOVERY+v.FIRST+'.json','87a557c3218a326a109e44bce3df8996faa15d2402625ebdebe5c0c70add6d97')
meta=v.load(g.ref(p.META)+'receipt.json',p.f.META_SHA)
m=v.load(r+'matrix.json')
assert m['task_hash']==digest(enc(p.matrix(meta['population'])))
A,B=p.graph(meta,m)
def par(f,seq,n=6):
 with cf.ThreadPoolExecutor(n) as w:return list(w.map(f,seq))
def tm(t):return datetime.datetime.fromtimestamp(t).strftime('%m-%d %H:%M:%S')
pop=meta['population'];order=m['order'];cams={s:entry['tasks'] for s,entry in meta['inputs'].items()}

import recover_io as o,priority_io as qp,zlib
plan=v.load(o.META+'plan.json',qp.PARENT)
if g.exists(o.META+'priority.json'):
 priority=v.load(o.META+'priority.json','034d9f69bfce696b881a8a43b4f84e3793882cf7850bcad35ab97957957fbaa7')
 assert priority['code']['revision']=='48745af7635f2c2d0633343b1c70f387073d32f3' and priority['cap']==5 and priority['priority']==list(qp.REPAIRS.values())
 print('priority plan verified')
def proof(t):
 q=g.ref(t)
 if not g.exists(q+'spec.json'): print('not admitted',t);return
 spec=v.load(q+'spec.json')
 assert spec['modules']==plan['workers'][spec['scope']] and spec['tag']==t and spec['parent']==o.p.BASE
 assert spec['scope']==('archive' if t.startswith('v02-arc') else 'replay')
 code=json.loads(zlib.decompress(g.get(q+'source.json.z')))
 assert o.r.gate.fingerprint(code)==spec['modules']
 e=v.load(q+'expected.json',spec['expected'])
 assert e==dict(episodes=[],n=40 if t==o.READ else None)
 h=v.load(q+'heartbeat.json') if g.exists(q+'heartbeat.json') else {}
 print(t,'source verified',spec['scope'],h.get('phase'),h.get('done'),h.get('part'),h.get('scene'),h.get('total'),h.get('kind'),tm(h['clock']) if h else 'no pulse')
 if not g.exists(q+'accepted.json'):return
 out=g.accepted(t)
 ack=v.load(q+'accepted.json')
 assert digest(enc(out))==ack['receipt']==h['sha256'] and not g.exists(q+'temporary.grant') and h['phase']=='ok'
 if t==o.READ:
  src=v.load(g.ref(v.r.HEAD)+'partial.json',v.ORIGINAL_PART)
  verified=o.validate_reverse(src,out)
  assert set(src)==set.union(*(set(x['journals']) for x in plan['history']))
  def check(item):
   tag,u,sha=item
   body=v.load(g.ref(tag)+'journal/'+u+'.json',sha)
   assert v.validate_journal(body,v.FAILED_SPEC if tag==v.FIRST else o.FAIL[tag][0],src[u],40)==u
  par(check,[(x['tag'],u,d) for x in plan['history'] for u,d in x['journals'].items()])
  finalkey=v.RECOVERY+v.FIRST+'-verified.json'
  if not g.exists(finalkey):print('reverse waiting for merge');return
  final=v.load(finalkey)
  assert final==dict(verified=verified,original=digest(enc(src)),history=plan['history'],last=t,receipt=digest(enc(out)),fresh=0,carried=56)
  ch=r+'checkpoints/000.json'
  if not g.exists(ch):print('reverse waiting on scene checkpoint');return
  scene=v.load(ch)
  assert set(scene)==set(cams[order[0]]) and all(scene[u]['sha256']==s for u,s in verified.items())
  print('REVERSE_ACCEPTED',digest(enc(final)),len(verified),sum(x['bytes'] for x in out['details']),sum(x['states'] for x in out['details']),len(scene),max(x['peak'] for x in out['details']))
  return dict(tag=t,receipt=ack['receipt'],proof=digest(enc(final)),checkpoint=digest(enc(scene)))
 assert t==o.ARC+'-r1'
 key=o.META+'front.json'
 if not g.exists(key):print('waiting for route receipt');return
 routes=v.load(key)
 assert routes['receipt']==ack['receipt'] and set(routes['routes'])==set(A[o.ARC])==set(out['scenes'])
 sizes={b['Key']:b['Size'] for tag in (o.ARC,t) for b in v.objects(g.ref(tag)+'front/')}
 def scene(s):
  tag=routes['routes'][s];assert tag==o.route(s,o.ARC,plan)
  rows=out['scenes'][s]
  assert len(rows)==7 and v.load(q+'front/'+s+'.json')==rows
  assert all(x['frames']==pop[s]['frames'] and sizes[g.ref(tag)+f'front/{s}/{i}.bin']==x['blob']['bytes'] for i,x in enumerate(rows))
  if tag==o.ARC:assert v.load(g.ref(tag)+'front/'+s+'.json')==plan['cached'][s]==rows
  return len(cams[s]),sum(x['blob']['bytes'] for x in rows)
 obs=par(scene,A[o.ARC])
 assert len(obs)==12 and sum(x[0] for x in obs)==942
 print('FRONTS_ACCEPTED',digest(enc(routes)),len(obs),7*len(obs),sum(x[1] for x in obs),out['pipeline']['channels'])
 return dict(tag=t,receipt=ack['receipt'],proof=digest(enc(routes)))
observed=par(proof,[o.ARC+'-r1',o.READ],2)
print('at',tm(time.time()),'confirmed',sum(bool(x) for x in observed))
if all(observed):print('verified proof set',digest(enc(observed)))
else:raise SystemExit(2)
