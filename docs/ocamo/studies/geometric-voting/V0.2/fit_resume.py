"""Only two registered Fit scenes. One explicitly named session per invocation.
No formal-study code or labels. Inspect and retire a terminal job before any next one.
"""
import os,json,sys
from functools import lru_cache
import gateway as g
from cloudio import digest,enc,ensure
from panel import key,blind,perturbation
from prepare_v import CAM
from salvage_host import SRC,DST,PIN
BASE='214528679e4f9f9bfda0ae93dde0013f2416a8b8'
READER='f26dc2fa9961b104370c55b1f4e662f824611bbd'
SEQUENCE=('patch0','audit0','front1','pressure1','audit1')
def tag(k):
    ensure(k in SEQUENCE,'fit only')
    return 'v02-'+k+'-d28a'
@lru_cache(None)
def prior(t,rev):
    p=g.ref(t)
    ack=json.loads(g.get(p+'accepted.json'))
    ensure(ack['provider']=='COMPLETE' and ack['retired'] and ack['revision']==rev and not g.exists(p+'temporary.grant'),'closed')
    b=g.get(p+'spec.json');spec=json.loads(b)
    r=json.loads(g.get(p+'receipt.json',ack['receipt']))
    ensure(spec['tag']==t and spec['parent']==rev and r['spec']==digest(b),'previous receipt')
    for k,v in g.modules().items():
        if k not in ('private_worker.py','judge.py','salvage.py','selftest.py'):
            ensure(spec['modules'][k]==digest(v.encode()),'science revision')
    return r
@lru_cache(None)
def rec(i):
    v=g.read_old(g.P0)
    ensure(i in (0,1) and v['different_logs'] and len(v['selected'])==2,'Fit only')
    return v['selected'][i]
def tasks(i):
    r=rec(i);a={}
    for k,c in enumerate(CAM):
        order=sorted(range(14),key=lambda j:digest(enc([r['id'],k,j])))
        for h,j in enumerate(order):
            uid=key('episode',r['id'],c,j)
            anchor=blind(r['poses'][c],[p[k] for p in r['packets']],perturbation(j,r['Q'][c]))
            a[uid]=dict(anchor=anchor,camera=k,observation=key('obs',r['id'],c))
    ensure(len(a)==84,'pressure count')
    return a
def refs(t,rows):
    out={}
    for r in rows:
        u=r['uid']
        ensure(u not in out and r['states']==320 and len(r['trace'])==len(r['sha256'])==64,'journal')
        out[u]=dict(key=g.ref(t)+'episodes/'+u+'.bin',**{k:r[k] for k in ['sha256','trace','parts','bytes'] if k in r})
    return out
def recovered():
    r=prior(DST,READER)
    ensure(r['source']==PIN and r['replay_required'] and not r['failed'] and len(r['recovered'])==57,'restoration')
    a=refs(SRC,r['recovered'])
    ensure(set(a)<=tasks(0).keys() and sum(q['bytes'] for q in a.values())==6821304175,'original keys')
    return a
def all_outputs(i):
    old={} if i else recovered()
    t=tag('pressure1' if i else 'patch0');r=g.accepted(t)
    new=refs(t,r['reports'])
    ensure(set(new)==set(tasks(i))-set(old) and r['proof']=={u:x['sha256'] for u,x in new.items()},'disjoint coverage')
    return {**old,**new}
def verified(i):
    items=all_outputs(i)
    r=g.accepted(tag('audit'+str(i)))
    ensure(r['proof']=={u:v['sha256'] for u,v in items.items()} and r['inputs']==digest(enc(tasks(i))),'cross session replay')
    ensure(len(r['reports'])==84 and all(items[x['uid']]['trace']==x['trace'] for x in r['reports']),'exact traces')
    return items,r
def build(k):
    i=int(k[-1]);r=rec(i)
    if i:verified(0)
    if k=='front1':
        g.old.s=g.s;g.old.B=g.B
        _,_,images=g.old.development()
        rows=[images[r['id'],ch] for ch in CAM]+[r['keys']]
        return dict(mode='front',n=40,sources=[[g.sensor(x) for x in row] for row in rows],
            old=[g.read(g.history(g.FRONT,f'front/1/{j}.npz.zst')) for j in range(7)],
            dest=[g.out(f'front/{j}.bin') for j in range(7)])
    src=tag('front1') if i else 'v02-front0-d28a'
    fr=g.accepted(src) if i else prior(src,BASE)
    ensure(fr['old_compared'] and len(fr['blobs'])==7 and all(x['count']==40 for x in fr['blobs']),'front')
    front={str(j):g.sign(g.ref(src)+f'front/{j}.bin',sha=x['blob']['sha256']) for j,x in enumerate(fr['blobs'])}
    replay=k.startswith('audit')
    skip=set(recovered()) if k=='patch0' else set()
    old=all_outputs(i) if replay else {}
    items=[]
    for j,(u,row) in enumerate(tasks(i).items()):
        if u in skip:continue
        item=dict(**row,uid=u,journal=g.out('journal/'+u+'.json'),
                  legacy=g.read(g.history(f'v01-cpu{i}-1228a',f'episodes/{j:03d}.parquet')))
        if replay:item.update(blob=g.read(old[u]),trace=old[u]['trace'])
        else:
            name='episodes/'+u+'.bin'
            item.update(out=g.out(name),pieces=[g.out(name+f'.part{q:03d}') for q in range(48)])
        items.append(item)
    ensure(len(items)==(27 if k=='patch0' else 84),'fit scope')
    return dict(mode='replay' if replay else 'pressure',front=front,tasks=items,n=40)
def run(k,action):
    ensure(action in ('status','submit','verify','plan'),'command')
    t=tag(k);g.connect()
    g.prefix=g.ref(t)
    seconds=5400 if k=='front1' else 40500
    g.ttl=seconds+1500
    if action in ('status','verify'):
        state=g.inspect(t,action=='verify')
        if state and k.startswith('audit'):verified(int(k[-1]))
        return
    ensure(not g.s.list_objects_v2(Bucket=g.B,Prefix=g.prefix,MaxKeys=1)['KeyCount'],'existing attempt')
    job=build(k)
    g.submit(t,job,seconds,action=='submit')
if __name__=='__main__':run(*sys.argv[1:])
