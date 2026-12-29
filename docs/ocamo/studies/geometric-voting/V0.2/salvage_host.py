"""One private CPU reader for the first failed Fit pressure session. No scheduler."""
import os,json,re
from cloudio import digest,ensure,enc
from panel import perturbation,blind,key
from prepare_v import CAM
import gateway as g
from handoff import terminal
SRC='v02-pressure0-d28a'
DST='v02-restore0-d28a'
PIN='9c4b87f833efcb853db3a4e64b0e441e6d74a0c41b94d6f3bede6de6e9004e5d'
def inputs():
    p=g.ref(SRC)
    d=json.loads(g.get(p+'spec.json',PIN))
    ensure(d['scope']=='pressure' and d['tag']==SRC and not g.exists(p+'temporary.grant'),'old pressure')
    h=json.loads(g.get(p+'heartbeat.json'))
    ensure(h['phase']=='failed' and h['kind']=='OSError' and terminal(SRC)=='ERROR','terminal required')
    expected=json.loads(g.get(p+'expected.json',d['expected']))['episodes']
    rec=g.read_old(g.P0)['selected'][0]
    approved={}
    for k,c in enumerate(CAM):
        for j in range(14):
            u=key('episode',rec['id'],c,j)
            q=perturbation(j,rec['Q'][c])
            approved[u]=digest(enc(blind(rec['poses'][c],[a[k] for a in rec['packets']],q)))
    ensure(set(expected)==set(approved) and len(expected)==84,'first fit only')
    paths={p+'episodes/'+u+'.bin':u for u in approved}
    r=g.s.list_objects_v2(Bucket=g.B,Prefix=p+'episodes/')
    ensure(not r['IsTruncated'] and r['KeyCount']==57 and sum(v['Size'] for v in r['Contents'])==6821304175,'snapshot')
    items={}
    for x in r['Contents']:
        u=paths[x['Key']]
        ensure(re.fullmatch('"[0-9a-f]{32}"',x['ETag']) and 0<x['Size']<300000000,'etag')
        items[u]=dict(uid=u,anchor=approved[u],size=x['Size'],etag=x['ETag'],path=x['Key'])
    return items
def run(action):
    ensure(action in ('check','restore','verify'),'readback actions only')
    g.connect();g.prefix=g.ref(DST);g.ttl=8700
    items=inputs()
    print('first Fit pressure files',len(items),flush=True)
    if action=='check':return
    if action=='restore':
        ensure(not g.s.list_objects_v2(Bucket=g.B,Prefix=g.prefix,MaxKeys=1)['KeyCount'],'duplicate')
        for t in items.values():
            args=dict(Bucket=g.B,Key=t.pop('path'),IfMatch=t['etag'])
            t['url']=g.s.generate_presigned_url('get_object',Params=args,ExpiresIn=g.ttl)
        return g.submit(DST,dict(mode='restore',n=40,tasks=list(items.values()),source=PIN),7200,True)
    if not g.inspect(DST,True):return
    r=g.accepted(DST)
    ensure(r['source']==PIN and r['replay_required'],'recovery only')
    found={v['uid']:v for v in r['recovered']}
    ensure(set(found)<=set(items) and len(found)==len(r['recovered']),'keys')
    for u,v in found.items():
        ensure(v['states']==320 and items[u]['size']==v['bytes'] and len(v['sha256'])==len(v['trace'])==64,'evidence')
    print('RESTORED_NOT_REPLAYED',len(found),sum(x['bytes'] for x in found.values()),'errors',r['failed'])
if __name__=='__main__':
    import sys
    run(sys.argv[1])
