"""Blind gate using four existing compact journal digests. No additional predictions."""
import json,os,time,sys,hashlib
from pathlib import Path
from unittest.mock import patch
import speed_bundle as b,cpu_four as c
from cpu_four import p,g,r,ROOT,enc,digest,ensure,D
TAG='v02-speed1-d28a'
OLD='v02-s000b01-d28a-r1'
GATE='speed-gate-v1.json'

def worker():
    return b.build(g.modules)

def bind():
    ensure(g.get(ROOT+c.POLICY)==c.policy(),'cap')
    pin=json.loads((D/'speed.code.json').read_bytes())
    ensure(set(pin['files'])=={'fast_runtime.py','fast_window.py','speed_bundle.py','speed_handoff.py','test_speed.py','speed_gate.py'},'speed scope')
    for k,v in pin['files'].items():ensure(digest((D/'V0.2'/k).read_bytes())==v,'speed pin')
    return pin

def cases():
    meta=json.loads(g.get(g.ref(p.META)+'receipt.json',r.f.META_SHA))
    m=json.loads(g.get(ROOT+'matrix.json'))
    ensure(m['task_hash']==digest(enc(r.f.matrix(meta['population']))),'frozen')
    s=m['order'][0];src=g.ref(OLD)
    spec=json.loads(g.get(src+'spec.json'))
    ensure(spec['scope']=='run' and spec['modules']==r.gate.fingerprint(r.gate.source()),'reference')
    ids=json.loads(g.get(src+'expected.json',spec['expected']))['episodes']
    ensure(ids==p.graph(meta,m)[1][r.FAILED][2],'source keys')
    tasks=[]
    for i in (0,1,2,4):
        u=ids[i];j=json.loads(g.get(src+'journal/'+u+'.json'))
        ensure(j['uid']==u and j['spec']==digest(enc(spec)) and j['states']==320,'journal')
        idx=json.loads(g.get(src+'episodes/'+u+'.bin',j['index']['sha256']))
        ensure(all(idx[k]==j[k] for k in ('parts','sha256','bytes')),'index')
        tasks.append(dict(uid=u,camera=meta['inputs'][s]['tasks'][u],sha256=j['sha256'],bytes=j['bytes'],trace=j['trace']))
    return tasks,meta,s

def verify():
    plan=json.loads(g.get(ROOT+GATE))
    ensure(plan['code']==bind() and plan['modules']==r.gate.fingerprint(worker()),'gate pin')
    spec=json.loads(g.get(g.ref(TAG)+'spec.json'))
    ensure(spec['modules']==plan['modules'] and spec['scope']=='speed' and spec['parent']==p.BASE,'spec')
    report=g.accepted(TAG)
    ensure(len(report['checks'])==len(plan['cases'])==4 and not g.exists(g.ref(TAG)+'temporary.grant'),'gate closure')
    for a,v in zip(plan['cases'],report['checks']):
        ensure(all(v[k]==a[k] for k in ('uid','sha256','bytes','trace')) and v['states']==320,'drift')
        ensure(v['reuse']['pruned']>0 and v['reuse']['reuse']>0,'missing reuse')
    return digest(enc(report))

def submit():
    c.register()
    pin=bind()
    tasks,meta,s=cases()
    src=worker()
    data=enc(dict(code=pin,modules=r.gate.fingerprint(src),cases=tasks,reference=OLD,workers=4))
    r.ORIGINAL(ROOT+GATE,data)
    print('GATE_PLAN',digest(data),flush=True)
    if g.exists(g.ref(TAG)+'spec.json'):return
    front=g.accepted('v02-arc06-d28a')['scenes'][s]
    ext,own=p.slots()
    ensure(len(own)<4 and len(own)+ext<5 and TAG not in own,'no room')
    ensure(not g.s.list_objects_v2(Bucket=g.B,Prefix=g.ref(TAG),MaxKeys=1)['KeyCount'],'already claimed')
    g.prefix=g.ref(TAG);g.ttl=8700
    job=dict(mode='speed',tasks=tasks,n=40,anchors=r.f.input_ref(meta,p.META,s,'anchors'),
             front={str(k):g.sign(g.ref('v02-arc06-d28a')+f'front/{s}/{k}.bin',sha=front[k]['blob']['sha256'])
               for k in sorted({6}|{x['camera'] for x in tasks})})
    with patch.object(g,'modules',lambda:src):g.submit(TAG,job,7200,True)

def main():
    os.umask(0o077)
    ensure((D/'speed.handoff.json').exists(),'no handoff')
    with (D/'cpu-four.lock').open('a+') as h,(D/'ahead.lock').open('a+') as q:
        ensure(p.mac_d28a.exclusive(h) and p.mac_d28a.exclusive(q),'another scheduler')
        submit()

if __name__=='__main__':main()
