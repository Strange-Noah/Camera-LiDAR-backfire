"""Private, truth-free equivalence gate on predeclared d28a records. No new sensor access."""
import os,time,sys,json,re
from pathlib import Path
from unittest.mock import patch
import parallel_d28a as p, tier3_bundle
from parallel_d28a import g,f,digest,ensure,enc
D=Path(__file__).resolve().parents[1]
ROOT=g.ref(p.PLAN)
TAG='v02-codec1-d28a'
def source():
    return tier3_bundle.build(g.modules)

def fingerprint(src):
    return {k:digest(v.encode()) for k,v in src.items()}

def verify_pin():
    p.pinned()
    pin=json.loads((D/'codec.code.json').read_bytes())
    ensure(re.fullmatch('[0-9a-f]{40}',pin['revision']) and
           set(pin['files'])=={'tier3_gate.py','ballot3.py','tier3_bundle.py','parallel_d28a.py'},'code set')
    for name,h in pin['files'].items():
        ensure(digest((D/'V0.2'/name).read_bytes())==h,'adapter version')
    return pin

def cases(meta,m,cache):
    result=[]
    # Deterministic sample. One per camera for each accepted Fit, no outcome selection.
    fits=sorted(set(meta['population'])-set(m['order']))
    ensure(len(fits)==2,'fit pair')
    for s in fits:
        for c in range(6):
            u=min(u for u,k in meta['inputs'][s]['tasks'].items() if k==c)
            x=cache[u]
            ensure(x['key'].startswith(g.base+'v02-') and x['key'].endswith('/episodes/'+u+'.bin'),'fit scope')
            result.append((u,x))
    # First dense front track in the signed order. Provisional journal, never accepted as a batch here.
    path=g.ref('v02-s000b00-d28a')
    spec=json.loads(g.get(path+'spec.json'))
    expected=json.loads(g.get(path+'expected.json',spec['expected']))
    ensure(spec['parent']==p.BASE and spec['modules']==fingerprint(g.modules()) and spec['scope']=='run','dense inputs')
    ensure(expected['episodes']==next(f.batches(meta['inputs'][m['order'][0]]['tasks'],66)),'batch identity')
    u=expected['episodes'][0]
    j=json.loads(g.get(path+'journal/'+u+'.json'))
    key=path+'episodes/'+u+'.bin'
    idx=json.loads(g.get(key,j['index']['sha256']))
    ensure(j['uid']==u and j['spec']==digest(enc(spec)) and j['states']==320 and
           all(idx[k]==j[k] for k in ('bytes','parts','sha256')),'dense manifest')
    result.append((u,dict(key=key,**idx)))
    ensure(len({u for u,x in result})==13,'cases')
    return result

def read_proof(selection,src):
    tag=TAG;path=g.ref(tag)
    spec=json.loads(g.get(path+'spec.json'))
    ensure(spec['tag']==tag and spec['parent']==p.BASE and spec['modules']==fingerprint(src) and
           spec['scope']=='codec','test spec')
    expected=json.loads(g.get(path+'expected.json',spec['expected']))
    ensure(expected['episodes']==[u for u,x in selection],'sample order')
    r=g.accepted(tag)
    rows=r['checks']
    ensure(r['codec']=='d28a-critical-1' and len(rows)==13 and r['frames']==520,'all cases')
    for (u,x),y in zip(selection,rows):
        size=x['bytes'] if 'bytes' in x else sum(z['bytes'] for z in x['parts'])
        ensure(y['source']==x['sha256'] and y['before']==size and y['states']==320 and y['frames']==40
               and y['after']>0 and len(y['compact'])==64,'codec row')
    ensure(not g.exists(path+'temporary.grant'),'retired')
    for label,L in [('Fit',rows[:12]),('dense',rows[12:]),('overall',rows)]:
        print('CODEC',label,len(L),sum(x['before'] for x in L),sum(x['after'] for x in L),
              sum(x['members'] for x in L),flush=True)
    return digest(enc(r))

def run(meta,m,cache,selection,src):
    pin=verify_pin()
    path=g.ref(TAG)
    f.immutable(ROOT+'tier3-gate-v1.json',enc(dict(code=pin,base=p.BASE,modules=fingerprint(src),
                  order=[dict(uid=u,sha256=x['sha256']) for u,x in selection],test='fixed synthetic rotation only')))
    while True:
        if g.exists(path+'spec.json'):
            spec=json.loads(g.get(path+'spec.json'))
            ensure(spec['scope']=='codec' and spec['modules']==fingerprint(src),'codec id')
            if g.inspect(TAG,True):return read_proof(selection,src)
        else:
            ext,seen=p.slots()
            ensure(TAG not in seen,'unregistered codec')
            if ext+len(seen)<p.LIMIT:
                ensure(not g.s.list_objects_v2(Bucket=g.B,Prefix=path,MaxKeys=1)['KeyCount'],'existing claim')
                g.prefix=path;g.ttl=8700
                job=dict(mode='codec',tasks=[dict(uid=u) for u,x in selection],n=40,
                         cases=[dict(blob=g.read(x),n=40) for u,x in selection])
                with patch.object(g,'modules',lambda:src):
                    try:g.submit(TAG,job,7200,True)
                    except RuntimeError as exc:
                        if not str(exc).startswith('check exact remote slug before retry:'):raise
                        print('CONFIRM_EXISTING_ONLY',TAG,flush=True)
        time.sleep(40)

def main():
    verify_pin()
    meta,m,cache,_=p.prepare()
    selected=cases(meta,m,cache);src=source()
    return run(meta,m,cache,selected,src)

if __name__=='__main__':
    ensure(sys.platform=='darwin' and D==Path(os.environ['OCAMO_RUN_DIRECTORY']).resolve(),'runtime')
    os.umask(0o077)
    with (D/'ahead.lock').open('a+') as l:
        ensure(p.mac_d28a.exclusive(l),'ahead still live')
        print('GATE_BEGIN',os.getpid(),int(time.time()),flush=True)
        try:print('GATE_OK',f.retry_reads('codec',main),flush=True)
        except Exception as exc:
            import traceback
            print('GATE_BLOCKED',type(exc).__name__,[(Path(v.filename).name,v.lineno) for v in traceback.extract_tb(exc.__traceback__)[-6:]],flush=True)
            raise SystemExit(1) from None

