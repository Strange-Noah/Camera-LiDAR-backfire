"""One metadata-only private CPU check. Never runs formal stages or a controller."""
import json,os,re,sys
import admission,formal,gateway as g
from cloudio import ensure,digest,enc
TAG='v02-coverage-d28a'

def build():
    key,legacy,_=formal.registration(admission.POSITIVE)
    old={s:dict(split=v['split'],tokens=v['tokens']) for s,v in legacy.items()}
    meta=formal.archives()['v1.0-trainval_meta.tgz']
    ensure(len(meta['parts'])==1,'metadata parts')
    names={k:g.sign(v['receipt'][:-5]+'.names',sha=v['members']['sha256']) for k,v in formal.parts().items()}
    return dict(mode='coverage',legacy=old,positive=g.sign(key,sha=admission.POSITIVE),
                names=names,meta=g.read(meta['parts'][0]))

def validate(r):
    ensure(r['scope']=='metadata coverage only' and r['positive']==admission.POSITIVE,'approval')
    ensure((r['old'],r['extension'],r['events'],r['logs'])==(18,120,10872,60),'counts')
    ensure(set(r['lengths'])<={'39','40','41'} and sum(r['lengths'].values())==138 and
           sum(int(k)*v for k,v in r['lengths'].items())==r['frames'],'lengths')
    ensure(r['members']==7*r['frames'] and r['states']==8*(78*r['frames']+6*40*18),'matrix')
    ensure(sum(r['archives'].values())==138 and all(re.fullmatch('[a-f0-9]{64}',r[k]) for k in ('matrix','routing','population')),'indexes')

def run(action):
    ensure(action in ('status','plan','submit','verify'),'command')
    ensure(re.fullmatch('[a-f0-9]{40}',os.environ['OCAMO_REVISION']),'pinned revision')
    g.connect();g.prefix=g.ref(TAG);g.ttl=5100
    if action in ('plan','submit'):
        ensure(not g.s.list_objects_v2(Bucket=g.B,Prefix=g.prefix,MaxKeys=1)['KeyCount'],'existing claim')
        ensure(not any(g.exists(g.ref(t)+'spec.json') for t in ['v02-meta-d28a']),'formal metadata exists')
        ensure(not g.exists(g.ref('v02-plan-d28a')+'registration.json'),'formal study exists')
        return g.submit(TAG,build(),3600,action=='submit')
    if not g.exists(g.prefix+'spec.json'):
        print('No existing coverage job');return
    spec=json.loads(g.get(g.prefix+'spec.json'))
    ensure(spec['scope']=='coverage' and spec['tag']==TAG and spec['parent']==os.environ['OCAMO_REVISION'],'scope')
    if g.inspect(TAG,action=='verify'):
        r=g.accepted(TAG);validate(r)
        ensure(not g.exists(g.prefix+'temporary.grant'),'grant')
        print('COVERAGE ONLY',digest(enc(r)),r)
if __name__=='__main__':run(sys.argv[1])
