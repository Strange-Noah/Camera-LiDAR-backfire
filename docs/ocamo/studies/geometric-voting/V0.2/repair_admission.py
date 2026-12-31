"""Repair a staged but unsent private d28a prediction. No access to labels.
Requires an exact provider lookup, a successful control lookup, a full
owner inventory and an empty output prefix. Only the disposable grant is
refreshed. A conditional audit marker fences each individual repair.
"""
import ast, json, os, re, subprocess, sys, time, zlib
from pathlib import Path

def inventory(t):
    from kaggle import api
    from kaggle.api.kaggle_api_extended import ApiGetKernelRequest
    from requests.exceptions import HTTPError
    own=os.environ['OCAMO_KAGGLE_OWNER']
    slug='ocamo-'+t
    def metadata(s):
        req=ApiGetKernelRequest()
        req.user_name=own
        req.kernel_slug=s
        with api.build_kaggle_client() as c:
            return c.kernels.kernels_api_client.get_kernel(req).metadata
    control='ocamo-v02-s058b01-d28a'
    md=metadata(control)
    if md.enable_gpu or md.enable_tpu or not md.is_private:raise ValueError('control metadata')
    if str(api.kernels_status(own+'/'+control).status).split('.')[-1]!='COMPLETE':raise ValueError('control status')
    seen=set()
    for page in range(1,41):
        rows=api.kernels_list(mine=True,page_size=80,page=page,sort_by='dateRun')
        for k in rows:
            owner,name=k.ref.split('/')
            if owner.lower()!=own.lower() or name in seen:raise ValueError('owner inventory')
            candidate=t.removeprefix('v02-').removesuffix('-d28a')
            if candidate in name or candidate in str(getattr(k,'title','')).lower():raise ValueError('possible session')
            seen.add(name)
        if len(rows)<80:break
    else:raise ValueError('incomplete inventory')
    if control not in seen or slug in seen:raise ValueError('lookup')
    if api.kernels_list(mine=True,search=slug,page_size=40):raise ValueError('provider search not empty')
    try:metadata(slug)
    except HTTPError as e:
        code=e.response.status_code
        if code not in (403,404):raise
    else:raise ValueError('existing provider session')
    try:api.kernels_status(own+'/'+slug)
    except ValueError as e:
        if 'Cannot access kernel' not in str(e):raise
    except HTTPError as e:
        if e.response.status_code!=404:raise
    else:raise ValueError('provider status exists')
    print('ABSENT',json.dumps(dict(total=len(seen),lookup=code,control='COMPLETE',similar=0)))

if __name__=='__main__' and sys.argv[1:2]==['inventory']:
    inventory(sys.argv[2])
    sys.exit(0)

import priority_io as q
from priority_io import g,v,p,r,ensure,enc,digest,D,HERE
FIRST='v02-s059b00-d28a'
FIRST_HASH='e9038857e44643711a50e7c459d321e26fb49f9916c8c0336c9a6e7adebca294'
GATEWAY='e8a5739b4bf642155a608d898398d8e237eef25377b24151a343dbd8c55cd57e'
SEND='6baca88ae7884cd56fe49ba8869a89ee5f23647efcbc55e0eb113c77b75c79e9'
ROOT=r.ROOT+'admission-repair-v1/'
def absent(tag):
    k=subprocess.run([os.environ['KAGGLE_PYTHON'],str(Path(__file__).resolve()),'inventory',tag],
        text=True,capture_output=True,timeout=160)
    lines=[a[7:] for a in k.stdout.splitlines() if a.startswith('ABSENT ')]
    if k.returncode or len(lines)!=1:
        raise ValueError('absence unconfirmed')
    return json.loads(lines[0])
def source():
    f=Path(g.__file__)
    ensure(digest(f.read_bytes())==GATEWAY and digest((HERE/'send_cpu.py').read_bytes())==SEND,'transport drift')
    programs=[s.value for s in ast.walk(ast.parse(f.read_text())) if isinstance(s,ast.Constant)
        and isinstance(s.value,str) and s.value.startswith('import base64,zlib,json,sys,tempfile,os')]
    ensure(len(programs)==1,'bootstrap')
    return programs[0]
def stage(tag):
    ensure(re.fullmatch(r'v02-s[0-9]{3}b[0-9]{2}-d28a',tag) and p.LIMIT==5,'regular prediction only')
    k=g.ref(tag)
    objects={a['Key'][len(k):]:a for a in v.objects(k)}
    ensure(set(objects)=={'spec.json','expected.json','source.json.z','temporary.grant'},'output present or incomplete')
    return objects['temporary.grant']['ETag']
def build(tag):
    prefix=g.ref(tag)
    etag=stage(tag)
    spec=v.load(prefix+'spec.json',FIRST_HASH if tag==FIRST else None)
    ident=digest(enc(spec))
    ensure(spec['tag']==tag and spec['parent']==p.BASE and spec['scope']=='run'
        and spec['seconds']==40500 and spec['abc']==g.abc and spec['control']==g.control_sha
        and spec['code']==GATEWAY,'task binding')
    bundle=g.get(prefix+'source.json.z')
    src=json.loads(zlib.decompress(bundle))
    ensure(src==v.speed.worker() and r.gate.fingerprint(src)==spec['modules'],'worker drift')
    five=v.load(r.ROOT+'five-v1.json',q.io.FIVE)
    ensure(five['predictions']==spec['modules'] and five['cap']==5,'worker registry')
    meta=v.load(g.ref(p.META)+'receipt.json',p.f.META_SHA)
    m=v.load(r.ROOT+'matrix.json')
    ensure(digest(enc(p.matrix(meta['population'])))==m['task_hash'] and len(meta['population'])==138,'population')
    s,arc,ids=p.graph(meta,m)[1][tag]
    expected=v.load(prefix+'expected.json',spec['expected'])
    ensure(expected==dict(episodes=ids,n=meta['population'][s]['frames']),'batch identity')
    ensure(not g.exists(r.ROOT+'checkpoints/%03d.json'%m['order'].index(s))
        and not g.exists(r.ROOT+'predictions.json'),'closed scene')
    plan=v.load(q.io.META+'plan.json',q.PARENT)
    where=q.io.route(s,arc,plan)
    front=g.accepted(arc+'-r1' if arc==q.io.ARC else arc)
    if arc==q.io.ARC:
        routes=v.load(q.io.META+'front.json')
        ensure(routes['receipt']==digest(enc(front)) and routes['routes'][s]==where,'front recovery')
    g.prefix=prefix
    g.ttl=spec['seconds']+1500
    job=q.io.PREDICT(meta,p.META,s,where,front['scenes'][s],ids)
    ensure(job['mode']=='run' and 'truth' not in job and [t['uid'] for t in job['tasks']]==ids,'blind inputs')
    job.update(processes=4,heartbeat=g.sign(prefix+'heartbeat.json',True),receipt=g.out('receipt.json'),
        spec=ident,modules=spec['modules'])
    payload=zlib.compress(enc(job),9)
    boot=source()%(src['cloudio.py'],g.sign(prefix+'source.json.z',sha=digest(bundle)),
        g.sign(prefix+'temporary.grant',sha=digest(payload)),'private_worker')
    compile(boot,'bootstrap.py','exec')
    return dict(tag=tag,spec=ident,episodes=len(ids),n=expected['n'],scope=spec['scope'],
        modules=digest(enc(spec['modules'])),source=digest(bundle)),etag,payload,boot
def repair(tag,execute):
    summary,etag,payload,boot=build(tag)
    summary.update(inventory=absent(tag),repair=digest(Path(__file__).read_bytes()))
    ext,active=p.slots()
    ensure(tag not in active and len(active)+ext<5,'CPU slot')
    ensure(etag==stage(tag),'claim changed')
    print('CONFIRMED_ABSENT',tag,summary['inventory']['total'],summary['episodes'],summary['n'],flush=True)
    if not execute:return
    key=ROOT+tag+'-once.json'
    ensure(not g.exists(key),'repair already attempted')
    grant=g.ref(tag)+'temporary.grant'
    g.put(key,enc(dict(summary,clock=time.time(),external=ext,active=sorted(active))))
    ensure(etag==stage(tag),'concurrent change')
    g.s.put_object(Bucket=g.B,Key=grant,Body=payload,IfMatch=etag)
    ensure(g.get(grant,digest(payload))==payload,'grant reread')
    cmd=[os.environ['KAGGLE_PYTHON'],str(HERE/'send_cpu.py'),tag,'40500']
    res=subprocess.run(cmd,input=boot.encode(),capture_output=True,timeout=150)
    if res.returncode:
        code=re.findall(r'\b(?:400|401|403|404|409|429|500|502|503|504)\b',res.stderr.decode(errors='ignore'))
        print('UNCONFIRMED',tag,res.returncode,code[-1:],flush=True)
        return False
    print('SUBMITTED',tag,flush=True)
    return True

if __name__=='__main__':
    ensure(sys.argv[1:] in (['preflight'],['restore']) and sys.platform=='darwin' and Path.cwd()==D,'entry')
    g.connect()
    repair(FIRST,sys.argv[1]=='restore')
