"""Mac-only d28a admission. Scope failed lookups to their precise claim, including replay."""
import json, os, re, runpy, subprocess, sys, time, zlib
from pathlib import Path
from unittest.mock import patch

SPECIAL = r'v02-s[0-9]{3}b[0-9]{2}-d28a(?:-check(?:-r[12])?|-r[12])'
ORDINARY = r'v02-s[0-9]{3}b[0-9]{2}-d28a'
HERE = Path(__file__).resolve().parent

def sibling(tag, other):
    return (other != tag and other.split('-d28a')[0] == tag.split('-d28a')[0]
            and bool(re.fullmatch(ORDINARY + r'(?:-r[12])?', other)))

def inventory(tag):
    # Kaggle search can return the base solve or an already completed retry.
    # Every such hit needs an exact private terminal identity and a local receipt.
    from kaggle import api
    from kaggle.api.kaggle_api_extended import ApiGetKernelRequest
    from requests.exceptions import HTTPError
    owner = os.environ['OCAMO_KAGGLE_OWNER']
    slug = 'ocamo-' + tag
    def metadata(key):
        req = ApiGetKernelRequest()
        req.user_name, req.kernel_slug = owner, key
        with api.build_kaggle_client() as c:
            return c.kernels.kernels_api_client.get_kernel(req).metadata
    def terminal(key):
        md = metadata(key)
        if not md.is_private or md.enable_gpu or md.enable_tpu:
            raise ValueError('control metadata')
        return str(api.kernels_status(owner+'/'+key).status).split('.')[-1]
    control = 'ocamo-v02-s058b01-d28a'
    if terminal(control) != 'COMPLETE':
        raise ValueError('control')
    seen = set()
    for page in range(1,41):
        rows = api.kernels_list(mine=True, page_size=80, page=page, sort_by='dateRun')
        for row in rows:
            user, key = row.ref.split('/')
            if user.lower()!=owner.lower() or key in seen or tag in key or tag in str(row.title).lower():
                raise ValueError('inventory')
            seen.add(key)
        if len(rows)<80:
            break
    else:
        raise ValueError('incomplete')
    if control not in seen or slug in seen:
        raise ValueError('identity')
    hits = api.kernels_list(mine=True, search=slug, page_size=40)
    if len(hits) >= 40:
        raise ValueError('search incomplete')
    related = {}
    for item in hits:
        user, key = item.ref.split('/')
        other = key.removeprefix('ocamo-')
        if (user.lower()!=owner.lower() or key not in seen or key!='ocamo-'+other
                or not sibling(tag,other) or other in related or tag in str(item.title).lower()):
            raise ValueError('possible match')
        state = terminal(key)
        if state not in ('COMPLETE','ERROR'):
            raise ValueError('possible active session')
        related[other] = state
    try:
        metadata(slug)
    except HTTPError as e:
        status = e.response.status_code
        if status not in (403,404):
            raise
    else:
        raise ValueError('metadata exists')
    try:
        api.kernels_status(owner+'/'+slug)
    except ValueError as e:
        if 'Cannot access kernel' not in str(e):
            raise
    except HTTPError as e:
        if e.response.status_code != 404:
            raise
    else:
        raise ValueError('status exists')
    print('ABSENT', json.dumps(dict(control='COMPLETE', total=len(seen), lookup=status,
                                    similar=0, terminal_siblings=related)))

if __name__=='__main__' and sys.argv[1:2] in (['--inventory'], ['--send']):
    if (sys.platform!='darwin' or os.environ.get('OCAMO_HOST_MODE')!='approved-mac-d28a'
            or len(sys.argv)<3 or not re.fullmatch(SPECIAL,sys.argv[2])):
        raise SystemExit(1)
    if sys.argv[1]=='--inventory':
        inventory(sys.argv[2])
        raise SystemExit(0)
    if sys.argv[3:]!=['40500']:
        raise SystemExit(1)
    from requests.exceptions import HTTPError
    del sys.argv[1]
    try:
        runpy.run_path(str(HERE/'send_cpu.py'),run_name='__main__')
    except HTTPError as e:
        if e.response is None or e.response.status_code!=429:
            raise
        from email.utils import parsedate_to_datetime
        value=e.response.headers.get('Retry-After','').strip()
        try:
            delay=int(value) if value.isdigit() else max(0,int(parsedate_to_datetime(value).timestamp()-time.time())+1)
        except (ValueError,TypeError,OverflowError,OSError):
            delay=0
        print('HTTP_429',delay)
        raise SystemExit(75)
    raise SystemExit(0)

import sender_guard as prev
from sender_guard import rate as m, g, p, r, v, enc, digest, ensure, D
from rate_guard import a

PARENT='ad9c13b696aa296f761d2c083358d02d22800e64cce5266eba5641a0697e0ea9'
KEY=m.ROOT+'queue-v1.json'
REVIEW={
 'v02-s093b00-d28a':'f21094b0117b074df4472fbb4817cfc7141596f6b44a7588d24cf212b01c9914',
 'v02-s098b00-d28a':'4bb7ede19d73007f9310e7cf5d2aabfee9e2349e744a25f4e82d1e9483984849'}
CHECK='v02-s099b00-d28a-check'
CHECK_SHA='a57d51e647a28b236334c18f04d2d44af13688fd0f1c2f178c35aa7fe6416a93'
EXTRA=(7200,14400)
PACE=60
original_register=prev.register
original_step=p.Pump.step

def absence(tag):
    pr=subprocess.run([os.environ['KAGGLE_PYTHON'],str(HERE/'queue_guard.py'),'--inventory',tag],
                      text=True,capture_output=True,timeout=160)
    rows=[s[7:] for s in pr.stdout.splitlines() if s.startswith('ABSENT ')]
    ensure(pr.returncode==0 and len(rows)==1,'absence unconfirmed')
    record=json.loads(rows[0])
    ensure(record['control']=='COMPLETE' and record['similar']==0,'absence unconfirmed')
    for other,status in record['terminal_siblings'].items():
        key=g.ref(other)
        ensure(sibling(tag,other) and not g.exists(key+'temporary.grant'),'absence unconfirmed')
        spec=v.load(key+'spec.json')
        ensure(spec['tag']==other and spec['parent']==p.BASE and spec['scope']=='run','sibling binding')
        if status=='COMPLETE':
            ensure(g.accepted(other)['spec']==digest(enc(spec)),'sibling acceptance')
        else:
            ensure(status=='ERROR' and g.exists(key+'partial.json') and
                   v.load(key+'heartbeat.json')['phase']=='failed','absence unconfirmed')
    return record

def stage(tag):
    ensure(re.fullmatch(SPECIAL,tag) and p.LIMIT==5,'repair scope')
    prefix=g.ref(tag)
    keys={x['Key'][len(prefix):]:x for x in v.objects(prefix)}
    ensure(set(keys)=={'expected.json','spec.json','source.json.z','temporary.grant'},
           'output present or incomplete')
    return keys['temporary.grant']['ETag']

def rebuild(ctl,tag,build):
    # Invoke the original, currently selected blind task builder. No reuse of stale URLs.
    prefix=g.ref(tag)
    etag=stage(tag)
    spec=v.load(prefix+'spec.json',CHECK_SHA if tag==CHECK else None)
    ident=digest(enc(spec))
    replay='-check' in tag
    scope='replay' if replay else 'run'
    ensure(spec['scope']==scope and spec['tag']==tag and spec['seconds']==40500 and
           spec['parent']==p.BASE and spec['abc']==g.abc and spec['control']==g.control_sha
           and spec['code']==a.GATEWAY and not g.exists(r.ROOT+'predictions.json'),'task binding')
    bundle=g.get(prefix+'source.json.z')
    src=json.loads(zlib.decompress(bundle))
    ensure(src==(ctl.resumer if replay else ctl.optimized) and
           r.gate.fingerprint(src)==spec['modules'],'worker drift')
    g.prefix=prefix
    g.ttl=spec['seconds']+1500
    job=build()
    if replay:
        ensure(job.get('resume') and job.get('processes')==1 and job.get('reverse')
               and all('out' not in x and 'pieces' not in x for x in job['tasks']),'replay only')
    else:
        job['processes']=1 if '-r2' in tag or tag.startswith(r.FAILED) else 3
    ids=[x['uid'] for x in job['tasks']]
    exp=v.load(prefix+'expected.json',spec['expected'])
    ensure(exp==dict(episodes=ids,n=job['n']) and len(set(ids))==len(ids) and
           job['mode']==scope and 'truth' not in job,'task set')
    job.update(spec=ident,modules=spec['modules'],heartbeat=g.sign(prefix+'heartbeat.json',True),
               receipt=g.out('receipt.json'))
    payload=zlib.compress(enc(job),9)
    boot=a.source()%(src['cloudio.py'],g.sign(prefix+'source.json.z',sha=digest(bundle)),
                     g.sign(prefix+'temporary.grant',sha=digest(payload)),'private_worker')
    compile(boot,'bootstrap.py','exec')
    return dict(tag=tag,spec=ident,episodes=len(ids),n=job['n'],scope=scope,
                modules=digest(enc(spec['modules'])),source=digest(bundle)),etag,payload,boot

def dispatch(tag,boot):
    try:
        out=subprocess.run([os.environ['KAGGLE_PYTHON'],str(HERE/'queue_guard.py'),'--send',tag,'40500'],
                           input=boot.encode(),capture_output=True,timeout=150)
    except (OSError,subprocess.TimeoutExpired):
        return 'UNKNOWN',0
    return prev.decode(out)

def cooldowns(tag):
    if tag not in REVIEW:
        return m.BACKOFF
    receipt=v.load(m.outcome(tag,3),REVIEW[tag])
    ensure(receipt['state']=='HTTP_429' and receipt['intent']==digest(g.get(m.intent(tag,3))),
           'reviewed throttle')
    return m.BACKOFF+EXTRA

class Queue(m.RateGuard):
    next_start=0
    reserve_until=0

    def room(self):
        return time.monotonic()>=max(self.next_start,self.reserve_until) and super().room()

    def pending(self,tag,build):
        if tag not in self.live:
            self.next_scan=0
        self.live.add(tag)
        if not hasattr(self,'observations'):
            self.observations={}
        obs=self.observations.setdefault(tag,dict(first=None,after=0))
        now=time.monotonic()
        if now<obs['after'] or now<self.next_start:
            raise p.Pending()
        obs['after']=now+120
        print('STATUS_PENDING',tag,flush=True)
        try:
            if not (re.fullmatch(ORDINARY,tag) or re.fullmatch(SPECIAL,tag)):
                # Non-prediction queries stay reserved. Never rebuild scoring here.
                raise p.Pending()
            def paced(t,boot):
                try:
                    return send(t,boot)
                finally:
                    self.next_start=time.monotonic()+PACE
            special=bool(re.fullmatch(SPECIAL,tag))
            send=dispatch if special else m.dispatch
            with patch.object(m,'BACKOFF',cooldowns(tag)), patch.object(m,'dispatch',paced), \
                    patch.object(a,'stage',stage if special else a.stage), \
                    patch.object(a,'absent',absence if special else a.absent), \
                    patch.object(a,'build',(lambda t:rebuild(self,t,build)) if special else a.build):
                self.reconcile_missing(tag,obs,now)
            if obs.get('first') is not None:
                self.reserve_until=max(self.reserve_until,obs['after']+30)
        except (ConnectionError,TimeoutError,subprocess.TimeoutExpired) as e:
            obs['first']=None
            print('ADMISSION_RECHECK',tag,type(e).__name__,flush=True)
        except ValueError as e:
            if str(e) not in ('absence unconfirmed','CPU slot','output present or incomplete'):
                raise
            obs['first']=None
            print('ADMISSION_HOLD',tag,flush=True)
        raise p.Pending()

def step(self,tag,seconds,build):
    # Catch at the inner lookup: replay() may be executing a suffixed retry
    # and the outer caller only knows the name of the original batch.
    fresh=tag not in self.claimed
    try:
        return original_step(self,tag,seconds,build)
    except ValueError as e:
        if (str(e)!='Kaggle status' or fresh or seconds!=40500 or
                not isinstance(self,Queue) or tag not in self.claimed):
            raise
        return self.pending(tag,build)
    finally:
        if fresh and tag in self.claimed:
            self.next_start=time.monotonic()+PACE

def record():
    pin=json.loads((D/'queue.code.json').read_bytes())
    ensure(set(pin['files'])=={'queue_guard.py','test_queue_guard.py'} and
           re.fullmatch('[0-9a-f]{40}',pin['revision']) and
           all(digest((HERE/k).read_bytes())==h for k,h in pin['files'].items()),'queue pin')
    ensure(g.get(prev.KEY,PARENT)==prev.record() and p.LIMIT==5,'sender lineage')
    g.get(g.ref(CHECK)+'spec.json',CHECK_SHA)
    for tag in REVIEW:
        cooldowns(tag)
    return enc(dict(parent=PARENT,cap=5,code=pin,reviewed=REVIEW,extra=EXTRA,
                    check=CHECK_SHA,pace=PACE,scope='blind predictions and replay only'))

def register():
    original_register()
    body=record()
    r.ORIGINAL(KEY,body)
    print('QUEUE_REGISTERED',digest(body),flush=True)

def main():
    ensure(sys.platform=='darwin' and Path.cwd()==D and
           os.environ.get('OCAMO_HOST_MODE')=='approved-mac-d28a','host')
    r.check_files()
    g.connect()
    with patch.object(r.f,'transient',prev.transport.transient):
        body=r.f.retry_reads('queue pin',record)
        if g.exists(KEY):
            ensure(g.get(KEY)==body,'queue drift')
    with patch.object(prev,'register',register),patch.object(m,'RateGuard',Queue), \
            patch.object(p.Pump,'step',step):
        prev.main()

if __name__=='__main__':
    main()
