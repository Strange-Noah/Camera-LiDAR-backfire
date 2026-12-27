"""RunPod v2 one deployment only, pre-staged package, stock before create, no blind POST retries."""
import os,time,json,tomllib,datetime as dt,urllib.request as u,urllib.error,sys,hashlib
from pathlib import Path
ADA='NVIDIA RTX 4000 Ada Generation'
ALT='NVIDIA GeForce RTX 4090'
IMAGE='runpod/pytorch:2.1.0-py3.10-cuda11.8.0-devel-ubuntu22.04'
def api(path,data=None):
    c=tomllib.load(open(os.path.expanduser('~/.runpod/config.toml'),'rb'))
    req=u.Request('https://api.runpod.io/v2/'+path, json.dumps(data).encode() if data is not None else None,headers={'Authorization':'Bearer '+c['apikey'],'Content-Type':'application/json'})
    return json.load(u.urlopen(req,timeout=22))
def catalog():
    return api('catalog/gpus?include=AVAILABILITY&product=POD&count=1&cloud=SECURE')['gpus']
def choose(rows,allow_alt=False):
    for gid,limit in [(ADA,.28)]+([(ALT,.89)] if allow_alt else []):
        for g in rows:
            if g['id']!=gid or not g['secure'] or g['availability']=='NONE':continue
            dcs=[d['id'] for d in g.get('dataCenters',[]) if d['availability'] in ('HIGH','MEDIUM','LOW')]
            rate=g.get('price',{}).get('secure')
            if dcs and rate and rate<=limit:return gid,rate,dcs
def payload(choice,name,link,digest,seconds):
    gid,rate,dcs=choice
    assert 0<seconds<=5400 and (rate+.015)*seconds/3600<1.5
    entry="""import os,sys,hashlib,urllib.request as u,json,zlib,time
url=os.environ.pop('PF_START')
for i in range(5):
 try:
  raw=u.urlopen(url,timeout=35).read()
  assert hashlib.sha256(raw).hexdigest()==os.environ.pop('PF_HASH')
  break
 except Exception:
  if i==4:sys.exit(9)
  time.sleep(2**i)
obj=json.loads(zlib.decompress(raw))
scope={}
exec(compile(obj.pop('worker'),'worker.py','exec'),scope)
scope['main'](obj)
"""
    return dict(name=name,image=IMAGE,cloud='SECURE',gpu=dict(id=gid,count=1,minCudaVersion='11.8'),dataCenterIds=dcs,
        disk=80,ports=[],startJupyter=False,startSsh=False,globalNetworking=False,
        entrypoint=['/bin/bash','-c'],cmd=['exec timeout -k 30 '+str(seconds-180)+' python3 -u -c '+__import__('shlex').quote(entry)],
        env={'PF_START':link,'PF_HASH':digest},restarts=dict(policy='NEVER',terminateOnExit=True),
        stopAt=(dt.datetime.now(dt.timezone.utc)+dt.timedelta(seconds=seconds)).isoformat(timespec='seconds'))
def existing(name):
    data=api('pods')
    assert not data['pagination']['hasNextPage']
    return [p for p in data['pods'] if p['name']==name]
def view(p):
    return {k:p.get(k) for k in ('status','cloud','gpu','cost','createdAt','stopAt','startedAt','dataCenterId','restarts','disk','mounts')}
def acquire(name,link,digest,allow_alt,seconds=4800,waiting=900):
    assert name.startswith('pf14-dev-') and not existing(name)
    start=time.monotonic();n=0
    while time.monotonic()-start<waiting:
        n+=1
        try:v=choose(catalog(),allow_alt and time.monotonic()-start>100)
        except (urllib.error.URLError,TimeoutError):
            time.sleep(6);continue
        if v:
            print('offer',n,v,flush=True)
            try:pod=api('pods',payload(v,name,link,digest,seconds))
            except urllib.error.HTTPError as e:
                detail=e.read().decode(errors='replace')
                if e.code==400 and any(x in detail.lower() for x in ['capacity','no longer','not enough','no available','insufficient resources','no instances','no machines']):
                    if existing(name):raise RuntimeError('reconcile')
                    time.sleep(4);continue
                info=json.loads(detail) if detail.startswith('{') else {}
                print('request rejected',e.code,str(info.get('error',{}))[:200] if not any(s in detail for s in ('http','X-Amz','PF_START')) else 'redacted',flush=True)
                raise SystemExit(3)
            except (TimeoutError,urllib.error.URLError):
                time.sleep(12)
                [pod]=existing(name)
            assert pod['name']==name and pod['cloud']=='SECURE' and pod['gpu']['id']==v[0]
            print('created',n,view(pod),flush=True)
            return pod
        if n%6==1:print('no stock',n,flush=True)
        time.sleep(5)
    raise TimeoutError('no matching stock')
if __name__=='__main__':print(choose(catalog()))
