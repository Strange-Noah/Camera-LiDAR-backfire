"""Single disjoint verifier after the pressure pod has exited. No Test grants."""
from audit import verify
from packctl import *
from poll import existing,view,acquire,ADA
from botocore.exceptions import ClientError
import requests,os,tomllib,datetime as dt
import poll

def revoke(tag):
    st=json.load(open(tag+'.staged'))
    key=st['key']
    assert key==base+'temporary/'+tag+'-'+st['digest'][:16]
    assert not existing('pf14-dev-'+tag)
    try:
        data=get(key,st['digest'])
    except s.exceptions.NoSuchKey:return
    s.delete_object(Bucket=B,Key=key)
    try:s.head_object(Bucket=B,Key=key)
    except ClientError as e:
        if e.response['ResponseMetadata']['HTTPStatusCode']==404:return
        raise
    raise IOError('temporary grant still present')

def build(source,tag):
    assert tag!=source
    v=verify(source)
    assert v['accepted'] and v['pod_absent']
    old=base+source+'/'
    new=base+tag+'/'
    spec=json.loads(get(old+'spec.json',v['source']))
    assert spec['usage'].startswith('dev smoke') and spec['pack'].startswith('pack-')
    done=json.loads(get(old+'done',v['done_sha']))
    # This is a read-only audit, never an admission override or a production launch.
    assert done['measurement']['checks'][-1]['pass'] and done['measurement']['stats']['invalid']==0
    pkg=json.loads(get(base+spec['pack']+'/report'))
    assert all(e['sha256']==i for e,i in zip(pkg['packets'],done['input_sha256']))
    assert not s.list_objects_v2(Bucket=B,Prefix=new,MaxKeys=1)['KeyCount']
    revoke(source)
    print('parent absent, accepted, transient grant revoked',v,flush=True)
    files={};modules=[]
    for d,items in [('v12',['pf_backend.py','batch.py','check_gpu.py']),('v13',['scene.py','online13.py','transport.py']),('pf14',['pipeline.py','recover.py'])]:
        for n in items:files[n]=Path(d,n).read_text();modules.append(n)
    for n in ('environment.json','prepare_offline.py','restore_runtime.py'):files[n]=Path('v12',n).read_text()
    for n in ('requirements-target.txt','artifacts.json'):files[n]=Path(n).read_text()
    for k,y in files.items():
        if k!='recover.py':assert spec['dependencies'][k]==sha(y.encode())
    worker=Path('pf14/worker.py').read_text()
    assert sha(worker.encode())==spec['bootstrap']
    head,tail=worker.split("    runstep('pressure',",1)
    worker=head+"""    for name,(url,dg) in job['reader'].items():
        xfer(url,digest=dg,file=data/name)
    runstep('recover',[py,'recover.py',data],prj,env,watch=True)
    snap=json.loads((data/'snapshot.json').read_bytes())
    assert snap['recovered']==snap['duplicate_skipped']==528
    state('verified',measurement=snap,readback=True)
def main(j):
"""+tail.split('def main(j):\n',1)[1]
    compile(worker,'worker.py','exec')
    a=json.loads(files['artifacts.json'])
    rt=json.load(open('v12/registry.json'))['cuda']
    links={k:sign(a['root'].split(B+'/')[1]+k) for k in a['objects']}
    links['runtime.tar.gz']=sign(rt['key'])
    inputs=[sign(base+spec['pack']+'/input'+str(i)) for i in range(2)]
    reads={}
    for i,obj in enumerate(done['outputs']):
        for key,k in [('receipt'+str(i),'receipt'),('rows%d.gz'%i,'data')]:
            reads[key]=[sign(old+key),obj[k]['sha256']]
    descriptor=dict(parent=v,usage='Independent cold restart, read-only prior experiment, verifier only',tag=tag,
        recovery=sha(files['recover.py'].encode()),bootstrap=sha(worker.encode()),handoff=sha(Path(__file__).read_bytes()))
    put(new+'spec.json',enc(descriptor))
    obj=dict(freeze=sha(enc(descriptor)),worker=worker,files=files,modules=modules,runtime=rt,links=links,
             input=inputs,packets=pkg['packets'],reader=reads,out={'done':[sign(new+'done',True),sign(new+'done')]},state=sign(new+'state',True))
    content=zlib.compress(enc(obj),9)
    key=base+'temporary/'+tag+'-'+sha(content)[:16]
    put(key,content)
    st=dict(key=key,digest=sha(content),freeze=obj['freeze'],created=time.time())
    Path(tag+'.staged').write_bytes(enc(st))
    print('handoff staged',obj['freeze'],flush=True)
def launch(tag):
    st=json.load(open(tag+'.staged'))
    assert time.time()-st['created']<900 and sha(get(st['key']))==st['digest']
    claim=base+tag+'/claim.json'
    put(claim,enc(dict(freeze=st['freeze'],mode='verified-resume-ada',created=time.time())))
    try:put(claim,b'{}')
    except ClientError as exc:assert exc.response['ResponseMetadata']['HTTPStatusCode']==412
    else:raise RuntimeError('claim not exclusive')
    # Reuse a TLS session for the stock read and creation, without POST retries.
    sess=requests.Session()
    sess.headers.update(Authorization='Bearer '+tomllib.load(open(os.path.expanduser('~/.runpod/config.toml'),'rb'))['apikey'])
    def api(path,data=None):
        import urllib.error
        try:r=sess.request('GET' if data is None else 'POST','https://api.runpod.io/v2/'+path,json=data,timeout=(8,18),allow_redirects=False)
        except requests.RequestException:raise TimeoutError() from None
        if r.status_code>=400:
            import io
            raise urllib.error.HTTPError(path,r.status_code,'request',r.headers,io.BytesIO(r.content))
        return r.json()
    poll.api=api
    pod=acquire('pf14-dev-'+tag,sign(st['key'],ttl=2100),st['digest'],False,seconds=2100,waiting=1200)
    put(base+tag+'/created.json',enc(dict(data=view(pod),pod_id=pod['id'])))
if __name__=='__main__':
    source,tag=sys.argv[1:3]
    build(source,tag)
    launch(tag)

