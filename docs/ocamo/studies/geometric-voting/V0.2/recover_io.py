"""d28a bounded IO recovery. Enter only through the original five-slot lock holder."""
import json,re,time
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
import resume_five as v
from resume_five import g,p,r,enc,digest,ensure,D,ROOT,HERE,replace
ARC='v02-arc03-d28a'
READ=v.FIRST+'-r2'
FIVE='d0c46fe0f30dd27ae508a9b013d372a9bfcba4ec791510026e8a932cbbeb9aba'
NINE='ab09636ae7a84e25adb67e789c05cdb6b89604800aef259f2776bf8cfe1e2c86'
FAIL={
 ARC:('3d8a8273d382815c4892a7a1e24239a9ef05a6fd1d3be924dbf1ad9aae1aa932',
      '148c8288b0e5fde353d66c8f7c54d55551eef2ff9d528de194dab6ba3edc526c'),
 v.FIRST+'-r1':('87fc6748e2203d28792d6a409f72ab09b4b4f0c87e1b9039dfe662541a398cba',
      'ff6f5d1aae7fdc743efd772dbe31bd942c836b4dec3f373c86ab0294ef08c603')}
META=ROOT+'io-recovery-v1/'
ORIGINAL=v.register
PREDICT=p.f.predict
FIVE_CLASS=v.Five

def package(mode):
    src=v.speed.worker()
    # Retry only temporary network failures. Integrity errors still abort.
    src['cloudio.py']=replace(src['cloudio.py'],'def fetch(item, data=None):',"""def fetch(item,data=None):
    for i in range(3):
        try:return _fetch(item,data)
        except OSError as e:
            if i==2 or str(e) not in ('transfer ConnectionError','transfer Timeout',
                    'transfer ReadTimeout','transfer ChunkedEncodingError',
                    'transfer http502','transfer http503','transfer http504'):raise
            time.sleep(15*(2**i))
def _fetch(item, data=None):""")
    if mode=='replay':
        src['reverse_only.py']=(HERE/'reverse_only.py').read_text()
        src['private_worker.py']=replace(src['private_worker.py'],'def work(job):',"""def work(job):
    import reverse_only
    return reverse_only.run(job)

def unused_work(job):""")
    else:
        ensure(mode=='archive','job type')
        src['fast_runtime.py']=replace(src['fast_runtime.py'],'            done[s]=[];pending=None',"""            if s in job['reuse']:
                done[s]=[]
                for k,(desc,ref) in enumerate(job['reuse'][s]):
                    b=fetch(ref)
                    ensure(digest(b)==desc['blob']['sha256'] and len(b)==desc['blob']['bytes'],'cached size')
                    rows=unpack(b)
                    ensure(len(rows)==desc['frames']==len(route[s][k]) and all(
                        x['source_sha']==digest(path(s,k,t).read_bytes()) for t,x in enumerate(rows)),'frame source')
                    done[s].append(desc)
                    del b,rows
                    jobs+=1
                    progress(job,'validated-front',scene=len(done),channel=k,seconds=time.monotonic()-wall)
                ensure(len(done[s])==7,'reuse coverage')
                persist(job['journal'][s],enc(done[s]))
                continue
            done[s]=[];pending=None""")
    for k,x in src.items():
        if k.endswith('.py'):compile(x,k,'exec')
    return src

def stopped(t,mode,mods):
    q=g.ref(t)
    s,h=[v.load(q+f+'.json',d) for f,d in zip(('spec','heartbeat'),FAIL[t])]
    ensure(s['tag']==t and s['parent']==p.BASE and s['scope']==mode and s['modules']==mods,'failure binding')
    ensure(g.terminal(t)=='ERROR' and not any(g.exists(q+k) for k in
        ('temporary.grant','receipt.json','accepted.json')),'failure state')
    return h,v.load(q+'expected.json',s['expected'])

def snapshot():
    five=v.load(ROOT+'five-v1.json',FIVE)
    ensure(five['code']==v.load_pin() and five['cap']==5 and five['predictions']==r.gate.fingerprint(v.speed.worker())
           and five['replay']==r.gate.fingerprint(v.replay_source(v.speed.worker())),'worker identities')
    meta=v.load(g.ref(p.META)+'receipt.json',p.f.META_SHA)
    m=v.load(ROOT+'matrix.json')
    ensure(m['task_hash']==digest(enc(p.matrix(meta['population']))) and len(meta['population'])==138,'matrix')
    A,B=p.graph(meta,m)
    keep=A[ARC]
    ensure(len(keep)==12 and sum(len(bs) for _,arc,bs in B.values() if arc==ARC)==942,'affected set')
    pulse,req=stopped(ARC,'archive',five['predictions'])
    ensure(pulse['phase']=='failed' and pulse['detail']=='transfer ConnectionError'
           and req==dict(episodes=[],n=None),'transfer')
    q=g.ref(ARC)+'front/'
    sizes={o['Key']:o['Size'] for o in v.objects(q)}
    cached={}
    for s in keep:
        if q+s+'.json' not in sizes:continue
        rows=v.load(q+s+'.json')
        ensure(len(rows)==7 and all(x['frames']==meta['population'][s]['frames'] and
               x['blob']['bytes']==sizes[q+s+'/'+str(i)+'.bin'] and len(x['blob']['sha256'])==64
               for i,x in enumerate(rows)),'front metadata')
        cached[s]=rows
    ensure(list(cached)==keep[:4],'complete journals only')
    src=v.load(g.ref(r.HEAD)+'partial.json',v.ORIGINAL_PART)
    old=v.load(v.RECOVERY+v.FIRST+'.json','87a557c3218a326a109e44bce3df8996faa15d2402625ebdebe5c0c70add6d97')
    ensure(old['original']==digest(enc(src)) and len(src)==56 and set(src)<=set(B[r.HEAD][2]),'original coverage')
    last=v.FIRST+'-r1'
    pulse,req=stopped(last,'replay',five['replay'])
    ensure(pulse['phase']=='reverse-read' and pulse['done']==4 and pulse['solved']==9 and pulse['total']==56
        and req['n']==40 and len(req['episodes'])==9 and set(req['episodes'])==set(old['remaining']),'interruption')
    def verify(t,items,sha):
        prefix=g.ref(t)+'journal/'
        ensure({a['Key'] for a in v.objects(prefix)}=={prefix+u+'.json' for u in items},'journal keys')
        def one(u):
            b=g.get(prefix+u+'.json',items[u])
            ensure(v.validate_journal(json.loads(b),sha,src[u],40)==u,'journal uid')
            return u,digest(b)
        with ThreadPoolExecutor(6) as ex:return dict(ex.map(one,items))
    prior=verify(v.FIRST,old['journals'],v.FAILED_SPEC)
    new=verify(last,dict.fromkeys(req['episodes']),FAIL[last][0])
    ensure(len(prior)==47 and digest(enc(new))==NINE and not prior.keys()&new.keys()
           and prior.keys()|new.keys()==src.keys(),'matched solve coverage')
    return dict(five=FIVE,failures=FAIL,matrix=m['task_hash'],keep=keep,cached=cached,
        original=digest(enc(src)),history=[dict(tag=v.FIRST,journals=prior),dict(tag=last,journals=new)],
        workers={mode:r.gate.fingerprint(package(mode)) for mode in ('archive','replay')})

def binding(src):
    return digest(enc([[u,x['sha256']] for u,x in src.items()]))

def reader(src):
    return dict(mode='replay',tasks=[],n=40,processes=1,binding=binding(src),
        reverse=[dict(uid=u,blob=g.read(x),bytes=sum(a['bytes'] for a in x['parts'])) for u,x in src.items()])

def validate_reverse(src,out):
    ensure(len(src)==56 and out['binding']==binding(src) and out['reports']==[] and out['proof']=={}
        and [x['uid'] for x in out['details']]==list(reversed(list(src))),'reverse identity')
    for row in out['details']:
        ref=src[row['uid']]
        ensure(row['states']==320 and row['sha256']==ref['sha256'] and
            row['bytes']==sum(a['bytes'] for a in ref['parts']),'reverse detail')
    return v.reconcile(src,src,out,40)

def route(s,ftag,record):
    if ftag!=ARC:return ftag
    ensure(s in record['keep'],'unknown scene')
    return ARC if s in record['cached'] else ARC+'-r1'

def archive_job(job,record):
    ensure(job['mode']=='archive' and job['keep']==record['keep'] and set(job['dest'])==set(job['keep'])
           and set(job['journal'])==set(job['keep']) and 'truth' not in job,'archive request')
    job['reuse']={}
    for s,row in record['cached'].items():
        del job['dest'][s]
        job['reuse'][s]=[[x,g.sign(g.ref(ARC)+f'front/{s}/{k}.bin',sha=x['blob']['sha256'])]
                         for k,x in enumerate(row)]
    return job

def archive_verify(out,record):
    pipe=out['pipeline']
    ensure(pipe['channels']==84 and pipe['workers']==4 and set(out['scenes'])==set(record['keep']),'front coverage')
    for s,rows in out['scenes'].items():
        ensure(len(rows)==7 and (s not in record['cached'] or rows==record['cached'][s]),'reused proof')
        ensure(v.load(g.ref(ARC+'-r1')+'front/'+s+'.json')==rows,'scene journal')
    return out

class Recovery(FIVE_CLASS):
    def retry_only(self,t,mode,seconds,build):
        if t in self.claimed:
            spec=v.load(g.ref(t)+'spec.json')
            ensure(spec['tag']==t and spec['parent']==p.BASE and spec['scope']==mode and
                spec['modules']==RECORD['workers'][mode],'retry identity')
            ensure(v.load(g.ref(t)+'expected.json',spec['expected'])==
                dict(episodes=[],n=40 if mode=='replay' else None),'no re-solve')
            return p.Pump.step(self,t,seconds,build)
        if not self.room():raise p.Pending()
        source=package(mode)
        ensure(r.gate.fingerprint(source)==RECORD['workers'][mode],'worker drift')
        with patch.object(g,'modules',lambda:source):
            return p.Pump.step(self,t,seconds,build)

    def step(self,tag,seconds,build):
        if tag==ARC:
            if tag not in self.final:
                out=self.retry_only(ARC+'-r1','archive',seconds,lambda:archive_job(build(),RECORD))
                self.final[tag]=archive_verify(out,RECORD)
                r.ORIGINAL(META+'front.json',enc(dict(receipt=digest(enc(out)),
                    routes={s:route(s,ARC,RECORD) for s in RECORD['keep']})))
                print('ARCHIVE_RESTORED',tag,12,flush=True)
            return self.final[tag]
        return super().step(tag,seconds,build)

    def replay(self,base,seconds,build):
        if base!=v.FIRST:return super().replay(base,seconds,build)
        src,n=self.sources_for(base)
        ensure(n==40 and RECORD['original']==digest(enc(src)),'partial source')
        out=self.retry_only(READ,'replay',seconds,lambda:reader(src))
        proof=validate_reverse(src,out)
        accepted=enc(dict(verified=proof,original=RECORD['original'],history=RECORD['history'],
            last=READ,receipt=digest(enc(out)),fresh=0,carried=56))
        r.ORIGINAL(v.RECOVERY+base+'-verified.json',accepted)
        print('REPLAY_VERIFIED',READ,len(proof),digest(accepted),flush=True)
        return dict(proof=proof)

def predict(meta,mtag,s,ftag,row,ids):
    return PREDICT(meta,mtag,s,route(s,ftag,RECORD),row,ids)

def register():
    global RECORD
    ORIGINAL()
    pin=json.loads((D/'io.code.json').read_bytes())
    ensure(set(pin['files'])=={'reverse_only.py','recover_io.py','test_recover_io.py'}
       and re.fullmatch('[0-9a-f]{40}',pin['revision']) and all(
            digest((HERE/k).read_bytes())==h for k,h in pin['files'].items()),'overlay pin')
    data=dict(snapshot(),code=pin)
    r.ORIGINAL(META+'plan.json',enc(data))
    RECORD=json.loads(enc(data))
    print('IO_REGISTERED',digest(enc(data)),flush=True)

def main():
    with patch.object(v,'register',register),patch.object(v,'Five',Recovery),patch.object(p.f,'predict',predict):
        v.main()
if __name__=='__main__':main()
