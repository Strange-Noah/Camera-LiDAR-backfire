"""d28a five-slot controller. Retain the frozen prediction graph and the score barrier."""
import os,sys,json,re,time,subprocess,traceback
from pathlib import Path
from unittest.mock import patch
from concurrent.futures import ThreadPoolExecutor
import throughput as former
from throughput import g,p,r,speed,ROOT,D,digest,enc,ensure
from tier3_bundle import replace

PREVIOUS='e48678764e874abd1f6c7b70abe57a86c1b55f0eed09d5baeac3d62250e6f558'
FIRST=r.HEAD+'-check'
FAILED_SPEC='0d02a7cc0071338eebf48b3499bfd7f5c73bb985ba947ed8591503774d76a869'
FAILED_PULSE='91ee0328a91b6f19f1ee03e88dfa6383ebd7e254490dfb11d7b1eef86b22b521'
ORIGINAL_PART='e7300f0f6fb2c69fca787a1e17447d371138d238076af592b1db2b5205f88247'
RECOVERY=ROOT+'replay-v1/'
SUFFIXES=('','-r1','-r2')
HERE=Path(__file__).resolve().parent

def replay_source(original):
    # The source stays identical through the solve and journal write. A retry
    # with all journals intact may need only the independent reverse pass.
    src=original.copy()
    src['replay_readback.py']=(HERE/'replay_readback.py').read_text()
    w=src['private_worker.py']
    w=replace(w,"==len(tasks)>0,'duplicate'","==len(tasks) and job.get('reverse') and job['mode']=='replay' and job.get('processes')==1,'replay only'")
    a=w.index('    # Independent consumer, reverse order.')
    b=w.index('    return dict(version=version(),reports=reports,proof=proof,wall=',a)
    w=w[:a]+"""    from replay_readback import verify
    proof,reverse=verify(job,reports,read_episode,records,audit)
"""+w[b:]
    src['private_worker.py']=replace(w,'reports=reports,proof=proof,wall=','reports=reports,proof=proof,reverse=reverse,processes=1,wall=')
    for n in ('private_worker.py','replay_readback.py'):compile(src[n],n,'exec')
    return src

def objects(prefix):
    return [v for page in g.s.get_paginator('list_objects_v2').paginate(Bucket=g.B,Prefix=prefix)
            for v in page.get('Contents',[])]

def load(k,sha=None):return json.loads(g.get(k,sha)) if sha else json.loads(g.get(k))

def validate_journal(body,sha,origin,n):
    u=body['uid']
    ensure(body['spec']==sha and body['states']==n*8 and body['frames']==n and
           body['trace']==origin['trace'] and body['sha256']==origin['sha256'] and
           body['bytes']==sum(piece['bytes'] for piece in origin['parts']),'replay journal mismatch')
    return u

def checkpoint(tag,src,ids,n,modules):
    path=g.ref(tag)
    spec=g.get(path+'spec.json',FAILED_SPEC if tag==FIRST else None)
    h=g.get(path+'heartbeat.json',FAILED_PULSE if tag==FIRST else None)
    pulse=json.loads(h);a=json.loads(spec)
    ensure(g.terminal(tag)=='ERROR' and not any(g.exists(path+suffix) for suffix in
           ['accepted.json','receipt.json','temporary.grant']),'unclean replay failure')
    ensure(a['tag']==tag and a['scope']=='replay' and a['modules']==modules and a['parent']==p.BASE,'failed replay source')
    req=load(path+'expected.json',a['expected'])
    ensure(req['n']==n and len(req['episodes'])==len(ids) and set(req['episodes'])==set(ids),'failed replay request')
    ensure(pulse.get('phase')=='failed' and pulse.get('kind') in
           ('BrokenProcessPool','ConnectionError','OSError','TimeoutError'),'non-infrastructure replay failure')
    if pulse['kind']=='BrokenProcessPool':
        ensure(not pulse.get('detail') and any(v[0]=='_base.py' for v in pulse['at']),'pool evidence')
    allow={path+'journal/'+u+'.json':u for u in ids}
    def verify(item):
        k=item['Key']
        ensure(k in allow,'foreign journal')
        u=allow[k];data=g.get(k)
        ensure(validate_journal(json.loads(data),digest(spec),src[u],n)==u,'journal key')
        return u,digest(data)
    with ThreadPoolExecutor(6) as pool:good=dict(pool.map(verify,objects(path+'journal/')))
    if tag==FIRST:ensure(len(good)==47 and len(ids)==56,'historic recovery')
    record=dict(tag=tag,provider='ERROR',spec=digest(spec),pulse=digest(h),
                journals=good,original=digest(enc(src)),remaining=sorted(set(ids)-set(good)))
    if tag==FIRST:ensure(digest(enc(record))=='87a557c3218a326a109e44bce3df8996faa15d2402625ebdebe5c0c70add6d97','historic journals')
    r.ORIGINAL(RECOVERY+tag+'.json',enc(record))
    print('REPLAY_CHECKPOINT',tag,len(good),len(ids)-len(good),digest(enc(record)),flush=True)
    return good

def prepare(job,orig,done):
    tasks=job['tasks']
    ensure(job.get('resume') and job['mode']=='replay' and 'truth' not in job and
           len(tasks)==len(orig) and {v['uid'] for v in tasks}==set(orig) and set(done)<=set(orig),'replay task set')
    for x in tasks:
        y=orig[x['uid']]
        ensure('out' not in x and 'pieces' not in x and x['trace']==y['trace'] and
               x['blob'][1]==y['sha256'] and x['blob'][2]=='pieces' and
               [link[1] for link in x['blob'][0]]==[z['sha256'] for z in y['parts']],'replay identity')
    job.update(processes=1,reverse=[dict(uid=x['uid'],blob=x['blob']) for x in tasks],
               carried={u:orig[u]['sha256'] for u in done},
               tasks=[x for x in tasks if x['uid'] not in done])
    return job

def reconcile(orig,done,report,n):
    needed=set(orig)-set(done)
    proof={u:v['sha256'] for u,v in orig.items()}
    ensure(report['processes']==1 and report['reverse']==proof and
           report['proof']=={u:proof[u] for u in needed},'independent replay')
    ensure(len(report['reports'])==len(needed) and {j['uid'] for j in report['reports']}==needed,'new rows')
    for j in report['reports']:
        e=orig[j['uid']]
        ensure(j['states']==n*8 and j['trace']==e['trace'] and j['sha256']==e['sha256'] and
               j['bytes']==sum(x['bytes'] for x in e['parts']),'partial compare')
    return proof

class LocalStop(Exception):pass

class Five(former.Fast):
    def __init__(self,owner,src):
        super().__init__(owner,src)
        self.resumer=replay_source(self.optimized)
        self.identity=r.gate.fingerprint(self.resumer)
        self.blocks={};self.delay={};self.saved={};self.sources={};self.final={}
        for page in g.s.get_paginator('list_objects_v2').paginate(Bucket=g.B,Prefix=g.base+'v02-s',Delimiter='/'):
            for row in page.get('CommonPrefixes',[]):
                tag=row['Prefix'].split('/')[-2]
                if re.fullmatch(r'v02-s\d{3}b\d{2}-d28a-check-r[12]',tag):
                    self.claimed.add(tag)
                    self.known.add(tag.split('-check')[0])
    def room(self):
        # Five is the account ceiling, including other CPU work and pending claims.
        self.check_owner()
        return p.Pump.room(self)
    def step(self,tag,seconds,build):
        if tag in self.final:return self.final[tag]
        if tag.endswith('-check'):
            if not self.check_owner():raise p.Pending()
            result=self.replay(tag,seconds,build)
        else:result=super().step(tag,seconds,build)
        if tag.startswith('v02-s') and not tag.startswith('v02-score'):
            # Reuse only for the current traversal, never across controller starts.
            if tag.endswith(('-r1','-r2','-check')):self.final[tag]=result
        return result
    def sources_for(self,tag):
        if tag in self.sources:return self.sources[tag]
        base=tag.removesuffix('-check')
        source={};frames=set()
        for ending in SUFFIXES:
            q=g.ref(base+ending)
            if not g.exists(q+'partial.json'):continue
            data=load(q+'partial.json',ORIGINAL_PART if base+ending==r.HEAD else None)
            raw=g.get(q+'spec.json');spec=json.loads(raw)
            ensure(spec['scope']=='run' and spec['tag']==base+ending and spec['parent']==p.BASE and
                   spec['modules']==self.expected(base+ending,spec['modules']),'prediction binding')
            req=load(q+'expected.json',spec['expected'])
            ensure(not source.keys()&data.keys() and data.keys()<=set(req['episodes']),'partial overlap')
            frames.add(req['n'])
            def verify(u):
                ref=data[u]
                ensure(ref['key']==q+'episodes/'+u+'.bin','prediction path')
                row=load(q+'journal/'+u+'.json',ref['journal'])
                ensure(validate_journal(row,digest(raw),ref,req['n'])==u and
                       row['parts']==ref['parts'],'source journal')
            with ThreadPoolExecutor(6) as pool:list(pool.map(verify,data))
            source.update(data)
        ensure(source and len(frames)==1,'partial identity')
        self.sources[tag]=(source,frames.pop())
        return self.sources[tag]
    def replay(self,base,seconds,build):
        src,n=self.sources_for(base)
        prior={};evidence=[]
        for i,end in enumerate(SUFFIXES):
            tag=base+end
            old=tag==FIRST
            identity=self.fast if old else self.identity
            ids=set(src)-set(prior)
            if tag not in self.saved:
                if tag in self.claimed:
                    spec=load(g.ref(tag)+'spec.json',FAILED_SPEC if old else None)
                    ensure(spec['modules']==identity and spec['scope']=='replay' and spec['tag']==tag
                           and spec['parent']==p.BASE,'replay source')
                    q=load(g.ref(tag)+'expected.json',spec['expected'])
                    ensure(q['n']==n and set(q['episodes'])==ids and len(ids)==len(q['episodes']),'pending set')
                else:
                    ensure(not old,'original claim missing')
                    if time.monotonic()<self.delay.get(tag,0):raise p.Pending()
                try:
                    with patch.object(g,'modules',lambda:self.resumer):
                        out=p.Pump.step(self,tag,seconds,lambda:prepare(build(),src,prior))
                except ValueError as exc:
                    if str(exc)!='terminal failure':raise
                    try:good=checkpoint(tag,src,ids,n,identity)
                    except ValueError as why:
                        if str(why)=='Kaggle status':raise
                        raise LocalStop('replay validation blocked') from why
                    self.saved[tag]=good
                    if i+1<len(SUFFIXES) and not old:
                        self.delay[base+SUFFIXES[i+1]]=time.monotonic()+30*(2**i)
                else:
                    ensure(not old,'failed claim unexpectedly accepted')
                    proof=reconcile(src,prior,out,n)
                    final=enc(dict(verified=proof,original=digest(enc(src)),history=evidence,
                        last=tag,receipt=digest(enc(out)),fresh=len(ids),carried=len(prior)))
                    r.ORIGINAL(RECOVERY+base+'-verified.json',final)
                    print('REPLAY_VERIFIED',tag,len(proof),digest(final),flush=True)
                    return dict(proof=proof)
            got=self.saved[tag]
            ensure(set(got)<=ids,'journal overlap')
            evidence.append(dict(tag=tag,journals=got))
            prior.update(got)
        raise LocalStop('replay retry budget')
    def cycle(self,ready,op):
        self.eligible=False
        for tag in sorted(ready,key=lambda k:k not in self.known):
            if tag in self.blocks:continue
            if tag not in self.known and not self.room():
                self.eligible=True
                break
            try:op(tag)
            except p.Pending:
                self.known.add(tag);self.eligible=True
            except (LocalStop,ValueError) as exc:
                # Only isolate failures for this task. Never commit a missing key,
                # reinterpret a science failure as a retry or swallow controller drift.
                if not isinstance(exc,LocalStop) and str(exc) not in (
                    'terminal failure','expired retry budget','scientific failure'):raise
                self.blocks[tag]=str(exc)
                self.known.discard(tag)
                print('TASK_BLOCKED',tag,str(exc),flush=True)
            else:
                self.known.discard(tag);self.eligible=True
    def pause(self):
        if self.blocks and not self.eligible and not self.live:
            print('UNRESOLVED',sorted(self.blocks),flush=True)
            raise ValueError('independent work exhausted')
        super().pause()

def register():
    former.register()
    pin=load_pin()
    prev=load(ROOT+former.RUN,PREVIOUS)
    ensure(prev['cap']==4 and p.LIMIT==5 and p.BASE==os.environ['OCAMO_REVISION'],'lineage')
    record=enc(dict(previous=PREVIOUS,code=pin,cap=5,provider_limit=p.LIMIT,
        predictions=prev['modules'],replay=r.gate.fingerprint(replay_source(speed.worker())),
        replay_processes=1,replay_attempts=3,first=FAILED_SPEC,first_partial=ORIGINAL_PART,
        failures='hold failed branch, require all predictions and reverse proofs before scoring'))
    r.ORIGINAL(ROOT+'five-v1.json',record)
    print('FIVE_VERIFIED',digest(record),flush=True)

def load_pin():
    pin=json.loads((D/'five.code.json').read_bytes())
    ensure(set(pin['files'])=={'resume_five.py','replay_readback.py','test_resume_five.py'} and
           re.fullmatch('[0-9a-f]{40}',pin['revision']),'five revision')
    for name,h in pin['files'].items():ensure(digest((HERE/name).read_bytes())==h,'five code drift')
    return pin

def main():
    os.umask(0o077)
    ensure(sys.platform=='darwin' and len(sys.argv)==1 and p.LIMIT==5,'host')
    with (D/'cpu-four.lock').open('a+') as a,(D/'ahead.lock').open('a+') as b:
        ensure(p.mac_d28a.exclusive(a) and p.mac_d28a.exclusive(b),'already active')
        owner=r.Handoff()
        try:
            ensure(owner.poll(),'primary still active')
            subprocess.Popen(['/usr/bin/caffeinate','-i','-w',str(os.getpid())],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
            r.mark('FIVE_CHECK',cap=5)
            r.f.retry_reads('five gate',register)
            with patch.object(r,'Critical',Five):
                r.f.retry_reads('five',lambda:r.serve(owner))
        except Exception as exc:
            frames=[(Path(v.filename).name,v.lineno) for v in traceback.extract_tb(exc.__traceback__)[-8:]]
            r.mark('FIVE_STOP',kind=type(exc).__name__,frames=frames)
            raise SystemExit(1) from None
        finally:owner.lock.close()
if __name__=='__main__':main()
