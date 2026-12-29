"""d28a continuation. Drain the original full-format batch without cancelling it.
One process owns all later tasks. Only the d28a lock holder may freeze or score.
"""
import json,os,sys,time,subprocess,traceback,re
from unittest.mock import patch
from pathlib import Path
import tier3_gate as gate
from tier3_gate import g,f,p,enc,digest,ensure,ROOT,D
HEAD='v02-s000b00-d28a'
FAILED='v02-s000b01-d28a'
ORIGINAL=f.immutable
RECOVER=f.recover
BATCH=f.run_batch

def check_files():
    ensure(sys.platform=='darwin' and D==Path(os.environ['OCAMO_RUN_DIRECTORY']).resolve()
           and os.getuid()==D.stat().st_uid,'runtime')
    pin=json.loads((D/'critical.code.json').read_bytes())
    ensure(set(pin['files'])=={'tier3_run.py','tier3_gate.py','tier3_bundle.py','ballot3.py','parallel_d28a.py'}
           and re.fullmatch('[a-f0-9]{40}',pin['revision']),'control pin')
    for k,h in pin['files'].items():ensure(digest((D/'V0.2'/k).read_bytes())==h,'runtime hash')
    gate.verify_pin()
    return pin

def stage():
    with (D/'study.log').open('rb') as r:
        r.seek(max(0,r.seek(0,2)-524288))
        for line in reversed(r.read().splitlines()):
            if line.startswith(b'STAGE '):return line.split()[1].decode()
    raise ValueError('owner log')

class Handoff:
    def __init__(self):
        self.lock=(D/'d28a.lock').open('a+')
        self.owned=False
        self.waiting={}
    def save(self,k,b):
        if not self.owned and k.startswith(ROOT+'checkpoints/'):
            ensure(self.waiting.setdefault(k,b)==b,'checkpoint drift')
            return
        ensure(self.owned or k not in (ROOT+'predictions.json',ROOT+'scoring.json'),'freeze lock')
        ORIGINAL(k,b)
    def poll(self):
        if self.owned:return True
        state=json.loads((D/'controller.json').read_bytes())
        ensure(state['revision']==p.BASE,'owner revision')
        if p.mac_d28a.exclusive(self.lock):
            self.owned=True
            ensure(state['state'] in ('DRAINING_FULL_RECORDS','RESUME','START','TIER3_OWNER') or
                   (state['state']=='HALTED' and state.get('reason')=='scientific failure' and
                    stage() in (FAILED,HEAD)),'unexpected prior stop')
            mark('TIER3_OWNER',primary=True)
            for k,b in self.waiting.items():ORIGINAL(k,b)
            self.waiting.clear()
            return True
        ensure(state['state'] in ('DRAINING_FULL_RECORDS','RESUME','START','HALTED') and
               (stage().startswith(HEAD) or stage()==FAILED or stage().startswith('v02-fitfix')
                or stage()=='v02-arc06-d28a'),'unrelated owner')
        return False

def mark(state,primary=False,**kw):
    v=dict(revision=p.BASE,state=state,pid=os.getpid(),clock=time.time(),**kw)
    for name in ['critical.json']+(['controller.json'] if primary else []):
        q=D/name
        tmp=q.with_suffix('.tier3-tmp');tmp.write_bytes(enc(v));tmp.replace(q)
    print(state,kw,flush=True)

def pool_loss(tag,ids,n,modules):
    """Only a terminal execution pool loss. No algorithmic exceptions are whitelisted."""
    path=g.ref(tag)
    ensure(g.terminal(tag)=='ERROR' and not g.exists(path+'receipt.json') and
           not g.exists(path+'accepted.json'),'incomplete batch required')
    spec=json.loads(g.get(path+'spec.json'))
    h=json.loads(g.get(path+'heartbeat.json'))
    ensure(h.get('phase')=='failed' and h.get('kind')=='BrokenProcessPool' and not h.get('detail') and
           any(t[0]=='_base.py' for t in h['at']),'pool loss proof')
    ensure(spec['parent']==p.BASE and spec['modules']==modules and spec['tag']==tag and spec['scope']=='run','failed version')
    req=json.loads(g.get(path+'expected.json',spec['expected']))
    ensure(req==dict(episodes=ids,n=n),'failure identity')
    ensure(not g.exists(path+'temporary.grant'),'stale capabilities')
    listing=g.s.list_objects_v2(Bucket=g.B,Prefix=path+'journal/')
    ensure(not listing.get('IsTruncated'),'partial overflow')
    allowed={path+'journal/'+u+'.json':u for u in ids}
    recovered={}
    for entry in listing.get('Contents',[]):
        k=entry['Key'];u=allowed[k];raw=g.get(k);j=json.loads(raw)
        ensure(j['uid']==u and j['spec']==digest(enc(spec)) and j['states']==n*8,'pool journal')
        loc=path+'episodes/'+u+'.bin'
        idx=json.loads(g.get(loc,j['index']['sha256']))
        ensure(all(j[k]==idx[k] for k in ('bytes','sha256','parts')) and
               sum(v['bytes'] for v in j['parts'])==j['bytes'] and
               all(g.s.head_object(Bucket=g.B,Key=loc+'.part%03d'%i)['ContentLength']==v['bytes']
                   for i,v in enumerate(j['parts'])),'pool recovery')
        recovered[u]=dict(key=loc,sha256=j['sha256'],journal=digest(raw),trace=j['trace'],parts=j['parts'])
    if tag==FAILED:
        ensure(not recovered and len(ids)==18,'empty baseline retry')
    ORIGINAL(ROOT+'incident/'+tag+'.json',enc(dict(spec=digest(enc(spec)),pulse=digest(enc(h)),complete=sorted(recovered))))
    return recovered

class Critical(p.Pump):
    def __init__(self,handoff,src):
        super().__init__()
        self.owner=handoff;self.src=src
        self.full=gate.fingerprint(g.modules());self.lean=gate.fingerprint(src)
        self.reserving=not handoff.poll()
        if self.reserving:self.live.add(HEAD)
    def check_owner(self):
        held=self.owner.poll()
        if held and self.reserving:
            self.reserving=False
            self.live.discard(HEAD)
        return held
    def room(self):
        if not self.check_owner():
            current=stage()
            if current.startswith(HEAD) and g.exists(g.ref(current)+'spec.json'):self.claimed.add(current)
        return super().room()
    def step(self,tag,seconds,build):
        if not self.check_owner() and tag.startswith(HEAD):raise p.Pending()
        if tag.startswith('v02-score'):ensure(self.owner.owned,'score lock')
        expected=self.full if tag.startswith('v02-arc') or tag==HEAD else self.lean
        if tag.startswith(HEAD+'-') and g.exists(g.ref(tag)+'spec.json'):
            self.claimed.add(tag)
            if json.loads(g.get(g.ref(tag)+'spec.json'))['modules']==self.full:expected=self.full
        if tag in self.claimed:
            spec=json.loads(g.get(g.ref(tag)+'spec.json'))
            ensure(spec['tag']==tag and spec['parent']==p.BASE and spec['modules']==expected,'mixed revision')
            return super().step(tag,seconds,build)
        ensure(tag not in (HEAD,FAILED),'never resubmit original')
        if tag.startswith('v02-arc'):return super().step(tag,seconds,build)
        def prepare():
            job=build()
            if job['mode']=='run' or job.get('resume'):
                job['processes']=1 if tag.startswith(FAILED) or '-r2' in tag else 2 if '-r1' in tag else 3
                ensure('truth' not in job,'blind only')
            return job
        with patch.object(g,'modules',lambda:self.src):
            return super().step(tag,seconds,prepare)
    def recover(self,tag,ids,n):
        path=g.ref(tag)
        if g.exists(path+'heartbeat.json') and json.loads(g.get(path+'heartbeat.json')).get('kind')=='BrokenProcessPool':
            x=pool_loss(tag,ids,n,self.full if tag.startswith(HEAD) and json.loads(g.get(path+'spec.json'))['modules']==self.full else self.lean)
            ORIGINAL(path+'partial.json',enc(x))
            return x
        return RECOVER(tag,ids,n)

def run_batch(tag,ids,meta,mtag,s,ftag,front_row):
    if tag!=FAILED:return BATCH(tag,ids,meta,mtag,s,ftag,front_row)
    # Attempt zero has no journal. Never synthesize an accepted or partial object in its directory.
    recovered={};n=meta['population'][s]['frames']
    for attempt in (1,2):
        current=tag+f'-r{attempt}'
        pending=[u for u in ids if u not in recovered]
        if not pending:break
        partial=g.ref(current)+'partial.json'
        if g.exists(partial):
            prev=json.loads(g.get(partial))
            ensure(set(prev)<=set(pending),'partial mismatch')
            recovered.update(prev);continue
        try:
            report=f.step(current,40500,lambda:f.predict(meta,mtag,s,ftag,front_row,pending))
        except ValueError as e:
            if str(e)!='terminal failure':raise
            recovered.update(f.recover(current,pending,n))
            time.sleep(15*(2**attempt))
            continue
        ensure(set(report['proof'])==set(pending),'missing predictions')
        layouts={v['uid']:v['parts'] for v in report.get('reports',[]) if 'parts' in v}
        recovered.update({u:dict(key=g.ref(current)+'episodes/'+u+'.bin',sha256=h,
                       **({'parts':layouts[u]} if u in layouts else {})) for u,h in report['proof'].items()})
        break
    ensure(set(recovered)==set(ids),'expired retry budget')
    # Scoring may see only validated data. Recover partial artifacts via a separate
    # blind replay session; no extra optimizer jobs for complete batches.
    partials={u:x for u,x in recovered.items() if 'journal' in x}
    if partials:
        def build():
            job=f.predict(meta,mtag,s,ftag,front_row,list(partials))
            job['mode']='replay';job['resume']=True
            for t in job['tasks']:
                prev=partials[t['uid']]
                t.pop('out');t.pop('pieces',None)
                t.update(trace=prev['trace'],blob=g.read(prev))
            return job
        proof=f.step(tag+'-check',40500,build)['proof']
        ensure(proof=={u:x['sha256'] for u,x in partials.items()},'partial replay')
    return recovered


def serve(owner):
    pin=check_files()
    meta,m,cache,ordered=p.prepare()
    src=gate.source()
    proof=gate.read_proof(gate.cases(meta,m,cache),src)
    arcs,batches=p.graph(meta,m)
    ensure(FAILED in batches and HEAD in batches,'frozen tags')
    pool_loss(FAILED,batches[FAILED][2],40,gate.fingerprint(g.modules()))
    lock=dict(code=pin,base=p.BASE,preflight=proof,matrix=m['task_hash'],modules=gate.fingerprint(src),
              codec='d28a-critical-1',full_prefixes=[HEAD,'two accepted Fit manifests'],
              retry=FAILED+'-r1',score='unchanged metrics after global freeze')
    ORIGINAL(ROOT+'critical-v1.json',enc(lock))
    ctl=Critical(owner,src)
    ensure({HEAD,FAILED}<=ctl.claimed,'missing original claims')
    mark('TIER3_PUMP',primary=False,existing=len(ctl.claimed))
    with patch.object(f,'immutable',owner.save),patch.object(f,'step',ctl.step),patch.object(f,'recover',ctl.recover),patch.object(f,'run_batch',run_batch):
        p.drive(ctl,meta,m,cache,ordered)
    ensure(owner.owned and not owner.waiting,'closure')
    mark('SCORES_PERSISTED',primary=True)

def main():
    os.umask(0o077)
    with (D/'ahead.lock').open('a+') as guard:
        ensure(p.mac_d28a.exclusive(guard),'other lookahead running')
        check_files()
        owner=Handoff()
        try:
            subprocess.Popen(['/usr/bin/caffeinate','-i','-w',str(os.getpid())],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
            mark('CHECKING_TIER3')
            f.retry_reads('critical',lambda:serve(owner))
        except Exception as exc:
            frames=[(Path(v.filename).name,v.lineno) for v in traceback.extract_tb(exc.__traceback__)[-8:]]
            mark('TIER3_STOP',kind=type(exc).__name__,frames=frames)
            raise SystemExit(1) from None
        finally:owner.lock.close()
if __name__=='__main__':main()

