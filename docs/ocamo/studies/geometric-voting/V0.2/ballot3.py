"""Tier 3 for d28a. A compact prediction is a distinct, explicitly versioned object.
No clean pose, scoring label, or camera condition is consulted when selecting fields.
"""
import hashlib
from itertools import chain
import numpy as np
from cloudio import digest,ensure
from bench import encode
import solver
SCHEMA='d28a-critical-1'

def unsigned(x):
    x=np.asarray(x)
    hi=x.max(initial=0)
    ensure(x.min(initial=0)>=0 and hi<=4294967295,'id range')
    a=x.astype('u1' if hi<=255 else '<u2' if hi<=65535 else '<u4')
    ensure(np.array_equal(x,a),'integer ids')
    return a

def tensor_digest(z):
    # Avoid another full-frame byte copy. Type, shape, item order and values matter.
    h=hashlib.sha256()
    def add(x):
        if isinstance(x,np.ndarray):
            h.update(b'A');h.update(encode([x.dtype.str,list(x.shape)]))
            if x.size:h.update(memoryview(np.ascontiguousarray(x)).cast('B'))
        elif isinstance(x,dict):
            h.update(b'D');h.update(encode([str(k) for k in x]))
            for y in x.values():add(y)
        elif isinstance(x,(list,tuple)):
            h.update(b'L');h.update(len(x).to_bytes(8,'little'))
            for y in x:add(y)
        else:h.update(b'S');h.update(encode(x))
    add(z)
    return h.hexdigest()

def membership(r):
    # Exactly one row per accepted assignment, in original voting order.
    # Only the expensive discrete choice survives. Derivable clusters/weights do not.
    c=r['chosen'];ptr=r['ptr']
    ensure(len(ptr)==len(r['index'])+1 and ptr[0]==0 and ptr[-1]==len(c),'offsets')
    return dict(counts=unsigned(np.diff(ptr)),frame=unsigned(c[:,0]),kind=unsigned(c[:,1]),
                src=unsigned(c[:,2]),dst=unsigned(c[:,3]))

def unpack_ids(row):
    return np.r_[0,np.cumsum(row['counts'].astype('i8'))],np.column_stack(
        [row[k].astype('i8') for k in ['frame','kind','src','dst']])

def compact(z):
    ensure('schema' not in z and len(z['raw'])==min(5,z['t']+1),'full source')
    U=z['U'];idx={v.tobytes():j for j,v in enumerate(U)}
    ensure(len(idx)==len(U),'pose uniqueness')
    def indices(a):return unsigned([idx[u.tobytes()] for u in a])
    pools=z['pools'];states=z['states']
    for a,b in [('A','B'),('C','U'),('C','G')]:
        ensure(np.array_equal(pools[a],pools[b]),'shared pool')
    # B, N, C and G score the same evidence. Keep every candidate, including losers.
    table=np.empty((len(U),11),dtype='<f8');seen=np.zeros(len(U),bool)
    for a in 'CNGB':
        ix=pools[a];rows=states[a]['table']
        overlap=seen[ix]
        ensure(table[ix[overlap]].tobytes()==rows[overlap].tobytes(),'score conflict')
        table[ix]=rows;seen[ix]=True
    ensure(seen.all(),'candidate coverage')
    decisions={}
    for a,v in states.items():
        save={k:x for k,x in v.items() if k not in ('table','rank','peaks','edges','refine')}
        if a=='R':
            # Auxiliary image tie resolution belongs to the historical implementation.
            save.update(rank=unsigned(v['rank']),peaks=unsigned(v['peaks']))
        if 'refine' in v:
            post=v['refine']['post']
            save['refine']=dict(code=v['refine']['code'],steps=v['refine']['steps'],
                                post=None if post is None else dict(stats=post['stats']))
        decisions[a]=save
    trace={}
    for name,ids in [('lines',pools['A']),('weak',pools['W']),('all',np.arange(len(U)))]:
        tr=z['traces'][name]
        ensure(np.array_equal(ids,tr['index']),'membership order')
        trace[name]=membership(tr)
    out=dict(schema=SCHEMA,t=z['t'],window=len(z['raw']),U=U,
        refs=dict(original=indices(z['old']['pool']),extended=indices(z['expanded']['pool']),
                  weak=indices(z['weak'])),source_count=len(z['old']['source']['idx']),
        keys={k:unsigned(pools[k]) for k in 'AWNC'},states=decisions,
        scores=dict(shared=table,**{k:states[k]['table'] for k in 'AWU'}),
        members=trace,full=tensor_digest(z))
    if z['t']==0:out['anchor']=dict(X=z['anchor']['X'])
    return out

def expand(x):
    if 'schema' not in x:
        ensure('raw' in x and 'traces' in x,'missing record version')
        return x
    ensure(x['schema']==SCHEMA,'unknown ballot version')
    z=x.copy();U=x['U'];refs=x['refs']
    ensure(U.dtype==np.float64 and U.shape==(len(U),3,3) and np.isfinite(U).all(),'poses')
    for v in [*refs.values(),*x['keys'].values()]:
        ensure(v.ndim==1 and v.dtype.kind=='u' and v.max(initial=0)<len(U),'pool reference')
    p={k:v.astype('i4') for k,v in x['keys'].items()}
    p.update(B=p['A'],U=p['C'],G=p['C'])
    z.update(pools=p,old=dict(pool=U[refs['original']]),expanded=dict(pool=U[refs['extended']]),weak=U[refs['weak']])
    s=x['scores']
    z['states']={a:dict(v) for a,v in x['states'].items()}
    for a in 'ABWNUCG':
        table=s[a] if a in 'AWU' else s['shared'][p[a]]
        ensure(table.shape==(len(p[a]),11),'table length')
        z['states'][a]['table']=table
    return z

def audit(rows,n):
    rows=iter(rows);first=next(rows,None)
    ensure(first is not None,'empty episode')
    if 'schema' not in first:return solver.audit(chain([first],rows),n)
    previous={a:np.eye(3) for a in solver.ARMS};count=0
    for t,z in enumerate(chain([first],rows)):
        ensure(z['schema']==SCHEMA and z['t']==t and z['window']==min(t+1,5) and
               ('anchor' in z)==(t==0) and len(z['full'])==64,'frame identity')
        states=z['states'];p=z['pools']
        ensure(set(states)==set(previous) and len(p['N'])==len(p['C']),'arms')
        ensure(set(z['members'])=={'lines','weak','all'},'evidence domains')
        for name,ix in [('lines',p['A']),('weak',p['W']),('all',z['U'])]:
            row=z['members'][name]
            number=int(row['counts'].sum())
            ensure(len(row['counts'])==len(ix) and all(len(row[k])==number for k in ('frame','kind','src','dst'))
                   and row['frame'].max(initial=0)<z['window'] and row['kind'].max(initial=0)<=1,'membership')
        for a,v in states.items():
            if a!='R':
                domain='lines' if a=='A' else 'weak' if a=='W' else 'all'
                nr=z['members'][domain]['counts']
                if domain=='all':nr=nr[p[a]]
                ensure(np.array_equal(nr,v['table'][:,4]),'support count')
            m=len(z['old']['pool']) if a=='R' else len(p[a])
            ensure(0<=v['leader']<m and -1<=v['runner']<m,'peak')
            q=v['output']
            ensure(np.allclose(q@q.T,np.eye(3),rtol=0,atol=1e-9) and abs(np.linalg.det(q)-1)<1e-9,'rotation')
            ensure(np.array_equal(v['previous'],previous[a]) and
                   (v['choice'] is None)==(v['reason']!='ok') and
                   np.array_equal(q,previous[a] if v['choice'] is None else v['choice']),'publication')
            previous[a]=q;count+=1
    ensure(count==n*8,'states')
    return count

def compare(full,saved):
    ensure(saved['full']==tensor_digest(full),'full evidence digest')
    for k,v in [('original',full['old']['pool']),('extended',full['expanded']['pool']),('weak',full['weak'])]:
        ensure(np.array_equal(saved['U'][saved['refs'][k]],v),'proposal identity')
    for k,v in full['traces'].items():
        ptr,c=unpack_ids(saved['members'][k])
        ensure(np.array_equal(ptr,v['ptr']) and np.array_equal(c,v['chosen'][:,:4]),'vote identity')
    for a,v in full['states'].items():
        other=saved['states'][a]
        for k in ('leader','runner','gap','previous','choice','moved','reason','output','table','score','eig','count','costs','steps'):
            if k in v:ensure(encode(v[k])==encode(other[k]),'decision drift')
        if 'refine' in v:
            ensure(encode(v['refine']['steps'])==encode(other['refine']['steps']) and
                   v['refine']['code']==other['refine']['code'],'refinement drift')

def verify_batch(job):
    """Pure read of registered full traces. No real truth and no persistent duplicates."""
    import private_worker as w
    import judge
    from cloudio import progress
    reports=[];total=0
    for task in job['cases']:
        blob=w.read_episode(task['blob'])
        ensure(digest(blob)==task['blob'][1],'source')
        n=task['n']
        ensure(solver.audit(w.records(blob),n)==8*n,'original')
        out=[];n_ids=0
        for z in w.records(blob):
            slim=compact(z)
            n_ids+=sum(len(r['src']) for r in slim['members'].values())
            b=w.encode_record(slim);compare(z,next(w.records(b)));out.append(b)
            del z,slim
        new=b''.join(out);del out
        ensure(audit(w.records(new),n)==8*n,'audit')
        # The same arbitrary rotation for every record. These are codec tests, never metrics.
        marker=np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
        ensure(encode(judge.score(blob,marker,n))==encode(judge.score(new,marker,n)),'score input drift')
        reports.append(dict(source=task['blob'][1],compact=digest(new),before=len(blob),after=len(new),
                            frames=n,members=n_ids,states=n*8))
        total+=n
        del blob,new
        progress(job,'codec',done=len(reports),total=len(job['cases']),frames=total)
    return dict(codec=SCHEMA,checks=reports,frames=total)

