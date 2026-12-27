"""Non-provisioning components for a separately released production job.
No credentials, provider API, launch or admission issuance here.
"""
import io,json,tarfile,tempfile,time,hashlib,gzip
from pathlib import Path
from transport import enc,digest,commit
from pipeline import replay_many
from design import check
from layout import canonical,sha
from scoring import score_track

def authorize(manifest,approved_digest,plan,grid):
    # The approved digest must come from the independent release controller.
    if not approved_digest or sha(canonical(manifest))!=approved_digest:raise PermissionError('unapproved manifest')
    if manifest['purpose']!='official_nuscenes_test150_pf14' or manifest['formal_release'] is not True:
        raise PermissionError('not a formal manifest')
    expected=check(plan,grid)
    if manifest['plan']!=expected['plan'] or manifest['grid']!=expected['grid']:raise ValueError('plan changed')
    positive=manifest['positive']
    entries={s:r for s,r in plan.items() if r['cohort']=='TEST150'}
    if len(positive)!=150 or set(positive)!=set(entries):raise ValueError('not a complete positive list')
    if manifest['backend'] not in ('single_eager','original_single'):raise ValueError('unqualified backend')
    return entries

def prepare_all(envelope,manifest,approved_digest,plan,grid):
    import pack14
    entries=authorize(manifest,approved_digest,plan,grid)
    if envelope['archive']!='98534ec5cc89e6b710fd5944035abdf9655a030b51931ead651a06a23a2537df' or envelope['metadata'][1]!='c5f5169875eead4874fc345235e3fc9a4b60dcad42a18386a824a1d1d58f3ed6':
        raise ValueError('archive identity missing')
    if envelope['archive']!=manifest['archive_sha256'] or envelope['metadata'][1]!=manifest['metadata_sha256']:
        raise ValueError('incorrect sources')
    if envelope['split']!='test':raise ValueError('mixed data')
    pack14.env=dict(envelope,freeze=approved_digest,plan=entries,grid=grid)
    pack14.start=time.monotonic()
    with tempfile.TemporaryDirectory() as d:
        report=pack14.build(Path(d),admission=entries)
    assert len(report['packets'])==150 and sum(p['frames'] for p in report['packets'])==6008
    return pack14.persist('report',enc(report))

def select_backend(qualification,manifest,net):
    from single import Single
    from pf_backend import Backend
    if digest(enc(qualification))!=manifest['qualification_digest']:raise ValueError('wrong preflight record')
    name=qualification['choice']
    if name!=manifest['backend']:raise ValueError('backend not approved')
    if not any(x['kind']==name and x['n']==1920 and x['passed'] for x in qualification['comparisons']):
        raise ValueError('missing full replay')
    if name=='original_single':return Backend(net)
    if name=='single_eager':return Single(net)
    raise ValueError('unqualified configuration')

def schedule(records,verified):
    """verified maps scene rank to an independently restored and verified commit."""
    records=list(records)
    if [r['rank'] for r in records]!=list(range(150)) or sum(r['frames'] for r in records)!=6008:
        raise ValueError('incomplete preparation')
    if len({r['sha256'] for r in records})!=150 or not set(verified)<=set(range(150)):
        raise ValueError('duplicate or alien scene')
    pending=[]
    for r in records:
        i=r['rank']
        if i in verified:
            receipt=verified[i]
            if receipt['input_sha256']!=r['sha256'] or receipt['frames']!=r['frames'] or len(receipt['trajectories'])!=264:
                raise ValueError('receipt conflicts with frozen task')
        else:pending.append(r)
    return [pending[i:i+2] for i in range(0,len(pending),2)]

def segment(backend,group,fetch,remote,progress):
    """Caller supplies atomically claimed tasks and scoped read/write functions only."""
    if len(group) not in (1,2) or len({r['rank'] for r in group})!=len(group):raise ValueError('group')
    with tempfile.TemporaryDirectory() as d:
        path=Path(d);packets=[]
        for i,r in enumerate(group):
            raw=fetch(r['rank'])
            if digest(raw)!=r['sha256'] or len(raw)!=r['bytes']:raise IOError('input')
            p=path/str(i);p.write_bytes(raw);packets.append((p,r['frames']))
        metrics,receipts=replay_many(backend,packets,path,progress)
        accepted={}
        for i,(spec,receipt) in enumerate(zip(group,receipts)):
            receipt.update(input_sha256=spec['sha256'],rank=spec['rank'])
            push,read=remote(spec['rank'])
            accepted[spec['rank']]=commit((path/f'rows{i}.gz').read_bytes(),receipt,push,read)
        return metrics,accepted

def score_closed(blob,receipt,scoring,expected_tokens):
    """Trusted process after closure, checks every identity before scoring."""
    if set(scoring)!=set(receipt['trajectories']) or len(scoring)!=264 or digest(blob)!=receipt['output_sha256']:
        raise ValueError('unbound scene')
    if len(expected_tokens)!=receipt['frames']:raise ValueError('clock')
    rows={k:[] for k in scoring};hs={k:hashlib.sha256() for k in rows}
    for line in gzip.decompress(blob).splitlines(keepends=True):
        if not line.startswith(b'['):continue
        key,row=json.loads(line)
        for a in ['camera','arm','crop']:
            if scoring[key][a]!=row[a]:raise ValueError('role mismatch')
        hs[key].update(line);rows[key].append(row)
    if any(h.hexdigest()!=receipt['trajectories'][k] for k,h in hs.items()):raise ValueError('trace')
    output=[]
    for key,items in rows.items():
        case=scoring[key]
        value=score_track(items,case['true'],expected_tokens)
        output.append(dict({k:v for k,v in case.items() if k!='true'},score=value,id=key))
    return output
