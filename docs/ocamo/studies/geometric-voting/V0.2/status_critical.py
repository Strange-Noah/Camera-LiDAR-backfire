"""Read only. d28a regular prediction storage, excluding Fit, fronts and scoring.
Reads controller state and object metadata. Never fetches predictions or grants.
A journal is provisional. Only the frozen manifest counts for final coverage.
"""
import json,os,sys,plistlib,re
from pathlib import Path
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
D=Path(__file__).resolve().parents[1]
def inspect():
    import gateway as g
    from cloudio import digest,ensure
    g.connect()
    for name in ('controller','critical'):
        v=json.loads((D/(name+'.json')).read_bytes())
        print(name,v['state'])
    root=g.ref('v02-plan-d28a')
    lock=json.loads(g.get(root+'critical-v1.json','24be6bc3ff4a199b3fbb20ec3a03b75d642bcb2c319c39594cf5f6d3ebbde2d4'))
    old=json.loads(g.get(root+'continuation.json'))['modules']
    ensure(lock['base']==os.environ['OCAMO_REVISION'] and old!=lock['modules'],'revision')
    fast=None
    if g.exists(root+'throughput-v1.json'):
        cfg=json.loads(g.get(root+'throughput-v1.json'))
        ensure(cfg['cap']==4 and cfg['gate']==digest(g.get(root+'speed-gate-v1.json')),'gate')
        fast=cfg['modules']
        ensure(fast==json.loads(g.get(root+'speed-gate-v1.json'))['modules'],'speed version')
    def pages(**args):
        return g.s.get_paginator('list_objects_v2').paginate(Bucket=g.B,**args)
    tags=sorted(row['Prefix'].split('/')[-2] for page in pages(Prefix=g.base+'v02-s',Delimiter='/')
                for row in page.get('CommonPrefixes',[]) if re.fullmatch(
                    r'v02-s\d{3}b\d{2}-d28a(?:-r[12])?',row['Prefix'].split('/')[-2]))
    def batch(tag):
        p=g.ref(tag)
        sizes={v['Key'][len(p):]:v['Size'] for page in pages(Prefix=p) for v in page.get('Contents',[])}
        b=g.get(p+'spec.json')
        spec=json.loads(b)
        ensure(spec['tag']==tag and spec['parent']==lock['base'] and spec['scope']=='run','scope')
        mode='speed' if fast and spec['modules']==fast else 'critical' if spec['modules']==lock['modules'] else 'original'
        ensure(mode in ('critical','speed') or spec['modules']==old,'modules')
        expected=json.loads(g.get(p+'expected.json',spec['expected']))
        ids=set(expected['episodes'])
        journals={k[8:-5] for k in sizes if k.startswith('journal/') and k.endswith('.json')}
        ensure(journals<=ids,'unknown journal')
        parts={k:v for k,v in sizes.items() if k.startswith('episodes/') and '.bin.part' in k}
        v=Counter(batches=1,part_bytes=sum(parts.values()),journals=len(journals))
        if 'accepted.json' in sizes:
            r=g.accepted(tag)
            ensure('temporary.grant' not in sizes and set(r['proof'])==ids==journals and
                   r['spec']==digest(b) and len(r['reports'])==len(ids),'acceptance')
            v.update(accepted=len(ids),accepted_bytes=sum(x['bytes'] for x in r['reports']))
            ensure(v['part_bytes']==v['accepted_bytes'],'size')
            return mode,v,None
        h=json.loads(g.get(p+'heartbeat.json')) if 'heartbeat.json' in sizes else {}
        return mode,v,(tag,mode,h.get('phase'),len(journals),len(ids),v['part_bytes'])
    totals={'original':Counter(),'critical':Counter(),'speed':Counter()}
    with ThreadPoolExecutor(4) as pool:
        for mode,v,open_row in pool.map(batch,tags):
            totals[mode].update(v)
            if open_row:print('not accepted',*open_row)
    for mode,v in totals.items():print(mode,dict(v))
    print('frozen',g.exists(root+'predictions.json'),'scores',g.exists(root+'scoring.json'))
if __name__=='__main__':
    try:
        if len(sys.argv)==1:
            cfg=plistlib.loads((D/'study.plist').read_bytes())
            args=cfg['ProgramArguments'][:3]+[str(Path(__file__).resolve()),'read-only']
            os.execve(args[0],args,cfg['EnvironmentVariables'])
        if sys.argv[1:]!=['read-only']:raise ValueError('usage')
        inspect()
    except Exception as exc:
        print('snapshot incomplete',type(exc).__name__)
        sys.exit(1)
