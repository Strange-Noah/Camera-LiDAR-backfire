"""Private R2 data steward. Read only the small scene catalog and development control records.
Use the official training union and its intersection with PF val. No holdout list is needed.
"""
from collections import Counter
import gzip,json,re
from cloudio import ensure,enc,digest

POSITIVE='75e147f070b0a2a91d0c91503e55c227e320ecf99ddb79c2babb6d5ad1a2afc1'
TRAIN='123ad85ce98fd3ba6fc8c46a40556d19d74274f4a24319556662c63a00b80c13'
M135='33baa9bc1bcff0734ed756ec7cb17bb0340994e8d7301dc3f446a0d2e7b16d07'
CATALOG='bdc3211bfbfda652d5e9dab73c45c7132925ca84f869bf45e8e14edeafb1d20b'
UPSTREAM={'nuscenes-devkit':'b40adc467b919192899405d9b77871afee8efa07',
          'ProjFusion':'30236d6b3cc339d2515a04357555633a231ae650'}
def names(devkit,pf_val):
    train=set()
    for k in ['train_detect','train_track']:
        train.update(re.findall(r'scene-\d{4}',devkit.split('\n'+k+' = ')[1].split(']')[0]))
    return train,train.intersection(pf_val.split())
def validate(d):
    ensure(d['release']=='trainval' and d['scope']=='OExCa-V02-development'
           and d['historical_test_excluded'] is True,'development scope')
    rows=d['scenes']
    ensure(len(rows)==699 and all(re.fullmatch('[a-f0-9]{32}',k) and type(x['m135']) is bool
           for k,x in rows.items()) and sum(x['m135'] for x in rows.values())==135,'allowlist')
    ensure(d['sources']==dict(upstream=UPSTREAM,train=TRAIN,m135=M135,catalog=CATALOG),'sources')
def prepare(g,train,m135):
    ensure(len(train)==700 and digest(enc(sorted(train)))==TRAIN and m135<=train and
           len(m135)==135 and digest(enc(sorted(m135)))==M135,'public positive sets')
    abc=json.loads(g.get('projects/ocamo/sparse-geometric-response/ABC-v1.1/REGISTRATION_6ea8cb8933a1.json',g.abc))
    ensure(abc['config']['test_locked'] is True and len(abc['inputs'])==108,'ABC scope')
    base={p['track']['scene'] for p,_ in abc['inputs'].values()}
    ensure(len(base)==18,'development')
    # Same PAX layout as the V0.1 verified range reader. No media are requested.
    a=json.loads(g.get(g.archive+'control/assets-index-v2.json',g.control_sha))['objects'][620]
    o=a['object'];m=a['members'];matches=[];offset=0
    ensure(o['key'].startswith(g.archive+'objects/') and o['key'].endswith('.tar') and
           m['key'].startswith(g.archive),'catalog archive')
    for line in gzip.decompress(g.get(m['key'],m['sha256'])).splitlines():
        r=json.loads(line);n=r['size']
        if r['path'].endswith('/v1.0-trainval/scene.json') and r['sha256']==CATALOG:
            matches.append((offset+1536,n))
        offset+=1536+512*((n+511)//512)
    ensure(1024<=o['bytes']-offset<=11264 and len(matches)==1,'catalog layout')
    start,n=matches[0]
    ensure(n==285132,'catalog bytes')
    end=start+n-1
    r=g.s.get_object(Bucket=g.B,Key=o['key'],Range=f'bytes={start}-{end}')
    ensure(r['ContentRange']==f"bytes {start}-{end}/{o['bytes']}",'range')
    b=r['Body'].read()
    ensure(len(b)==n and digest(b)==CATALOG,'catalog')
    rows=json.loads(b)
    old={v['token']:v for v in rows if v['token'] in base}
    logs={v['log_token'] for v in old.values()}
    pool={v['token']:v for v in rows if v['name'] in train}
    ensure(set(old)==base and len(logs)==10 and len(pool)==700 and set(pool).isdisjoint(base)
           and {v['name'] for v in pool.values()}==train,'official train join')
    lengths=Counter(v['nbr_samples'] for v in pool.values())
    ensure(lengths=={32:1,39:74,40:413,41:212},'official frame counts')
    eligible={k:v for k,v in pool.items() if 39<=v['nbr_samples']<=41 and v['log_token'] not in logs}
    ensure(len({v['log_token'] for v in eligible.values()})==50,'new logs')
    d=dict(release='trainval',scope='OExCa-V02-development',historical_test_excluded=True,
           basis='E2 selected from original official validation panel. Phase II reused that cohort. Official training only.',
           sources=dict(upstream=UPSTREAM,train=TRAIN,m135=M135,catalog=CATALOG),
           registration=g.abc,control=g.control_sha,
           scenes={k:dict(m135=v['name'] in m135) for k,v in eligible.items()})
    validate(d)
    ensure(digest(enc(d))==POSITIVE,'positive content')
    return enc(d)
def publish(g,b):
    ensure(digest(b)==POSITIVE,'admission identity')
    validate(json.loads(b))
    sha=digest(b);path=g.base+'admission/'+sha+'.json'
    if not g.exists(path):g.put(path,b)
    ensure(g.get(path,sha)==b,'positive readback')
    return sha
if __name__=='__main__':
    import sys,gateway as g
    from pathlib import Path
    dev,pf=sys.argv[1:]
    g.connect()
    b=prepare(g,*names(Path(dev).read_text(),Path(pf).read_text()))
    print(publish(g,b))
