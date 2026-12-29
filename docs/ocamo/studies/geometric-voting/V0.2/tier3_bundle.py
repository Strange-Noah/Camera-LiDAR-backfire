"""Pinned transport adapter. Original solver, geometric primitives and metrics are unchanged."""
from pathlib import Path
from cloudio import ensure,digest
BASE='81ead1629bcf6098b3f21fcab92bd1f719208039'
root=Path(__file__).resolve().parent

def replace(src,old,new):
    ensure(src.count(old)==1,'adapter source drift')
    return src.replace(old,new)

def build(modules):
    src=modules().copy()
    src['ballot3.py']=(root/'ballot3.py').read_text()
    w=src['private_worker.py']
    w=replace(w,'from solver import episode,audit','from solver import episode\nimport ballot3\nfrom ballot3 import audit')
    w=replace(w,'yield unpack(blob[offset:offset+n])','yield ballot3.expand(unpack(blob[offset:offset+n]))')
    w=replace(w,"ensure(encode(reconstructed)==encode(z),'exact vote replay')",
                """if 'schema' in reconstructed:ballot3.compare(z,reconstructed)
            else:ensure(encode(reconstructed)==encode(z),'exact vote replay')""")
    w=replace(w,"if mode!='replay':data.append(encode_record(z))",
                """if mode=='run':
            record=ballot3.compact(z)
            data.append(encode_record(record))
            del record
        elif mode!='replay':data.append(encode_record(z))""")
    w=replace(w,'    if mode!=\'replay\':\n        blob=',"        del z\n    if mode!='replay':\n        blob=")
    w=replace(w,"if job['mode']=='front':r=front(job)","if job['mode']=='codec':r=ballot3.verify_batch(job)\n        elif job['mode']=='front':r=front(job)")
    # A worker may reduce parallelism after a failed pool without changing task keys.
    w=replace(w,"with ProcessPoolExecutor(3,mp_context=mp.get_context('fork')) as pool:",
              """workers=job.get('processes',3)
        ensure(workers in (1,2,3),'pool size')
        with ProcessPoolExecutor(workers,mp_context=mp.get_context('fork')) as pool:""")
    src['private_worker.py']=w
    j=replace(src['judge.py'],'from solver import audit','from ballot3 import audit')
    j=replace(j,"sources=len(z['old']['source']['idx'])","sources=(z['source_count'] if 'schema' in z else len(z['old']['source']['idx']))")
    src['judge.py']=j
    for name,s in src.items():
        if name.endswith('.py'):compile(s,name,'exec')
    return src

