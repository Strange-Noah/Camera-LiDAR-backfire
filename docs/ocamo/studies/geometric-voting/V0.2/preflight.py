"""Read-only controller preflight. No grants, worker submissions, pixel or point reads."""
import sys,json
from concurrent.futures import ThreadPoolExecutor
import gateway as g,formal,pressure_host
from cloudio import digest,enc,ensure
from panel import key,perturbation,blind
from prepare_v import CAM
def verify():
    g.old.s=g.s;g.old.B=g.B
    groups,_,images=g.old.development()
    approved={x['id'] for x in groups.values()}
    data=g.read_old(g.P0)
    ensure(data['different_logs'] and len(data['selected'])==2,'fit pressure')
    tasks={};objs=[];old_front=g.read_old(g.FRONT)
    for i,rec in enumerate(data['selected']):
        ensure(rec['id'] in approved and len(rec['packets'])==40,'fit identity')
        plan=pressure_host.plan(data,i)
        tag=f'v01-cpu{i}-1228a'
        old=g.read_old(tag)
        ensure(len(old['proof'])==len(old['reports'])==84,'legacy receipt')
        for k in range(7):
            rows=rec['keys'] if k==6 else images[rec['id'],CAM[k]]
            ensure(len(rows)==40 and all(x['key'].startswith(g.archive+'objects/') and x['key'].endswith('.tar')
                   and x['offset']>=0 and 0<x['bytes']<2**21 and len(x['sha256'])==64 for x in rows),'ranges')
            t=g.history(g.FRONT,f'front/{i}/{k}.npz.zst')
            ensure(t['sha256']==old_front['shards'][i][k]['blob']['sha256'],'cached front')
            objs.append(t)
        for k,ch in enumerate(CAM):
            for q,j in enumerate(sorted(range(14),key=lambda j:digest(enc([rec['id'],k,j])))):
                uid=key('episode',rec['id'],ch,j);pos=14*k+q
                anchor=blind(rec['poses'][ch],[r[k] for r in rec['packets']],perturbation(j,rec['Q'][ch]))
                ensure(uid not in tasks and plan[pos][0]==ch and enc(plan[pos][2])==enc(anchor),'legacy anchors')
                tasks[uid]=digest(enc(anchor))
                t=g.history(tag,'episodes/%03d.parquet'%pos)
                ensure(t['sha256']==old['proof'][str(pos)],'legacy output')
                objs.append(t)
    ensure(len(tasks)==168 and len(objs)==182,'pressure coverage')
    def head(x):
        ensure(g.s.head_object(Bucket=g.B,Key=x['key'])['ContentLength']==x['bytes'],'legacy length')
    with ThreadPoolExecutor(6) as pool:list(pool.map(head,objs))
    ensure(digest(enc(tasks))=='d5062866478503d8a051188a47de14b53a836a364fe09a9020eb785e8614d9c6','legacy anchor identity')
    return dict(anchors=len(tasks),anchor_hash=digest(enc(tasks)),objects=len(objs),
                lengths=sum(o['bytes'] for o in objs),sensor_ranges=560)
def check(sha):
    _,legacy,geometry=formal.registration(sha)
    parts=formal.parts()
    members=[(a['receipt'][:-5]+'.names',a['members']['nonempty']) for a in parts.values()]
    for k,n in members:
        ensure(k.startswith('projects/ocamo/nuscenes/full-v1/') and 'test' not in k.lower(),'trainval only')
        ensure(g.s.head_object(Bucket=g.B,Key=k)['ContentLength']==16*n,'name table length')
    return dict(scenes=len(legacy),tracks=sum(len(v['by_cam']) for v in legacy.values()),
                geometry=len(geometry),archives=len(parts),positive_sha=sha)
if __name__=='__main__':
    g.connect()
    print(verify())
    print(check(sys.argv[1]))
