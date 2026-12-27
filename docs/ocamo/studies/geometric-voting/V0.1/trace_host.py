"""P1-only ledger and primitive reads, digest-bound, no additional sensor inputs."""
import os,sys,json,re
import control as c
import pressure_host as h
from cloudio import ensure,enc,digest
from handoff import terminal
TAG='v01-trace-1228a'
def main():
    c.connect();c.prefix=c.ref(TAG);c.ttl=3100
    rec=[h.verify(c,'v01-cpu%d-1228a'%i) for i in [0,1]]
    fr=c.receipt(h.FRONT)
    tasks=[]
    for i,r in enumerate(rec):
        src=c.ref('v01-cpu%d-1228a'%i)
        ensure(json.loads(c.get(src+'accepted.json'))['proof']==digest(enc(r['proof'])),'handoff')
        inputs=[c.sign(c.ref(h.FRONT)+'front/%d/%d.npz.zst'%(i,k),sha=o['blob']['sha256']) for k,o in enumerate(fr['shards'][i])]
        for j in range(84):
            key=src+'episodes/%03d.parquet'%j
            url=c.s.generate_presigned_url('get_object',Params=dict(Bucket=c.B,Key=key),ExpiresIn=c.ttl)
            tasks.append(dict(i=i,j=j,file=[url,r['proof'][str(j)],''],inputs=[inputs[6],inputs[j//14]]))
    if sys.argv[1]=='accept':
        z=c.receipt(TAG)
        ensure(len(z['reports'])==168 and z['spec']==digest(c.get(c.prefix+'spec.json')),'results')
        refs={(a['i'],a['j']):a for a in z['reports']}
        for a in tasks:
            r=refs[a['i'],a['j']]
            ensure(r['file']==a['file'][1] and len(r['frames'])==40,'proof')
            log=next(u for u in rec[a['i']]['reports'] if u['j']==a['j'])
            ensure(all(f[3][1]==x[0] and f[3][8]==x[5] for f,x in zip(r['frames'],log['counts'],strict=True)),'raw comparisons')
        status=terminal(TAG)
        ensure(status=='COMPLETE','provider '+status)
        p=c.prefix
        if c.s.list_objects_v2(Bucket=c.B,Prefix=p+'temporary.grant')['KeyCount']:
            c.main(['retire',TAG,'--terminal-confirmed'])
        data=enc(dict(provider=status,retired=True,episodes=len(tasks),receipt=digest(enc(z)),frame_events=6720))
        if not c.s.list_objects_v2(Bucket=c.B,Prefix=p+'accepted.json')['KeyCount']:c.put(p+'accepted.json',data)
        ensure(c.get(p+'accepted.json')==data,'accept')
        print('sparsity trace acceptance',digest(data),len(z['reports']),round(z['wall'],2))
        return
    job=dict(mode='trace',tasks=tasks,versions=fr['version'])
    c.submit(TAG,job,2400,h.FILES+['loss_trace.py'],sys.argv[1]=='launch')
if __name__=='__main__':main()
