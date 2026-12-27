"""Same P1 sensor ranges and 14 anonymous existing anchors. No GT join, test split or optimization."""
import control as c,pressure_host as h
import sys,json
from handoff import terminal
from cloudio import ensure,enc,digest
TAG='v01-flow-1228a'
def main():
    c.connect();c.prefix=p=c.ref(TAG);c.ttl=3600
    if sys.argv[1]=='accept':
        r=c.receipt(TAG);ensure(r['spec']==digest(c.get(p+'spec.json')),'job')
        ensure(terminal(TAG)=='COMPLETE','provider')
        if c.s.list_objects_v2(Bucket=c.B,Prefix=p+'temporary.grant')['KeyCount']:c.main(['retire',TAG,'--terminal-confirmed'])
        ensure([(i,t) for i,t,_,_ in r['reports']]==[(j,n) for j in range(2) for n in range(40)],'unique scans')
        print('verified',len(r['reports']),r['seconds'],digest(enc(r)))
        return
    data=c.receipt(h.P0);f=c.receipt(h.FRONT)
    raw=c.front_job(h.P0)['sources']
    inputs=[]
    for i in (0,1):
        anchors=h.plan(data,i)
        cache=[c.sign(c.ref(h.FRONT)+f'front/{i}/{k}.npz.zst',sha=v['blob']['sha256']) for k,v in enumerate(f['shards'][i])]
        inputs.append(dict(cache=cache,raw=raw[i],packets=data['selected'][i]['packets'],
            anchors=[[anchors[k*14+j][2]['X'] for j in range(14)] for k in range(6)]))
    c.submit(TAG,dict(mode='extraction_flow',versions=f['version'],inputs=inputs),3000,h.FILES+['loss_trace.py','extraction_flow.py'],sys.argv[1]=='launch')
if __name__=='__main__':main()
