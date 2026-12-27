"""Verify sample/channel/timestamp/filename and exact tar membership for P1. Metadata only."""
import gzip,json,tempfile,os,sys,time
from pathlib import Path
from cloudio import digest,ensure,enc,fetch,progress,ThreadPoolExecutor
from prepare_v import table,rows,CAM
def entries(archive):
    total,ref,want=archive
    keys={x[0]:x[1:] for x in want}
    ensure(len(keys)==len(want),'offset collision')
    at=0;out=[]
    for line in gzip.decompress(fetch(ref)).splitlines():
        o=json.loads(line)
        if at+1536 in keys:
            size,sha,token,ch,ts=keys[at+1536]
            ensure(o['size']==size and sha==o['sha256'],'exact member')
            out.append((token,ch,ts,o['path']))
        at+=1536+512*((int(o['size'])+511)//512)
    ensure(1024<=total-at<=11264 and len(out)==len(want),'tar')
    return out
def execute(job):
    start=time.monotonic()
    with ThreadPoolExecutor(6) as ex:
        got=[x for group in ex.map(entries,job['archives']) for x in group]
    expected={(t,ch):(ts,path) for t,ch,ts,path in got}
    ensure(len(expected)==len(got)==560,'inputs')
    progress(job,'index',members=len(got))
    counts={ch:[0,0,0] for ch in (*CAM,'LIDAR_TOP')}
    with tempfile.TemporaryDirectory() as d:
        root=Path(d);table(root,job)
        for s in rows(root/'sample_data'):
            if not s['is_key_frame']:continue
            filename=s['filename']
            ch=filename.split('/')[-2]
            k=(s['sample_token'],ch)
            if k not in expected:continue
            ts,path=expected.pop(k)
            counts[ch][0]+=1
            counts[ch][1]+=int(s['timestamp']==ts)
            counts[ch][2]+=int(path.endswith('/'+filename) or path==filename)
    ensure(not expected,'sample inventory')
    return dict(spec=job['spec'],channels=counts,members=len(got),archives=len(job['archives']),wall=time.monotonic()-start)
def main():
    import control as c,pressure_host as h
    from handoff import terminal
    from collections import defaultdict
    tag='v01-members-1228a';p=c.ref(tag)
    c.connect();c.prefix=p;c.ttl=2400
    if sys.argv[1]=='accept':
        r=c.receipt(tag);ensure(digest(c.get(p+'spec.json'))==r['spec'],'member spec')
        ensure(terminal(tag)=='COMPLETE','provider')
        if c.s.list_objects_v2(Bucket=c.B,Prefix=p+'temporary.grant')['KeyCount']:c.main(['retire',tag,'--terminal-confirmed'])
        print(r)
        ensure(all(v==[80,80,80] for v in r['channels'].values()),'misalignment')
        return
    data=c.receipt(h.P0)
    tracks,_,pics=c.development();files=defaultdict(list)
    ids={x['id']:x['tokens'] for x in tracks.values()}
    for item in data['selected']:
        for n,t in enumerate(ids[item['id']]):
            rec=item['packets'][n]
            for k,ch in enumerate((*CAM,'LIDAR_TOP')):
                v,ts=(item['keys'][n],rec[0][3]) if k==6 else (pics[item['id'],ch][n],rec[k][2])
                files[v['key']].append([v['offset'],v['bytes'],v['sha256'],t,ch,ts])
    idx=json.loads(c.get(c.archive+'control/assets-index-v2.json',c.control_sha))['objects']
    archives=[[v['object']['bytes'],c.source(v['members']),files[v['object']['key']]] for v in idx if v['object']['key'] in files]
    ensure(sum(len(a[2]) for a in archives)==560,'fit members')
    job=dict(mode='sensor_join',metadata=c.source(idx[602]['object']),archives=archives)
    c.submit(tag,job,1800,['sensor_join.py','prepare_v.py','cloudio.py'],sys.argv[1]=='launch')
if __name__=='__main__':main()
