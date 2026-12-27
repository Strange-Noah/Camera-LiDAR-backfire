"""Supervised P1 controller. Stops at two complete fit shards, never submits P2."""
import time,subprocess,sys,os,json
import control as c
import pressure_host as h
from cloudio import digest,ensure,enc
def terminal(tag):
    slug=os.environ['OCAMO_KAGGLE_OWNER']+'/ocamo-'+tag
    res=subprocess.run(['kaggle','kernels','status',slug],capture_output=True,text=True,timeout=100)
    ensure(res.returncode==0,'Kaggle status')
    line=res.stdout.strip().splitlines()[-1]
    ensure(slug in line,'provider identity')
    return line.split('.')[-1].strip('"')
def check(tag):
    p=c.ref(tag)
    r=c.receipt(tag)
    ensure(len(r['proof'])==len(r['reports'])==84 and r['spec']==digest(c.get(p+'spec.json')),'receipt')
    inventory={a['Key'][len(p):]:a['Size'] for a in c.s.list_objects_v2(Bucket=c.B,Prefix=p)['Contents']}
    ensure(set(x['j'] for x in r['reports'])==set(range(84)),'plan')
    for a in r['reports']:
        j=a['j']
        ensure(len(a['counts'])==40 and a['recheck']['states']==280,'coverage')
        ensure(a['bytes']==inventory['episodes/%03d.parquet'%j] and inventory['journal/%03d.json'%j]==len(enc(a)),'atomic')
        ensure(a['sha256']==r['proof'][str(j)],'writer and independent consumer')
    return 'temporary.grant' in inventory
def accept(i):
    tag='v01-cpu%d-1228a'%i;p=c.ref(tag)
    while True:
        z=json.loads(c.get(p+'heartbeat.json'))
        print(tag,z['phase'],z.get('done'),flush=True)
        if z['phase']=='failed':raise ValueError('failed')
        if z['phase']=='ok':break
        time.sleep(18)
    active=check(tag)
    status=terminal(tag)
    while status in ('RUNNING','QUEUED','PENDING'):
        time.sleep(12);status=terminal(tag)
    ensure(status=='COMPLETE','provider completion')
    if active:c.main(['retire',tag,'--terminal-confirmed'])
    r=h.verify(c,tag)
    key=p+'accepted.json'
    evidence=enc(dict(provider=status,receipt=z['sha256'],spec=r['spec'],proof=digest(enc(r['proof'])),retired=True,episodes=84))
    if not c.s.list_objects_v2(Bucket=c.B,Prefix=key)['KeyCount']:c.put(key,evidence)
    ensure(c.get(key)==evidence,'acceptance')
    print('accepted',i,digest(evidence),flush=True)
def main():
    c.connect()
    idx=int(sys.argv[1]);ensure(idx in (0,1),'scope')
    accept(idx)
    if idx==0 and '--continue' in sys.argv[2:]:
        nxt='v01-cpu1-1228a'
        if c.s.list_objects_v2(Bucket=c.B,Prefix=c.ref(nxt))['KeyCount']:
            print('claimed, no resubmission')
            return
        c.main(['press',nxt,'1','--launch'])
if __name__=='__main__':main()
