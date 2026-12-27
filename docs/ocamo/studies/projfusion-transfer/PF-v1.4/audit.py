"""Verify signed results after lease termination using private R2 controller reads.
Only opaque hashes and status values return to the control surface.
"""
from packctl import *
from poll import existing
from concurrent.futures import ThreadPoolExecutor
from botocore.exceptions import ClientError
def verify(tag):
    prefix=base+tag+'/'
    done=json.loads(get(prefix+'done'))
    manifest=get(prefix+'spec.json',done['freeze'])
    sc=json.loads(manifest)
    assert sc['tag']==tag
    if done['stage']!='verified':return dict(accepted=False,error=done.get('kind'),stage=done['stage'])
    assert done['readback'] and len(done['outputs'])==2
    packroot=base+sc['pack']+'/'
    info=json.loads(get(packroot+'report'))
    assert info['verified'] and sha(get(packroot+'spec.json'))==info['freeze']==sha(enc(sc['inputs']))
    def check(i):
        obj=done['outputs'][i]
        pack=info['packets'][i]
        it=json.loads(get(prefix+'receipt'+str(i),obj['receipt']['sha256']))
        assert it['freeze']==done['freeze'] and it['reopened'] and it['input_sha256']==pack['sha256']
        assert it['output_sha256']==obj['data']['sha256'] and it['bytes']==obj['data']['bytes']
        assert it['frames']==pack['frames'] and len(it['trajectories'])==pack['jobs']==264
        pairs=[(prefix+'rows%d.gz'%i,it['bytes']),(packroot+'input%d'%i,pack['bytes']),(packroot+'score%d'%i,pack['score']['bytes'])]
        for key,size in pairs:assert s.head_object(Bucket=B,Key=key)['ContentLength']==size
        return it
    with ThreadPoolExecutor(3) as pool:
        left,right=pool.map(check,(0,1))
    assert set(left['trajectories']).isdisjoint(right['trajectories'])
    m=done['measurement']
    assert m['stats']['rows']==(left['frames']+right['frames'])*264
    assert not existing('pf14-dev-'+tag)
    return dict(tag=tag,accepted=True,numerical=m['numerical_pass'],gpu=m['device'],updates=m['stats']['rows'],
                frames=[left['frames'],right['frames']],trajectory_receipts=528,reopened_by_worker=True,pod_absent=True,
                source=done['freeze'],done_sha=sha(get(prefix+'done')))
if __name__=='__main__':print(json.dumps(verify(sys.argv[1])))
