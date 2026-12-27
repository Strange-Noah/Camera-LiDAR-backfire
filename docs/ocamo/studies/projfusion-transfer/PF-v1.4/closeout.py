"""Final audit of this specific development-only run. No new compute."""
from packctl import *
from poll import existing,api
from handoff import revoke
from urllib.parse import urlencode
from concurrent.futures import ThreadPoolExecutor
import datetime,zipfile,io
def main():
    root=Path('pf14');parent=json.loads((root/'preflight.json').read_bytes())
    names=['dev27a','verify27a','fallback27a','single27a']
    for t in names:assert not existing('pf14-dev-'+t)
    def session(t):
        prefix=base+t+'/'
        raw=get(prefix+'done',parent['private_receipts'].get(t))
        result=json.loads(raw);spec=json.loads(get(prefix+'spec.json',result['freeze']))
        item=json.loads(get(prefix+'created.json'))
        shape=item['data']
        assert shape['gpu']['count']==1 and shape['cost']==.28 and not shape['mounts']
        assert shape['restarts']['terminateOnExit'] and shape['stopAt']
        try:
            billing=api('billing/pods?'+urlencode(dict(podId=item['pod_id'],lastN=1)))
            billing_status='items posted' if billing['records'] else 'not posted'
        except Exception:billing_status='not accessible'
        metadata=dict(root=prefix,done_sha256=sha(raw),done_bytes=len(raw),spec_sha256=result['freeze'],stage=result['stage'],
                      instance_terminated=True,runtime_s=result['elapsed'],price_USD_per_hour=shape['cost'],disk_GB=shape['disk'],
                      started_at_utc=shape['createdAt'],mounts=0,billing_status=billing_status)
        if t=='fallback27a':
            assert result['stage']=='error' and result['measurement']['comparisons'][1]['passed']==False
            for f in ('single.py','fallback.py','qualify.py'):
                key=spec['qualifier'] if f=='qualify.py' else spec['files'][f]
                assert sha((root/'prior'/f).read_bytes())==key
            r=dict(hardware='sm89',session_ended=True,stage='failed',comparisons=result['measurement']['comparisons'],
                   issue='device-side assert during CUDA graph trial. Subsequent in-process timing invalidated.')
            (root/'negative.json').write_text(json.dumps(r,indent=2)+'\n')
        elif t=='single27a':
            assert result['stage']=='verified' and result['readback']
            assert all(sha((root/f).read_bytes())==v for f,v in spec['files'].items() if (root/f).is_file())
            assert spec['parent']==parent['controls']
            m=result['measurement']
            assert m['stage']=='qualified' and m['speed']['n']==2640
            assert m['comparisons'][0]['n']==1920
            assert any(r['kind']==m['choice'] and r['passed'] and r['n']==1920 for r in m['comparisons'])
            (root/'qualification.json').write_text(json.dumps(m,indent=2)+'\n')
        else:assert result['stage']=='verified'
        return metadata,result
    with ThreadPoolExecutor(3) as pool:items=list(pool.map(session,names))
    assert all(x[1]['input_sha256']==items[0][1]['input_sha256'] for x in items)
    revoke('single27a')
    for t in names:
        key=json.load(open(t+'.staged'))['key']
        assert s.list_objects_v2(Bucket=B,Prefix=key,MaxKeys=1)['KeyCount']==0
    pack=get(base+'pack-27a/report')
    original=items[0][1]
    inventory=dict(prefix=base,development=True,formal_started=False,leases=[x[0] for x in items],
        transient_launch_objects_remaining=0,pack_manifest=dict(key=base+'pack-27a/report',sha256=sha(pack),bytes=len(pack)),
        inputs=json.loads(pack)['packets'],outputs=original['outputs'],telemetry=original['telemetry'],
        storage='Private R2. Input and score tables remain access restricted. No images or weights in Git.',
        recovery='pack-27a/input{0,1} and score{0,1}. dev27a/rows{0,1}.gz with receipt{0,1}. Verify every SHA and gzip line hash. Preserve the original dev27a negative gate. Read verify27a/done, fallback27a/done and single27a/done in order.')
    doc=enc(inventory)
    key=base+'delivery/inventory-'+sha(doc)[:16]+'.json'
    try:put(key,doc)
    except Exception:assert get(key)==doc
    inventory['receipt']=dict(key=key,sha256=sha(doc),bytes=len(doc))
    (root/'inventory.json').write_text(json.dumps(inventory,indent=2)+'\n')
    print([(i['runtime_s'],i['billing_status']) for i in inventory['leases']],inventory['receipt'])
if __name__=='__main__':main()
