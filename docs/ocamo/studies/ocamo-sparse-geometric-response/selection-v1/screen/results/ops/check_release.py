"""One-run billing and resource check. Do not emit service IDs."""
from cloud import *
st=iso
encode=enc
from guard import lookup
from urllib.parse import urlencode
def check():
    pid=(HERE/'pod.id').read_text()
    assert lookup(pid) is None
    live=pods()
    assert not any(x['id']==pid or x['name']==TAG for x in live)
    cr=json.loads(get(P+'created.json'))
    assert cr['id']==pid and not cr['mounts'] and cr['name']==TAG and cr['disk']==8 and not cr.get('gpu')
    key=json.loads((HERE/'tmpref').read_bytes())['key']
    assert not s.list_objects_v2(Bucket=B,Prefix=key,MaxKeys=1)['KeyCount']
    assert not list(HERE.glob('tmp*/grants'))
    print('404, no match, no volumes, grant absent. Other resources untouched.')
    billed={'status':'unavailable','checked_at':st()}
    try:
        data=api('billing/pods?'+urlencode(dict(podId=pid,lastN=12)))
        recs=data['records']
        assert all(r['podId']==pid for r in recs)
        billed['status']='posted' if recs else 'not posted'
        billed.update({k:sum(r[k]for r in recs) for k in ('timeBilledMs','cpuAmount','gpuAmount','diskAmount','totalAmount')} if recs else {})
    except (KeyError,ue.HTTPError,ue.URLError,TimeoutError) as e:
        billed['error']=type(e).__name__
    print(billed)
    (HERE/'billing.json').write_bytes(encode(billed))
    return billed
if __name__=='__main__':check()
