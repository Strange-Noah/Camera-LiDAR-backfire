from cloud import *
from urllib.parse import urlencode
def reconcile():
 pid=Path('pod.id').read_text()
 cr=json.loads(get(P+'created.json'));lease=json.loads(get(P+'lease.json'));rc=json.loads(get(P+'released.json'))
 assert cr['id']==pid and lookup(pid)is None and not any(p['name']==TAG or p['id']==pid for p in pods())
 assert not cr.get('mounts')and not cr.get('gpu') and not Path('guard.plist').exists()
 assert not inventory(BASE+'temporary/'+TAG+'-')
 start=lease['t0'];stop=rc['absent_at'];hours=stop-start
 t0=iso(start-start%3600);t1=iso(stop-stop%3600+3600)
 req=dict(podId=pid,startTime=t0,endTime=t1,bucketSize='hour')
 rows=api('billing/pods?'+urlencode(req))['records']
 assert all(r['podId']==pid for r in rows)
 keys=('timeBilledMs','cpuAmount','gpuAmount','diskAmount','totalAmount')
 filtered=[{k:v for k,v in r.items()if k in (*keys,'startTime','endTime','timestamp','bucketStart','time')}for r in rows]
 b=dict(verified_utc=iso(),t0=iso(start),absent=iso(stop),total_elapsed_s=hours,by_id=404,absent_by_name=True,additional_volumes=0,repeat=False,disk_gb=cr['disk'],grant_deleted=True,guard_removed=True,period=[t0,t1],buckets=filtered,**{k:sum(r[k]for r in rows)for k in keys})
 b['budget_checked']=b['totalAmount']<.40 and hours<16200
 b['reconciled']=abs(b['timeBilledMs']/1000-hours)<90 and b['gpuAmount']==0
 b['elapsed_estimate']=hours*(.08+.8/730)/3600
 print(b)
 Path('charges.json').write_bytes(pretty(b))
 return b
if __name__=='__main__':reconcile()
