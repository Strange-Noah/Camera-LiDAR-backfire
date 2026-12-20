"""Wait for an exact terminal kernel and independently reconcile immutable pilot objects."""
from control11 import *
import gzip
G=Path('abc_gpu')
def recover():
 v=load(G/'entry');assert v['id'].startswith('ocamo-abc11-train-gpu-') and v['ds']==owner+'/'+v['id']+'-grant'
 if (G/'release').exists():return True
 status=cli('kernels','status',v['ds'][:-6]).splitlines()[-1].split('.')[-1].strip(chr(34))
 keys={q['Key'] for q in listing(PREFIX+'pilot/'+v['id']+'/')}
 available=[k for k,u in v['keys'].items() if u in keys]
 print(iso(),status,len(keys),available[-3:],flush=True)
 if status not in ('COMPLETE','ERROR','CANCELLED'):return False
 manifest=get(v['archive']);assert manifest['keys']==v['keys'] and manifest['id']==v['id']
 summary=None;refs={}
 if 'receipt' in available:
  body=raw(v['keys']['receipt']);summary=json.loads(body);assert summary['id']==v['id']
  refs['receipt']=dict(key=v['keys']['receipt'],bytes=len(body),sha256=sha(body))
 for k in available:
  if k=='receipt':continue
  if summary and k in summary['parts']:
   ref=dict(key=v['keys'][k],**summary['parts'][k]);b=read(ref)
  else:
   b=raw(v['keys'][k]);ref=dict(key=v['keys'][k],bytes=len(b),sha256=sha(b))
  z=json.loads(gzip.decompress(b));assert isinstance(z,dict)
  if 'runs' in z:
   assert z['mode']+'_'+z['method']==k
   for m in z['runs'].values():assert len(m['trace'])==40
  refs[k]=ref
 assert not summary or set(summary['parts'])<=set(refs)
 acceptance=bool(status=='COMPLETE' and summary and not summary.get('error') and not summary['result']['errors'] and set(available)==set(v['keys']) and all(set(u)=={'0','1','3'} for u in summary['result']['coverage'].values()))
 record=dict(spec=v['spec'],launch=v['archive'],status=status,files=refs,complete=acceptance,finished=iso(),error=summary.get('error') if summary else 'NO_RECEIPT')
 ref=persist(PREFIX+'GPU_PILOT_READBACK',record);assert get(ref)==record;atomic(G/'readback',ref)
 if not (G/'removed').exists():
  assert 'deleted successfully' in cli('datasets','delete','-y',v['ds'])
  atomic(G/'removed',dict(removed=True,time=iso()))
 terminal=cli('kernels','status',v['ds'][:-6]).splitlines()[-1].split('.')[-1].strip(chr(34))
 assert terminal==status
 release=persist(PREFIX+'GPU_PILOT_RELEASE',dict(readback=ref,private_grant_removed=True,status=status,verified=iso()))
 atomic(G/'release',release)
 if acceptance:atomic(D/'pilot_released',release)
 print(status,ref,release,acceptance,flush=True)
 return True
if __name__=='__main__':
 with (G/'collector.lock').open('a') as f:
  fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
  faults=0
  while time.time()<load(G/'entry')['expiry']+180:
   try:
    if recover():break
    faults=0
   except Exception as e:
    faults+=1;print(type(e).__name__,[(Path(t.filename).name,t.lineno) for t in traceback.extract_tb(e.__traceback__)[-4:]],flush=True)
    if faults>=3:raise SystemExit(2)
   time.sleep(60 if faults<2 else 240)
