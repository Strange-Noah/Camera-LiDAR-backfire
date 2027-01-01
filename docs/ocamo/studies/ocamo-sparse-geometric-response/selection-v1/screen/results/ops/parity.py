"""One time replay against ABC native records. Only first + anchor of each clock trajectory."""
from pathlib import Path
import json,sys,io,hashlib,time
sys.path.insert(0,str(Path.cwd()))
from plan import *
from data import fetch,restore,motion,validate_cal
from oracle_screen import fit,top,old,np,R
from worker import pin,safe
def compare(blob,f,G,cal):
 with np.load(io.BytesIO(blob),allow_pickle=False)as z:
  ids=z['feature_id'];n=len(ids);assert np.array_equal(ids,f.ids)
  gt=z['gt_loss'].reshape(-1).astype(float)
  d=z['delta'][[1,3,5],:26].reshape(39,2,n).transpose(1,0,2).astype(float)
  w=z['weights'][6].astype(float).reshape(-1)
 r,W,D,h,q=fit(f,G,np.arange(n),cal,False)
 c,a=old.columns(d)
 s=np.linalg.norm(np.column_stack((a.T/np.repeat(cal['s_a'],13),c.T/np.repeat(cal['s_c'],13))),axis=1)
 tie=[hashlib.sha256(f'0:{k}'.encode()).hexdigest() for k in ids]
 pre=np.sort(np.lexsort((tie,-w*s))[:int(np.ceil(.05*n))])
 v=W['strict'];z=np.sort(top(ids,q*v))
 def e(x):return float(np.max(abs(x)))
 def fingerprint(x):return sha(x.astype('<i8').tobytes())
 d0=d@w/n;d1=D@v/n
 tol=1e-7+1e-8*abs(w@gt)/n
 def sign(x):return np.where(abs(x)<=tol,0,np.sign(x))
 primal=max(r['variants']['strict'][k]for k in ('violation','r_prim'))
 return dict(n=n,point_id=sha(enc(list(map(str,ids)))),gt_loss=e(gt+h),delta=e(d-D),swapped=e(d-D[::-1]),
  strict_rms=float(np.linalg.norm(w-v)/n**.5),strict_max=e(w-v),primal=primal,
  subset_ref=fingerprint(pre),subset_new=fingerprint(z),top5=len(pre),overlap=len(np.intersect1d(pre,z)),
  signed_margin_max_error=e(d1-d0),margin_sign_changes=int((sign(d1)!=sign(d0)).sum()),tie=tol,
  historical_min=float(d0.min()),actual_min=float(d1.min()),gamma_lp=r['gamma_lp'],gamma_qp=r['variants']['strict']['gamma_qp'],
  aligned=bool(np.allclose(gt,-h,atol=1e-6,rtol=2e-8)and np.allclose(d,D,atol=1e-6,rtol=2e-8)
   and primal<=2e-7 and np.array_equal(pre,z)and np.array_equal(sign(d0),sign(d1))and e(d0-d1)<=tol))
def main():
 pin(min(__import__('os').sched_getaffinity(0)))
 cfg=json.loads(Path(sys.argv[1]).read_bytes());p=Path(cfg['grants'])
 cal=validate_cal(json.loads(Path(cfg['cal']).read_bytes()))
 def tick():assert time.time()<cfg['stop_at']
 from threadpoolctl import threadpool_limits
 with threadpool_limits(1):
  out={}
  for i in CLOCK_TRACKS:
   cold=i in cfg['clock_tracks']
   meta,b,stamp=fetch(p,cfg['index'],i,Path(cfg['cache']),cold,tick)
   fs,_,G,_=restore(meta,b,motion(p) if cold else None)
   out[str(i)]=dict(frames=len(fs),cold=cold,input_sha=stamp,
     probes={str(j):compare(b['x'+str(j)],fs[j],G,cal)for j in [0,19]})
 print(json.dumps(out,default=safe,allow_nan=False))
if __name__=='__main__':main()
