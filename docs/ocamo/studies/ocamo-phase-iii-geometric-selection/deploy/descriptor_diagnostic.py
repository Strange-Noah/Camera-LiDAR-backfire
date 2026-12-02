"""Matched Train/Validation descriptor and cache admission on original archive."""
from pathlib import Path
import json, sys,time,hashlib
import numpy as np
from scipy.spatial.transform import Rotation
from phase_iii.diagnostics import descriptors,feature_order,ridge,response_statistics,permute,VARIANTS
from phase_iii.execution import atomic_json
from phase_ii.archive import Archive,prepare_frame
from phase_ii.common import population,PROTOCOL
from phase_ii.line_a.cloud import load_track,frozen_module,read_protocol
from phase_ii.line_b.derivatives import feature_derivatives
from phase_ii.line_b.exact import RAEE

root,checkout=map(Path,sys.argv[1:3]);deadline=int(sys.argv[3])
root.mkdir(exist_ok=True,parents=True)
archive=Archive()
source=frozen_module(checkout,"data")
candidates=[
 Path("/workspace/staging/ocamo"),
 Path("/workspace/results/phase-ii-formal/ocamo-phase-ii-formal-1796049877/efficiency-v11"),
]
def leased():
 if time.time()+50>=deadline or (root/"BUDGET_STOP").exists():raise TimeoutError("work deadline")
pops={split:population(split) for split in ("train","validation")}
expected=hashlib.sha256((PROTOCOL/"population.json").read_bytes()).hexdigest()
assert expected=="f8d9968f91812e0342a0dfac8128d9c3ba154100aa1a98841613a770312280ab"
for split,tracks in pops.items():
 for index,spec in enumerate(tracks):
  leased()
  output=root/split/f"{index:03}.npz"
  if output.exists():continue
  t0=time.monotonic()
  metadata=archive.camera_metadata([spec])
  t=load_track(archive,spec,metadata,source,"Xnew",held_out=False)
  descriptors_seconds=time.monotonic()-t0
  edges=np.r_[0,np.cumsum(t.response.counts)]
  modules={"X0":t.x0,**t.modules}
  offsets=[]; sides=[]; rng_keys=[]; frame_ids=[]
  geom,_=archive.geometry(spec,metadata)
  geom_axes=np.tile(np.asarray(read_protocol("directions.json")["A"])[::2],(3,1))
  for frame in range(40):
   leased()
   ids=t.feature_ids[frame]
   chosen=feature_order(f"{split}/{index}/{frame}",ids)[:min(len(ids),32)]
   offsets.extend(edges[frame]+chosen)
   frame_ids.extend([frame]*len(chosen))
   packet=archive.packet(spec,frame,keys=("xyz","feature_id","weights","image_edge_xy"))
   np.testing.assert_array_equal(ids,packet["feature_id"])
   ev=RAEE();camera=prepare_frame(ev,packet,geom[frame])
   visible,_,_,edge_ids=ev.terms(camera,np.zeros(3))
   active=visible[chosen]; pick=chosen[active]; coef=np.zeros((len(chosen),78))
   if len(pick):
    _,g,h=feature_derivatives(camera.points[pick],camera.intrinsic,camera.tree.data[edge_ids[pick]])
    coef[active]=np.column_stack(((g@geom_axes.T)/t.response.scale_a,
      np.einsum("ja,nab,jb->nj",geom_axes,h,geom_axes)/t.response.scale_c))
   sides.append(coef)
   dist=np.linalg.norm(camera.points[chosen],axis=1)
   rng_keys.extend((np.minimum(7,(dist/10).astype(int))+8*active).tolist())
  observations=np.column_stack((t.response.odd[offsets]/t.response.scale_a,t.response.even[offsets]/t.response.scale_c))
  output.parent.mkdir(parents=True,exist_ok=True)
  tmp=output.with_suffix(".partial")
  with tmp.open("wb") as f:
   np.savez_compressed(f,**{k:v[offsets] for k,v in modules.items()},truth=observations,
            analytic=np.concatenate(sides),frame=frame_ids,stratum=rng_keys,wall=descriptors_seconds)
   f.flush()
  tmp.replace(output)
  atomic_json(root/"LIVE_AII.json",dict(stage="descriptor_rows",split=split,index=index+1,population=len(tracks),
                                      elapsed_per_track=descriptors_seconds))
def collect(split):
 paths=sorted((root/split).glob("*.npz")); assert len(paths)==len(pops[split])
 by={}
 for ord,p in enumerate(paths):
  with np.load(p,allow_pickle=False) as row:
   for k in row.files:
    v=row[k]+ord*40 if k=="frame" else row[k]
    by.setdefault(k,[]).append(np.atleast_1d(v))
 return {k:np.concatenate(v) for k,v in by.items()}
t,v=[collect(k) for k in ("train","validation")]
norm={}
for k in ("X0","XS","XJ","XV"):
 data=np.where(np.isfinite(t[k]),t[k],np.nan)
 mean=np.nan_to_num(np.nanmean(data,axis=0))
 std=np.nan_to_num(np.nanstd(data,axis=0),nan=1.)
 norm[k]=(mean,np.where(std>1e-6,std,1.))
result={}
for spec in VARIANTS:
 leased()
 x,y=descriptors(t,spec,norm),descriptors(v,spec,norm)
 prediction=ridge(x,t["truth"],y)
 result[spec]=response_statistics(prediction,v["truth"],1e-8)
 if spec in ("X0","Xnew","Xphysics"):
  for control,train_group,val_group in [
    ("within-frame",t["frame"],v["frame"]),
    ("within-frame-visibility-range",t["frame"]*16+t["stratum"],v["frame"]*16+v["stratum"])]:
   pred=ridge(permute(x,train_group),t["truth"],permute(y,val_group))
   result[spec+"-"+control]=response_statistics(pred,v["truth"],1e-8)
result["Analytical-now"]=response_statistics(v["analytic"],v["truth"],1e-8)
result["Train mean"]=response_statistics(np.broadcast_to(t["truth"].mean(0),v["truth"].shape),v["truth"],1e-8)
cache={}
for path in candidates:
 if path.exists():
  cache[str(path)]=[str(p.relative_to(path)) for p in path.glob("*cache*") if p.is_dir()]
atomic_json(root/"AII_DESCRIPTORS.json",dict(status="ACCEPTED",tracks={k:len(v) for k,v in pops.items()},
   train_rows=len(t["truth"]),validation_rows=len(v["truth"]),metrics=result,cache_candidates=cache,
   cold_p50=float(np.median(t["wall"])),cold_p95=float(np.quantile(t["wall"],.95)),
   selection="diagnostic only; no architecture freeze"))
