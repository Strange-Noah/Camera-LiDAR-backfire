"""Corrected-only inference in the ORIGINAL qualified BEVFusion runtime/overlay."""
import argparse,gzip,hashlib,json,os,pickle,tempfile,uuid,time
from pathlib import Path
import numpy as np
from ocamo.online_spatial.integration import read_original,wrap_online_dataset
from ocamo.online_spatial.compact_writer import CompactWriter,B64OrderedWriter,validate_committed


def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024**2),b''):h.update(b)
    return h.hexdigest()


def main():
    invocation_started=time.perf_counter()
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['pairs','manifest','config','checkpoint','calibration','expected-inputs','output']:p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--output-budget-bytes',type=int,required=True);p.add_argument('--condition',required=True);p.add_argument('--execution-id',required=True);p.add_argument('--zero-correction',action='store_true');p.add_argument('--execute-gpu',action='store_true')
    p.add_argument('--stop-file',type=Path,default=Path('/home/bfbaseline/results/ocamo-resource-stop'))
    a=p.parse_args()
    if not a.execute_gpu or os.geteuid()==0 or os.environ.get('PROJECT_DATASET_WRITE_GUARD')!='landlock':raise RuntimeError('Explicit GPU execution and original readonly workload wrapper required')
    if a.stop_file.exists():raise SystemExit(75)
    row=next(r for r in json.loads(a.pairs.read_text())['conditions'] if r['name']==a.condition)
    original=read_original(a.manifest,row['manifest_sha256'],row['condition_id']);body=original['condition']
    assert digest(a.config)==body['config_sha256'] and digest(a.checkpoint)==body['checkpoint_sha256']
    assert digest('/workspace/results/validation-baseline-preparation/validation-file-manifest.json')==body['dataset_sha256']
    import torch,mmcv
    assert torch.__version__=='1.10.1+cu113' and mmcv.__version__=='1.4.0'
    from mmcv import Config
    from mmcv.parallel import MMDataParallel,collate
    from mmcv.runner import wrap_fp16_model
    from mmdet3d.datasets import build_dataset
    from mmdet3d.models import build_model
    from environment.bevfusion.experiments.geometry_dataset import inject_geometry
    from environment.bevfusion.validation.input_protocol import traced_dataset
    from environment.bevfusion.experiments.source_identity import source_identity
    import environment.bevfusion.validation.input_protocol as frozen_input
    assert source_identity()==body['source_sha256'] and digest(frozen_input.__file__)==body['input_protocol_sha256']
    assert Path('/workspace/cache/bevfusion-runtime/runtime.sha256').read_text().split()[0]==body['runtime_sha256']
    assert Path('/opt/bevfusion/.git/HEAD').read_text().strip()=='db75150717a9462cb60241e36ba28d65f6908607'
    from analysis.throughput.pipeline import PreparedDataset,ordered_loader,restore_forward_rng,array_hash,tensor_array
    import inspect
    states={};fingerprints=[]
    for f in sorted((a.calibration/a.condition).glob('*.json.gz')):
        receipt=json.loads(f.with_suffix('.receipt.json').read_text());assert digest(f)==receipt['sha256'] and receipt['condition_id']==row['condition_id'];fingerprints.append(receipt['sha256'])
        d=json.loads(gzip.decompress(f.read_bytes()))
        for record in d['records']:
            assert record['sample_token'] not in states
            states[record['sample_token']]=record['states']
    if not states:raise ValueError('No completed calibration scenes')
    if a.zero_correction:
        for token in states:
            for s in states[token].values():s['theta']=[0.,0.,0.];s.pop('corrected_camera2lidar',None)
    tokens=[t for t in body['subset']['sample_tokens'] if t in states]
    assert len(tokens)==len(states)
    identity={'original_condition_id':row['condition_id'],'calibration_chunks':fingerprints,'protocol':'same-observation-post-update','zero_correction_check':a.zero_correction,'adapter_sha256':digest(Path(__file__).with_name('integration.py')),'inference_sha256':digest(Path(__file__)),'compact_writer_sha256':digest(Path(__file__).with_name('compact_writer.py')),'original_b64_writer_sha256':digest(inspect.getfile(B64OrderedWriter)),'loader_workers':4,'prefetch_per_worker':2,'writer_depth':2}
    cid=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest();out=a.output/cid;out.mkdir(parents=True,exist_ok=True)
    cfg=Config.fromfile(str(a.config))
    assert cfg.data.test.ann_file=='/workspace/datasets/nuscenes-validation/nuscenes_infos_val.pkl'
    assert digest(cfg.data.test.ann_file)=='b58c90ad6b8067df115be7d97b397f7c81d4a6aac2ed887384928ae88dce464c'
    assert digest(a.expected_inputs)=='10e881faf79d323e36708572192bf7cad664860cd086080bf2559ba7e54b065a'
    dataset=build_dataset(cfg.data.test);by={i['token']:i for i in dataset.data_infos};dataset.data_infos=[by[t] for t in tokens]
    cached=set()
    for token in tokens:
        if (out/(token+'.receipt.json')).exists():validate_committed(out,token,cid);cached.add(token)
    if len(cached)==len(tokens):
        from environment.bevfusion.experiments.experiment_manifest import atomic_json
        atomic_json(out/'complete.json',{'status':'PREDICTIONS_COMPLETE','recovery_id':cid,'identity':identity,'tokens':tokens,'original_condition_id':row['condition_id'],'dataset_level_evaluation':'NOT_EXECUTED','completion_mode':'VERIFIED_CACHE_ONLY'})
        return
    pending_tokens=[t for t in tokens if t not in cached]
    dataset.data_infos=[by[t] for t in pending_tokens]
    if hasattr(dataset,'flag'):dataset.flag=np.zeros(len(pending_tokens),dtype=np.uint8)
    expected={r['token']:r for r in map(json.loads,a.expected_inputs.read_text().splitlines())}
    used=sum(max(p.stat().st_blocks*512,((p.stat().st_size+4095)//4096)*4096) for p in a.output.rglob('*') if p.is_file())
    evidence=out/'input-evidence'/uuid.uuid4().hex
    class PreparedOnline(PreparedDataset):
        def _prepare(self):
            self.owner=os.getpid();self.evidence_root.mkdir(parents=True,exist_ok=True)
            def trace(token,cameras):self.geometry={'token':token,'cameras':cameras}
            wrap_online_dataset(self.base,self.cameras,states,inject_geometry,trace)
            traced_dataset(self.base,self.evidence_root/('worker-%d.jsonl'%self.owner),self.expected)
    prepared=PreparedOnline(dataset,body,{t:expected[t] for t in tokens},evidence)
    iterator=iter(ordered_loader(prepared,4,2))
    temporary=tempfile.TemporaryDirectory();success=False;writer=None;timings=[]
    try:
        torch.manual_seed(0);cfg.model.pretrained=None;cfg.model.train_cfg=None
        if cfg.model.encoders.get('camera'):cfg.model.encoders.camera.backbone.init_cfg=None
        model=build_model(cfg.model,test_cfg=cfg.get('test_cfg'));raw=torch.load(str(a.checkpoint),map_location='cpu');state=raw.get('state_dict',raw)
        classes=raw.get('meta',{}).get('CLASSES')
        if classes is not None and list(classes)!=list(dataset.CLASSES):raise ValueError('Checkpoint class identity mismatch')
        model.load_state_dict({k[7:] if k.startswith('module.') else k:v for k,v in state.items()},strict=True);model.CLASSES=dataset.CLASSES;del raw,state
        torch.cuda.set_device(0);torch.backends.cudnn.benchmark=True
        torch.distributed.init_process_group('gloo',init_method='file://'+temporary.name+'/init',rank=0,world_size=1)
        if cfg.get('fp16') is not None:wrap_fp16_model(model)
        model=MMDataParallel(model.cuda(),device_ids=[0]).eval()
        writer=CompactWriter(out,cid,row['condition_id'],tokens,used,a.output_budget_bytes,depth=2,execution={'pod_id':a.execution_id,'gpu':torch.cuda.get_device_name(0),'torch':torch.__version__,'mmcv':mmcv.__version__})
        loop_started=time.perf_counter();fresh_index=0
        for index,token in enumerate(tokens):
            if a.stop_file.exists():
                writer.finish()
                from environment.bevfusion.experiments.experiment_manifest import atomic_json
                atomic_json(out/'paused.json',{'status':'PAUSED_RESOURCE_RESERVE','recovery_id':cid,'next_index':index,'epoch':time.time(),'receipt_cache_preserved':True})
                raise SystemExit(75)
            if token in cached:
                writer.submit(index,token,None,reused=True);continue
            tick=time.perf_counter();packet=next(iterator);loader_wait=time.perf_counter()-tick
            assert packet['index']==fresh_index and packet['token']==token
            fresh_index+=1
            assert packet['token']==token and packet['input']==expected[token]
            assert packet['geometry']['token']==token
            for key in ['camera2lidar','lidar2camera','lidar2image']:
                actual=tensor_array(packet['data'][key]);expected_geometry=np.asarray([c[key] for c in packet['geometry']['cameras']],dtype=actual.dtype)
                if not np.array_equal(actual,expected_geometry):raise ValueError('Model-facing '+key+' differs from the current six-camera state')
            data=packet['data'];assert array_hash(data['points'])==expected[token]['points_sha256'];restore_forward_rng(packet)
            target=out/(token+'.npz');receipt=out/(token+'.receipt.json')
            if receipt.exists():raise ValueError('Concurrent prediction writer detected')
            # Preserve an interrupted, uncommitted write as evidence. Only files
            # in this exact new recovery identity can be quarantined and rerun.
            for pending in [target,target.with_suffix('.part')]:
                if pending.exists():pending.rename(pending.with_name(pending.name+'.uncommitted-'+uuid.uuid4().hex))
            tick=time.perf_counter()
            with torch.no_grad():result=model(return_loss=False,rescale=True,**collate([data],samples_per_gpu=1))[0]
            forward_seconds=time.perf_counter()-tick
            assert array_hash(data['points'])==expected[token]['points_sha256']
            boxes=result['boxes_3d'].tensor.detach().cpu().numpy();scores=result['scores_3d'].detach().cpu().numpy();labels=result['labels_3d'].detach().cpu().numpy()
            assert np.isfinite(boxes).all() and np.isfinite(scores).all() and len(boxes)==len(scores)==len(labels) and ((labels>=0)&(labels<10)).all()
            assert (boxes[:,3:6]>0).all() and ((scores>=0)&(scores<=1)).all()
            write=writer.submit(index,token,{'boxes':boxes,'scores':scores,'labels':labels.astype(np.int16),'geometry':packet['geometry']})
            timings.append({'index':index,'token':token,'loader_wait_seconds':loader_wait,'worker_prepare_seconds':packet['prepare_seconds'],'forward_seconds':forward_seconds,**write})
            print('PREDICTED',a.condition,index,token,time.time(),flush=True)
        writer.finish()
        (out/'complete.json').write_text(json.dumps({'status':'PREDICTIONS_COMPLETE','recovery_id':cid,'identity':identity,'tokens':tokens,'original_condition_id':row['condition_id'],'dataset_level_evaluation':'NOT_EXECUTED'},indent=2)+'\n');success=True
    finally:
        try:
            if writer is not None:writer.finish()
        finally:
            try:
                from environment.bevfusion.experiments.experiment_manifest import atomic_json
                atomic_json(out/'throughput-profile.json',{'status':'PASS' if success else 'FAILED','rows':timings,'writer':writer.times if writer else [],'invocation_seconds':time.perf_counter()-invocation_started,'frames_fresh':len(timings),'frames_reused':len(cached),'scope':'Actual OCaMo-corrected runtime, not historical B64 speed guarantee','overlapping_timers':True})
            finally:
                if hasattr(iterator,'_shutdown_workers'):iterator._shutdown_workers()
                if torch.distributed.is_initialized():torch.distributed.destroy_process_group()
                temporary.cleanup()

if __name__=='__main__':main()
