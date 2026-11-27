"""Detached root controller. Requires explicit formal authorization and cost guard.

Scientific children keep the original readonly user and unchanged algorithms.
An infrastructure controller supplies authorization+guard before invocation and
terminates the owned GPU on this controller's completion marker or deadline.
"""
import argparse,csv,gzip,hashlib,importlib.util,json,os,shutil,signal,subprocess,threading,time,uuid
from pathlib import Path
from ocamo.online_spatial.publish_pilot import main as publish,retained

class ResourcePause(RuntimeError):pass

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def atomic(p,body):
    p.parent.mkdir(parents=True,exist_ok=True);part=p.with_suffix('.part')
    with part.open('w') as f:json.dump(body,f,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())
    part.replace(p)

def checked_authorization(grant,guard,now):
    assert grant['enabled'] is True and grant['scope']=='online-spatial-formal-25'
    assert grant['region']=='EU-RO-1' and grant['volume_id']=='p6vb29fmlu'
    assert 0<grant['actual_hourly_usd']<=grant['max_hourly_usd']
    assert guard['pod_id']==grant['pod_id'] and guard['status']=='ARMED'
    assert guard['deadline_epoch']<=grant['deadline_epoch']
    assert now<guard['deadline_epoch'] and grant['deadline_epoch']-grant['started_epoch']<=grant['max_runtime_seconds']
    assert (grant['deadline_epoch']-grant['started_epoch'])/3600*grant['actual_hourly_usd']+grant['container_cost_reserve_usd']<=grant['max_compute_usd']
    return min(grant['deadline_epoch'],guard['deadline_epoch'])

def restore_outputs(persistent,local,identity,prediction_conditions=None):
    selected=None if prediction_conditions is None else {p.parent.name for p in (persistent/'predictions').glob('*/complete.json') if json.loads(p.read_text())['original_condition_id'] in prediction_conditions}
    owner=persistent/'owner.json'
    if owner.exists():
        prior=json.loads(owner.read_text())
        if prior!=identity:
            transport={'controller_sha256','storage_format','publisher_sha256','packed_persistence_sha256'}
            assert {k:v for k,v in prior.items() if k not in transport}=={k:v for k,v in identity.items() if k not in transport},'Scientific identity differs; no transport-only resume'
            archive=persistent/'owner-history'/('owner-'+sha(owner)+'.json');archive.parent.mkdir(exist_ok=True)
            if not archive.exists():shutil.copy2(owner,archive)
    else:assert all(p.name=='termination-request.json' for p in persistent.rglob('*') if p.is_file())
    for source in persistent.rglob('*'):
        if not source.is_file() or source.name in ['termination-request.json','.publisher.lock']:continue
        relative=source.relative_to(persistent)
        if selected is not None and len(relative.parts)>2 and relative.parts[0]=='predictions' and relative.parts[1] not in selected and source.name!='complete.json':continue
        if 'bundles' in source.relative_to(persistent).parts:continue
        assert not source.is_symlink()
        target=local/source.relative_to(persistent);target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists():
            if sha(target)==sha(source):continue
            if source.suffix=='.jsonl' or source.name in ['progress.json','publisher-error.json']:
                shutil.copy2(source,target.with_name(target.name+'.durable-'+uuid.uuid4().hex));continue
            raise ValueError('Conflicting local/durable scientific artifact: '+str(target))
        shutil.copy2(source,target)
    from ocamo.online_spatial.packed_persistence import restore_predictions
    for root in (persistent/'predictions').glob('*'):
        if root.is_dir() and (selected is None or root.name in selected):restore_predictions(root,local/'predictions'/root.name)


def decode_reference(row,index,archive_path,dest):
    # Use original bounded-shards reader, retain only seven original handoff files.
    source=Path(row['original_prediction_source']);publication=next(r['publication'] for r in index['conditions'] if r['name']==row['name'])
    spec=importlib.util.spec_from_file_location('original_archive',archive_path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    assert sha(source/'index.json')==publication['index_sha256'] and sha(source/'receipt.json')==publication['receipt_sha256']
    archive=m.read_index(source);assert archive['archive_id']==publication['archive_id'] and archive['condition_id']==row['condition_id']
    raw=next(r for r in archive['files'] if r['path'].endswith('/raw_predictions.pkl'));prefix=raw['path'].rsplit('/',1)[0]
    dest.mkdir(parents=True,exist_ok=True)
    for name in ['manifest.json','sample_tokens.json','raw_predictions.pkl','input_trace.jsonl','geometry_trace.jsonl','execution_report.json','completion.json']:
        entry=next(r for r in archive['files'] if r['path']==prefix+'/'+name);target=dest/name
        if target.exists():assert sha(target)==entry['sha256'];continue
        part=target.with_suffix('.part')
        with part.open('wb') as out:
            for chunk in entry['chunks']:
                with (source/chunk['shard']).open('rb') as f:f.seek(chunk['offset']);payload=f.read(chunk['bytes'])
                assert len(payload)==chunk['bytes'] and hashlib.sha256(payload).hexdigest()==chunk['sha256'];out.write(payload)
        assert sha(part)==entry['sha256'];part.replace(target)
    assert sha(dest/'raw_predictions.pkl')==row['raw_prediction_sha256']


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--config',type=Path,required=True);a=parser.parse_args();cfg=json.loads(a.config.read_text())
    assert os.geteuid()==0
    grant=json.loads(Path(cfg['authorization']).read_text());guard=json.loads(Path(cfg['guard_receipt']).read_text());deadline=checked_authorization(grant,guard,time.time())
    plan=json.loads(Path(cfg['pairs']).read_text());assert len(plan['conditions'])==25
    calibration_receipt=json.loads(Path(cfg['calibration_admission']).read_text());assert calibration_receipt['status']=='PASS' and len(calibration_receipt['conditions'])==25
    decision=json.loads(Path(cfg['research_decision']).read_text())
    assert cfg['execution_mode']==decision['execution_mode']=='corrected-only-historical-reference'
    assert decision['decision']=='USER_EXPLICIT_CORRECTED_ONLY_PROCEED' and decision['strict_zero_identity']=='FAIL_UNCHANGED'
    assert grant.get('corrected_only_explicit_authorization') is True
    local=Path(cfg['local_output']).resolve();persistent=Path(cfg['persistent_output']).resolve()
    assert str(local).startswith('/home/bfbaseline/results/') and str(persistent).startswith('/workspace/results/ocamo/')
    assert 0<cfg['persistent_budget_bytes']<=cfg['initial_volume_free_bytes']-cfg['minimum_free_bytes']
    identity={'job_id':cfg['job_id'],'inference_sha256':sha(Path(__file__).parents[1]/'infer.py'),'controller_sha256':sha(Path(__file__)),'evaluation_sha256':sha(Path(__file__).parents[1]/'evaluate.py'),'analysis_sha256':sha(Path(__file__).parents[1]/'analyze.py'),'pairs_sha256':sha(Path(cfg['pairs'])),'calibration_admission_sha256':sha(Path(cfg['calibration_admission'])),'accepted_metrics_sha256':sha(Path(cfg['accepted_metrics_csv'])),'execution_mode':cfg['execution_mode'],'research_decision_sha256':sha(Path(cfg['research_decision'])),'storage_format':'packed-predictions-v1','publisher_sha256':sha(Path(__file__).parents[1]/'publish_pilot.py'),'packed_persistence_sha256':sha(Path(__file__).parents[1]/'packed_persistence.py')}
    # Restore only this owned output namespace, never another run or accepted data.
    if persistent.exists():
        pending={r['condition_id'] for r in plan['conditions'] if not (persistent/'evaluation'/r['name']/'condition-complete.json').exists()} if cfg.get('evaluation_only') else None
        restore_outputs(persistent,local,identity,pending)
    local.mkdir(parents=True,exist_ok=True);atomic(local/'owner.json',identity)
    for profile in (local/'predictions').glob('*/throughput-profile.json'):
        archive=local/'execution-history'/sha(profile)/'throughput-profile.json';archive.parent.mkdir(parents=True,exist_ok=True)
        if not archive.exists():shutil.copy2(profile,archive)
    for p in [local,*local.rglob('*')]:os.chown(p,20002,20002)
    status={'job_id':cfg['job_id'],'status':'RUNNING','completed':[],'started_epoch':time.time()};stop=threading.Event();active=[]
    def check_output_budget():
        used=0
        for p in local.rglob('*'):
            if not retained(p,local):continue
            size=p.stat();used+=max(size.st_blocks*512,((size.st_size+4095)//4096)*4096)
        if used>cfg['persistent_budget_bytes']:raise OSError('New output budget exhausted; preserve results without expanding storage')
    def mirror():
        while not stop.wait(60):
            try:
                check_output_budget()
                publish(local,persistent)
                admission=persistent.parent/'storage-admission-packed-v2.json'
                if not admission.exists():
                    from ocamo.online_spatial.packed_persistence import durable_tokens,manifests
                    roots=list((persistent/'predictions').glob('*'))
                    count=sum(len(durable_tokens(root)) for root in roots)
                    packed_count=sum(len(d['tokens']) for root in roots for _,d in manifests(root))
                    if packed_count>=79:
                        used=int(subprocess.check_output(['du','-sx','--block-size=1',str(persistent/'predictions')],text=True,timeout=30).split()[0])
                        file_bytes=sum(p.stat().st_blocks*512 for root in roots for p in root.rglob('*') if p.is_file())
                        packed_used=sum(p.stat().st_blocks*512 for root in roots for p in (root/'bundles').glob('*') if p.is_file())
                        loose_used=sum(p.stat().st_blocks*512 for root in roots for p in root.iterdir() if p.is_file() and (p.suffix=='.npz' or p.name.endswith('.receipt.json')))
                        directory_bytes=sum(p.stat().st_blocks*512 for root in roots for p in [root,*root.rglob('*')] if p.is_dir())
                        shared_used=max(0,file_bytes-packed_used-loose_used)
                        # This FUSE volume reports ~1-2MB for directory inodes.
                        # They are per-condition overhead, not bytes per frame.
                        projected=loose_used+int(((packed_used/packed_count+shared_used/count)*150475+directory_bytes/max(1,len(roots))*25)*1.2)+512*1024**2
                        ok=projected<=cfg['persistent_budget_bytes'] and shutil.disk_usage('/home/bfbaseline').free>projected-used+2*1024**3
                        atomic(admission,{'status':'PASS' if ok else 'FAIL','format':'packed-predictions-v1','measured_durable_production_samples':count,'packed_samples':packed_count,'persistent_prediction_allocated_bytes':used,'packed_file_allocated_bytes':packed_used,'directory_allocated_bytes':directory_bytes,'regular_file_allocated_bytes':file_bytes,'projection_basis':'Per-frame regular files plus per-condition directory allocation; directory inodes not extrapolated per frame','preserved_legacy_loose_bytes':loose_used,'projected_full_outputs_with_20_percent_margin_and_512MiB_extra':projected,'new_output_budget_bytes':cfg['persistent_budget_bytes'],'conservative_initial_volume_free_bytes':cfg['initial_volume_free_bytes']})
                        if not ok:raise OSError('Measured packed corrected-output allocation exceeds existing storage; no expansion')
                try:
                    gpu=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,memory.total','--format=csv,noheader,nounits'],timeout=10,text=True).strip()
                except Exception as error:gpu=type(error).__name__
                telemetry={'epoch':time.time(),'gpu_utilization_and_vram':gpu,'volume_free_bytes':shutil.disk_usage('/workspace').free,'host_memory':Path('/proc/meminfo').read_text().splitlines()[:5],'completed_conditions':list(status['completed']),'condition':status.get('condition')}
                with (local/'telemetry.jsonl').open('a') as f:f.write(json.dumps(telemetry)+'\n')
                if not (local/'persisted-readback.json').exists():
                    from ocamo.online_spatial.packed_persistence import packed_readback
                    readback=packed_readback(persistent)
                    if readback:atomic(local/'persisted-readback.json',dict(readback,epoch=time.time()))
            except Exception as error:
                import traceback
                atomic(local/'publisher-error.json',{'error_type':type(error).__name__,'error':str(error),'traceback':traceback.format_exc(),'at':time.time()})
                for child in list(active):
                    if child.poll() is None:os.killpg(child.pid,signal.SIGTERM)
                return
    def progress():atomic(local/'progress.json',status);publish(local,persistent)
    def run(module,args,cpu=False):
        if Path('/home/bfbaseline/results/ocamo-resource-stop').exists():raise ResourcePause('Resource reserve requested pause')
        if deadline-time.time()<60:raise TimeoutError('Authorized runtime exhausted')
        if shutil.disk_usage('/workspace').free<cfg['minimum_free_bytes']:raise OSError('Persistent filesystem free-space floor')
        env=['env','-u','RUNPOD_API_KEY','PROJECT_OUTPUT_MODE=local','PROJECT_CUDA_SANDBOX=1','PYTHONPATH=/opt/management:/opt/bevfusion','OMP_NUM_THREADS=2','MKL_NUM_THREADS=2','OPENBLAS_NUM_THREADS=1','MPLBACKEND=Agg']
        if cpu:env+=['CUDA_VISIBLE_DEVICES=']
        if module=='ocamo.online_spatial.evaluate' and '--cached-reference' in args and cfg.get('authenticated_saved_reference'):
            module='ocamo.online_spatial.ops.evaluate_saved_reference'
        cmd=['runuser','-u','bfbaseline','--',*env,'/usr/bin/python3','/opt/management/scripts/run_readonly_experiment.py','--','/opt/venvs/bevfusion/bin/python','-B','-m',module,*map(str,args)]
        invoked=time.time();child=subprocess.Popen(cmd,start_new_session=True);active[:]=[child]
        try:
            child.wait(timeout=max(1,deadline-time.time()-45))
            if child.returncode==75:raise ResourcePause('Receipt-preserving inference pause')
            if child.returncode:raise subprocess.CalledProcessError(child.returncode,cmd[:5])
        except BaseException:
            if child.poll() is None:
                os.killpg(child.pid,signal.SIGTERM)
                try:child.wait(timeout=15)
                except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait(timeout=10)
            raise
        finally:
            active.clear()
            with (local/'execution-commands.jsonl').open('a') as log:log.write(json.dumps({'module':module,'arguments':list(map(str,args)),'cpu_only':cpu,'started_epoch':invoked,'elapsed_seconds':time.time()-invoked,'returncode':child.poll()})+'\n')
    def receipt_eval(output,args):
        receipt=output/'evaluation-receipt.json'
        if receipt.exists():
            saved=json.loads(receipt.read_text());assert saved['arguments']==list(map(str,args))
            assert all(sha(output/name)==digest for name,digest in saved['files'].items());return
        if output.exists():output.rename(output.with_name(output.name+'.incomplete-'+uuid.uuid4().hex))
        run('ocamo.online_spatial.evaluate',args,True)
        atomic(receipt,{'arguments':list(map(str,args)),'files':{str(p.relative_to(output)):sha(p) for p in output.rglob('*.json')}})
    worker=threading.Thread(target=mirror,daemon=True);worker.start()
    index=json.loads(Path(cfg['original_index']).read_text());completed=[]
    with Path(cfg['accepted_metrics_csv']).open() as f:accepted_metrics={r['name']:r for r in csv.DictReader(f)}
    try:
        if cfg.get('prioritize_inference_only'):
            status['completed']=[r['name'] for r in plan['conditions'] if (local/'evaluation'/r['name']/'condition-complete.json').exists()]
            prediction_index=[]
            for row in plan['conditions']:
                name=row['name']
                ready=[p for p in (local/'predictions').glob('*/complete.json') if json.loads(p.read_text())['original_condition_id']==row['condition_id'] and not json.loads(p.read_text())['identity']['zero_correction_check']]
                if ready:
                    assert len(ready)==1
                    durable_completion=persistent/ready[0].relative_to(local)
                    assert durable_completion.exists() and sha(durable_completion)==sha(ready[0])
                    body=json.loads(ready[0].read_text());assert len(body['tokens'])==len(set(body['tokens']))==6019
                    prediction_index.append({'name':name,'condition_id':row['condition_id'],'completion':str(ready[0].relative_to(local)),'completion_sha256':sha(ready[0]),'samples':6019})
                    status['predictions_completed']=[r['name'] for r in prediction_index]
                    continue
                status.update(condition=name,stage='PRIORITY_GPU_INFERENCE');progress()
                if not ready:
                    run('ocamo.online_spatial.infer',['--pairs',cfg['pairs'],'--manifest',str(Path(cfg['manifests'])/row['manifest_filename']),'--config',cfg['resolved_config'],'--checkpoint',cfg['checkpoint'],'--calibration',cfg['calibration'],'--expected-inputs',cfg['expected_inputs'],'--output',str(local/'predictions'),'--output-budget-bytes',cfg['prediction_budget_bytes'],'--condition',name,'--execution-id',grant['pod_id'],'--execute-gpu'])
                    ready=[p for p in (local/'predictions').glob('*/complete.json') if json.loads(p.read_text())['original_condition_id']==row['condition_id'] and not json.loads(p.read_text())['identity']['zero_correction_check']]
                assert len(ready)==1
                completion=json.loads(ready[0].read_text());assert len(completion['tokens'])==len(set(completion['tokens']))==6019
                progress()
                from ocamo.online_spatial.packed_persistence import durable_tokens
                assert durable_tokens(persistent/'predictions'/ready[0].parent.name)==set(completion['tokens'])
                prediction_index.append({'name':name,'condition_id':row['condition_id'],'completion':str(ready[0].relative_to(local)),'completion_sha256':sha(ready[0]),'samples':6019})
                status['predictions_completed']=[r['name'] for r in prediction_index]
            atomic(local/'predictions-complete-index.json',{'status':'PREDICTIONS_COMPLETE','conditions':prediction_index,'samples':150475,'evaluation':'Existing completed metrics preserved; remaining evaluation deferred to CPU'})
            status.update(status='PREDICTIONS_COMPLETE_EVALUATION_DEFERRED',stage='FINAL_PREDICTION_PERSISTENCE');progress()
            atomic(persistent/'termination-request.json',{'status':'PREDICTIONS_COMPLETE_EVALUATION_DEFERRED','pod_id':grant['pod_id'],'at':time.time()})
            return
        for row in plan['conditions']:
            name=row['name'];saved_condition=local/'evaluation'/name/'condition-complete.json'
            if saved_condition.exists():
                saved=json.loads(saved_condition.read_text());assert saved['entry']['original_condition_id']==row['condition_id']
                # Prior raw predictions were already admitted/read back. CPU resume
                # revalidates accepted score artifacts and completion manifests;
                # it does not restore every old NPZ just to reuse those scores.
                checked={p:digest for p,digest in saved['files'].items() if not cfg.get('evaluation_only') or p.startswith('evaluation/') or p.endswith('/complete.json')}
                assert checked and all(sha(local/p)==digest for p,digest in checked.items())
                completed.append(saved['entry']);status['completed'].append(name);status.update(condition=name,stage='VERIFIED_RESUME_SKIP')
                # As in the existing inference-priority prepass, verified immutable
                # results need no repeated full-tree publication during CPU resume.
                if cfg.get('evaluation_only'):atomic(local/'progress.json',status)
                else:progress()
                continue
            status.update(condition=name,stage='CPU_EVALUATION' if cfg.get('evaluation_only') else 'INFERENCE');progress()
            if cfg.get('evaluation_only'):
                # CPU continuation must never regenerate predictions or alter their completion manifests.
                ready=[p for p in (local/'predictions').glob('*/complete.json') if json.loads(p.read_text())['original_condition_id']==row['condition_id'] and not json.loads(p.read_text())['identity']['zero_correction_check']]
                assert len(ready)==1 and len(json.loads(ready[0].read_text())['tokens'])==6019
                assert sha(ready[0])==sha(persistent/ready[0].relative_to(local))
            else:
                run('ocamo.online_spatial.infer',['--pairs',cfg['pairs'],'--manifest',str(Path(cfg['manifests'])/row['manifest_filename']),'--config',cfg['resolved_config'],'--checkpoint',cfg['checkpoint'],'--calibration',cfg['calibration'],'--expected-inputs',cfg['expected_inputs'],'--output',str(local/'predictions'),'--output-budget-bytes',cfg['prediction_budget_bytes'],'--condition',name,'--execution-id',grant['pod_id'],'--execute-gpu'])
            matched=[p for p in (local/'predictions').glob('*/complete.json') if json.loads(p.read_text())['original_condition_id']==row['condition_id'] and not json.loads(p.read_text())['identity']['zero_correction_check']]
            assert len(matched)==1;completion=matched[0];predictions=completion.parent;body=json.loads(completion.read_text());assert len(body['tokens'])==6019 and len(set(body['tokens']))==6019
            condition_dir=local/'evaluation'/name;common=['--infos',cfg['infos'],'--dataroot',cfg['dataroot']]
            output=condition_dir/'full';receipt_eval(output,['--predictions',predictions,*common,'--output',output])
            entry={'name':name,'sigma':row['sigma'],'seed':row['seed'],'original_condition_id':row['condition_id'],'corrected_completion':str(completion),'corrected_metrics':str(output/'official/metrics_summary.json')}
            original=accepted_metrics[name];assert original['condition_id']==row['condition_id'] and int(original['samples'])==6019
            original_metrics=condition_dir/'accepted-original.json';atomic(original_metrics,{'mAP':float(original['mAP_percent'])/100,'NDS':float(original['NDS_percent'])/100,'accepted_official_summary_sha256':original['official_summary_sha256']});entry['perturbed_metrics']=str(original_metrics)
            # Keep only this new scratch extraction; archived originals never change.
            scratch=Path(cfg['reference_scratch'])/name;decode_reference(row,index,cfg['archive_module'],scratch)
            early=[];late=[]
            for chunk in sorted((Path(cfg['calibration'])/name).glob('*.json.gz')):
                records=json.loads(gzip.decompress(chunk.read_bytes()))['records'];early.extend(r['sample_token'] for r in records[:10]);late.extend(r['sample_token'] for r in records[10:])
            for period,selected in [('early',early),('late',late)]:
                token_file=condition_dir/(period+'-tokens.json');atomic(token_file,selected)
                for kind in ['corrected','perturbed']:
                    output=condition_dir/(period+'-'+kind)
                    args=['--predictions',predictions] if kind=='corrected' else ['--cached-reference',scratch,'--condition-id',row['condition_id']]
                    receipt_eval(output,[*args,*common,'--subset-tokens',token_file,'--output',output]);entry[period+'_'+kind+'_metrics']=str(output/'subset-metrics.json')
            files=[p for p in predictions.rglob('*') if retained(p,local)]+[p for p in condition_dir.rglob('*.json') if p.name!='condition-complete.json' and retained(p,local)]
            atomic(saved_condition,{'entry':entry,'files':{str(p.relative_to(local)):sha(p) for p in files}})
            completed.append(entry);status['completed'].append(name);status.update(stage='CONDITION_DURABLE',samples=6019);progress()
            # Scratch is disposable copied bytes on ephemeral container disk only.
            assert str(scratch.resolve()).startswith('/home/bfbaseline/results/')
            shutil.rmtree(scratch)
        references={r['name']:r['metrics'] for r in plan['references']}
        complete_index={'conditions':completed,'clean':references['clean_fusion'],'lidar':references['lidar_only']}
        # Reference names are validated from the actual plan; do not infer aliases.
        atomic(local/'completed-index.json',complete_index)
        figure_receipt=local/'figure-receipt.json'
        if figure_receipt.exists():
            saved=json.loads(figure_receipt.read_text());assert all(sha(local/p)==digest for p,digest in saved.items())
        else:
            if (local/'figures').exists():(local/'figures').rename(local/('figures.incomplete-'+uuid.uuid4().hex))
            run('ocamo.online_spatial.analyze',['--completed-index',local/'completed-index.json','--calibration',cfg['calibration'],'--output',local/'figures'],True)
            atomic(figure_receipt,{str(p.relative_to(local)):sha(p) for p in (local/'figures').rglob('*') if p.is_file()})
        status.update(status='COMPLETE',stage='FINAL_PERSISTENCE');progress()
        for p in local.rglob('*'):
            if retained(p,local):
                relative=p.relative_to(local)
                if relative.parts[0]=='predictions' and (p.suffix=='.npz' or p.name.endswith('.receipt.json')):continue
                assert sha(p)==sha(persistent/relative)
        atomic(persistent/'termination-request.json',{'status':'COMPLETE','pod_id':grant['pod_id'],'at':time.time()})
    except ResourcePause as error:
        status.update(status='PAUSED_RESOURCE_RESERVE',error=str(error));progress()
        atomic(persistent/'termination-request.json',{'status':'PAUSED_RESOURCE_RESERVE','pod_id':grant['pod_id'],'at':time.time()});raise
    except BaseException as error:
        status.update(status='FAILED',error_type=type(error).__name__,error=str(error));progress()
        atomic(persistent/'termination-request.json',{'status':'FAILED','pod_id':grant['pod_id'],'at':time.time()});raise
    finally:
        stop.set();worker.join(timeout=30);publish(local,persistent)

if __name__=='__main__':
    try:main()
    except ResourcePause:raise SystemExit(75)
