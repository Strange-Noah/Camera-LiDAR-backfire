"""Use the existing formatter, strict zero gate and official subset evaluator."""
import argparse,json,pickle
from pathlib import Path
import numpy as np


def load_raw(root,tokens):
    import torch
    from mmdet3d.core.bbox import LiDARInstance3DBoxes
    from ocamo.online_spatial.infer import digest
    raw=[];completion=json.loads((root/'complete.json').read_text())
    for token in tokens:
        path=root/(token+'.npz');receipt=json.loads((root/(token+'.receipt.json')).read_text())
        assert receipt['recovery_id']==completion['recovery_id'] and digest(path)==receipt['sha256']
        import hashlib
        geometry=receipt['geometry']
        with (root/'geometry.jsonl').open('rb') as evidence:evidence.seek(geometry['offset']);record=evidence.read(geometry['bytes'])
        assert hashlib.sha256(record).hexdigest()==geometry['sha256']
        state=json.loads(record);assert state['token']==token and state['recovery_id']==completion['recovery_id'] and len(state['cameras'])==6
        with np.load(path,allow_pickle=False) as x:
            raw.append({'boxes_3d':LiDARInstance3DBoxes(torch.from_numpy(x['boxes']),box_dim=x['boxes'].shape[1]),'scores_3d':torch.from_numpy(x['scores']),'labels_3d':torch.from_numpy(x['labels'].astype(np.int64))})
    return raw


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['infos','dataroot','output']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--predictions',type=Path);p.add_argument('--cached-reference',type=Path);p.add_argument('--condition-id')
    p.add_argument('--keep-formatted',action='store_true');p.add_argument('--subset-tokens',type=Path);p.add_argument('--zero-reference',type=Path)
    a=p.parse_args()
    from importlib.metadata import version
    assert version('nuscenes-devkit')=='1.1.9'
    import torch
    if torch.cuda.is_available():raise RuntimeError('Scoring/zero comparison runs on CPU, not an idle GPU')
    from environment.bevfusion.experiments.subset_evaluation import format_subset,official_subset
    from environment.bevfusion.experiments.handoff import load_predictions
    from environment.bevfusion.experiments.pair_validation import validate_zero_predictions
    if a.cached_reference:
        assert a.predictions is None and a.subset_tokens and a.condition_id and not a.zero_reference
        manifest,reference=load_predictions(a.cached_reference,a.condition_id)
        lookup=dict(zip(manifest['condition']['subset']['sample_tokens'],reference))
        tokens=json.loads(a.subset_tokens.read_text());assert set(tokens)<=set(lookup)
        raw=[lookup[t] for t in tokens]
    else:
        assert a.predictions
        completion=json.loads((a.predictions/'complete.json').read_text());tokens=completion['tokens']
        if a.subset_tokens:tokens=json.loads(a.subset_tokens.read_text());assert set(tokens)<=set(completion['tokens'])
        raw=load_raw(a.predictions,tokens)
    a.output.mkdir(parents=True,exist_ok=False)
    if a.zero_reference:
        assert completion['identity']['zero_correction_check']
        manifest,reference=load_predictions(a.zero_reference,completion['original_condition_id'])
        lookup=dict(zip(manifest['condition']['subset']['sample_tokens'],reference))
        try:gate=validate_zero_predictions([lookup[t] for t in tokens],raw)
        except ValueError as error:
            (a.output/'zero-prediction-gate.json').write_text(json.dumps({'status':'FAIL','error':str(error)},indent=2)+'\n');raise
        (a.output/'zero-prediction-gate.json').write_text(json.dumps(gate,indent=2)+'\n')
    with a.infos.open('rb') as f:infos=pickle.load(f)['infos']
    filename=format_subset(raw,tokens,infos,'fusion',a.output/'formatted')
    from nuscenes import NuScenes
    from nuscenes.eval.detection.config import config_factory
    nusc=NuScenes(version='v1.0-trainval',dataroot=str(a.dataroot),verbose=False)
    if a.subset_tokens or len(tokens)!=6019:
        mapping=json.loads(Path(filename).read_text())['results'];result=official_subset(nusc,mapping,tokens)
        from nuscenes.eval.common.loaders import load_gt,add_center_dist,filter_eval_boxes
        from nuscenes.eval.common.data_classes import EvalBoxes
        from nuscenes.eval.detection.data_classes import DetectionBox
        full=load_gt(nusc,'val',DetectionBox,verbose=False);gt=EvalBoxes()
        for token in tokens:gt.add_boxes(token,full[token])
        add_center_dist(nusc,gt);filter_eval_boxes(nusc,gt,config_factory('detection_cvpr_2019').class_range,verbose=False)
        result['gt_boxes_after_official_filtering']=sum(len(gt[t]) for t in tokens)
        result['sample_count']=len(tokens)
        if a.zero_reference:
            original_file=format_subset([lookup[t] for t in tokens],tokens,infos,'fusion',a.output/'formatted-original')
            reference_metrics=official_subset(nusc,json.loads(Path(original_file).read_text())['results'],tokens)
            reference_metrics['sample_count']=len(tokens);reference_metrics['gt_boxes_after_official_filtering']=result['gt_boxes_after_official_filtering']
            (a.output/'original-subset-metrics.json').write_text(json.dumps(reference_metrics,indent=2)+'\n')
            if not a.keep_formatted:Path(original_file).unlink()
        (a.output/'subset-metrics.json').write_text(json.dumps(result,indent=2)+'\n')
    else:
        from nuscenes.eval.detection.evaluate import NuScenesEval
        evaluator=NuScenesEval(nusc,config=config_factory('detection_cvpr_2019'),result_path=filename,eval_set='val',output_dir=str(a.output/'official'),verbose=False)
        evaluator.main(render_curves=False)
    from ocamo.online_spatial.infer import digest
    (a.output/'formatted-receipt.json').write_text(json.dumps({'sha256':digest(filename),'sample_count':len(tokens),'retained':a.keep_formatted},indent=2)+'\n')
    if not a.keep_formatted:Path(filename).unlink()  # Only the new unique output's scratch JSON; compact predictions remain.

if __name__=='__main__':main()
