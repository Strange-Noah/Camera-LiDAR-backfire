"""Extend C0 with unique observations from the same frozen training scenes."""
import argparse
import json
from pathlib import Path

import numpy as np

from expanded_preselection import available_keyframes, labeled
from preselection import fit, scores
from preselection_study import evaluate
from run import write_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--roots',type=Path,nargs='+',required=True)
    p.add_argument('--audit',type=Path,required=True)
    p.add_argument('--cached-labels',type=Path,required=True)
    p.add_argument('--cached-classifier',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    audit=json.loads(a.audit.read_text())
    records=json.loads(a.cached_labels.read_text())
    previous=json.loads(a.cached_classifier.read_text())
    frozen=audit['frozen_online_scenes']
    allowed=set(audit['splits']['train'])
    if {r['scene'] for r in records['train']} != allowed:
        raise ValueError('C0 training scenes differ from frozen split')
    a.output.mkdir(parents=True,exist_ok=False)
    observations,_=available_keyframes(a.roots,frozen)
    training=list(records['train'])
    seen={r['camera_token'] for r in training}
    capacity=sum(len(observations[s]) for s in allowed)
    checkpoints=[('C0',len(training),previous['model'])]
    for scene in sorted(allowed):
        extra=[r for r in observations[scene] if r['camera']['token'] not in seen]
        training.extend(labeled(scene,extra))
        seen.update(r['camera']['token'] for r in extra)
        write_json(a.output/'expanded-labels.json',{'train':training})
        print('ADDED',scene,len(training),flush=True)
    if len(seen)!=len(training):
        raise ValueError('Duplicate training observations')
    write_json(a.output/'capacity.json',{'actual_train_capacity':capacity,
        'targets':{str(n):max(0,n-capacity) for n in (5000,10000,20000,45000)},
        'split_scenes':audit['splits'],'C0_frames':checkpoints[0][1]})
    if len(training)>checkpoints[0][1]:
        model=fit([r['features'] for r in training],[r['label'] for r in training])
        model['threshold']=float(np.quantile(scores(model,[r['features'] for r in records['validation']]),.4))
        checkpoints.append(('C_available',len(training),model))
    results=[]
    for name,n,model in checkpoints:
        write_json(a.output/(name+'-model.json'),model)
        validation=records['validation']
        metric=evaluate(validation,scores(model,[r['features'] for r in validation]),model['threshold'])
        results.append({'checkpoint':name,'training_frames':n,
                        'class_counts':{str(c):sum(r['label']==c for r in training[:n]) for c in (0,1)},
                        'training_scenes':len(allowed),'validation':metric})
    selected=max(results,key=lambda r:(r['validation']['balanced_accuracy'],r['training_frames']))
    write_json(a.output/'checkpoints.json',{'checkpoints':results,'selected':selected['checkpoint'],
        'selection_rule':'highest fixed validation balanced accuracy, tie larger training population'})


if __name__=='__main__':
    main()
