"""Aggregate completed formal B2 comparisons without mixing different tracks or budgets."""

from collections import defaultdict
import json
from pathlib import Path
import sys
import numpy as np

from phase_ii.common import atomic_json, population


def aggregate(root):
    tracks = {split: population(split) for split in ('train','validation')}
    results = defaultdict(dict)
    for receipt in sorted((root/'b2').glob('*/*/*/checkpoint.json')):
        split, index, case = receipt.parts[-4:-1]
        state = json.loads(receipt.read_bytes())['state']
        if state['status'] != 'accepted' or state['output']['termination'] == 'CPU limit reached':
            continue
        algorithm, prefix, calls, share = case.rsplit('-',3)
        payload = state['output']
        if not np.isfinite(payload['best_loss']):
            continue
        results[(split,prefix,calls,algorithm,share)][int(index)] = (
            payload['best_loss'],payload['accounting']['logical_frame_requests'],
            payload['accounting']['cpu_seconds'])
    output=[]
    for (split,prefix,calls,algorithm,share), batch in sorted(results.items()):
        base = results.get((split,prefix,calls,'B00','S0.5'),{})
        paired = sorted(batch.keys() & base.keys())
        by_scene = defaultdict(list)
        for i in paired:
            by_scene[tracks[split][i].scene].append(batch[i][0] - base[i][0])
        rng=np.random.default_rng(20261127)
        values=[np.asarray(by_scene[k]) for k in sorted(by_scene)]
        confidence=None
        if len(values) >= 2:
            draws=rng.integers(0,len(values),size=(2000,len(values)))
            cluster_sums=np.asarray([v.sum() for v in values])
            cluster_sizes=np.asarray([len(v) for v in values])
            sampled=cluster_sums[draws].sum(axis=1)/cluster_sizes[draws].sum(axis=1)
            confidence=np.quantile(sampled,[.025,.975]).tolist()
        output.append(dict(partition=split,prefix=prefix,calls=calls,method=algorithm,
                           global_share=share,ready_tracks=len(batch),expected_tracks=len(tracks[split]),
                           paired_tracks=len(paired),paired_scenes=len(values),
                           mean_loss_difference=float(np.mean([batch[i][0]-base[i][0] for i in paired])) if paired else None,
                           clustered_ci95=confidence,
                           mean_cpu_seconds=float(np.mean([x[2] for x in batch.values()]))))
    atomic_json(root/'B2_DEVELOPMENT_STATS.json',{'analysis':'Matched development loss versus B00; lower is better',
                                               'groups':output})

if __name__=='__main__':
    aggregate(Path(sys.argv[1]))
