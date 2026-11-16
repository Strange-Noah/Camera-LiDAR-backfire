"""Compare fixed LogitBoost learning sizes and validation-calibrated thresholds."""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from preselection import fit, metrics, scores


REJECTIONS = (0., .2, .4, .6)


def describe(rows):
    return {'scenes': len({r['scene'] for r in rows}), 'frames': len(rows),
            'classes': dict(Counter(r['label'] for r in rows))}


def evaluate(rows, values, threshold, column=None):
    labels = np.array([row['label'] for row in rows])
    accepted = values >= threshold if threshold is not None else np.ones(len(rows), bool)
    result = metrics(labels, accepted)
    negative_count = result['tn'] + result['fp']
    recall = result['suitable_recall']
    result.update(
        balanced_accuracy=(recall + result['tn']/negative_count)/2
        if recall is not None and negative_count else None,
        majority_accuracy=max(np.mean(labels == 0), np.mean(labels == 1)),
        actual_rejection=float(np.mean(~accepted)),
        suitable_rate_accepted=float(labels[accepted].mean()) if accepted.any() else None,
        suitable_rate_rejected=float(labels[~accepted].mean()) if (~accepted).any() else None,
    )
    if column and all(column in r.get('endpoint_margin', {}) for r in rows):
        margin = np.array([r['endpoint_margin'][column] for r in rows])
        result['endpoint_by_decision'] = {
            name: {'mean_margin': float(margin[mask].mean()),
                   'clean_preferred_fraction': float((margin[mask] > 0).mean())}
            if mask.any() else None
            for name, mask in [('accepted', accepted), ('rejected', ~accepted)]
        }
    return result


def study(records, evaluation_scenes):
    populations = {k: {r['scene'] for r in rows} for k, rows in records.items()}
    groups = [*populations.values(), set(evaluation_scenes)]
    if any(left & right for i, left in enumerate(groups) for right in groups[i+1:]):
        raise ValueError('Scene overlap')
    training, validation = records['train'], records['validation']
    scenes = sorted(populations['train'])
    sizes = sorted(set([min(12, len(scenes)), max(1, len(scenes)//2), len(scenes)]))
    results = []
    model = None
    for size in sizes:
        chosen = set(scenes[:size])
        subset = [r for r in training if r['scene'] in chosen]
        if len({r['label'] for r in subset}) < 2:
            results.append({'train': describe(subset), 'status': 'ONE_CLASS'})
            continue
        model = fit([r['features'] for r in subset], [r['label'] for r in subset])
        val = scores(model, [r['features'] for r in validation])
        levels = []
        for rate in REJECTIONS:
            threshold = float(np.quantile(val, rate)) if rate else None
            level = {'requested_rejection': rate, 'threshold': threshold,
                     'validation': evaluate(validation, val, threshold)}
            for split, rows in records.items():
                if split in ('train', 'validation'):
                    continue
                level[split] = {}
                columns = ('features', 'runtime_plus', 'runtime_minus')
                for column in columns:
                    if all(column in row for row in rows):
                        values = scores(model, [row[column] for row in rows])
                        level[split][column] = {
                            'aggregate': evaluate(rows, values, threshold, column),
                            'by_scene': {
                                scene: evaluate([r for r in rows if r['scene'] == scene],
                                                values[[r['scene'] == scene for r in rows]], threshold, column)
                                for scene in sorted(populations[split])
                            },
                        }
            levels.append(level)
        model['threshold'] = next(x['threshold'] for x in levels if x['requested_rejection'] == .4)
        results.append({'train': describe(subset), 'scenes': sorted(chosen), 'thresholds': levels})
    return {'populations': {k: describe(rows) for k, rows in records.items()},
            'sizes': results, 'model': model}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--records', type=Path, required=True)
    p.add_argument('--frozen-inventory', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    populations = json.loads(args.frozen_inventory.read_text())['populations']
    frozen = populations['evaluation_previous'] + populations['evaluation_heldout']
    result = study(json.loads(args.records.read_text()), frozen)
    with args.output.open('x') as f:
        json.dump(result, f, indent=2, allow_nan=False)


if __name__ == '__main__':
    main()
