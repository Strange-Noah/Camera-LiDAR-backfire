"""Plot independent test metrics for the fixed 40% validation operating point."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('classifier', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    study = json.loads(args.classifier.read_text())
    rows = [(r['train']['frames'],
             next(t for t in r['thresholds'] if t['requested_rejection'] == .4)['test'])
            for r in study['sizes'] if 'thresholds' in r]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), sharey=True)
    for axis, metric in zip(axes, ('accuracy', 'balanced_accuracy')):
        for key, label in [('features', 'Clean feature construction'),
                           ('runtime_plus', 'Runtime (+)'),
                           ('runtime_minus', 'Runtime (−)')]:
            axis.plot([x for x, _ in rows],
                      [v[key]['aggregate'][metric] for _, v in rows],
                      marker='o', label=label)
        baseline = rows[0][1]['features']['aggregate']['majority_accuracy'] if metric == 'accuracy' else .5
        axis.axhline(baseline, color='gray', linestyle=':', label='Majority reference')
        axis.set(xlabel='Training frames', ylabel=metric.replace('_', ' ').capitalize(),
                 ylim=(0, 1), xticks=[x for x, _ in rows])
        axis.grid(alpha=.2)
    axes[0].legend(fontsize=8)
    fig.suptitle('Independent classifier test at the 40% validation rejection target')
    fig.tight_layout()
    with args.output.open('xb') as stream:
        fig.savefig(stream, format='png', dpi=150)


if __name__ == '__main__':
    main()
