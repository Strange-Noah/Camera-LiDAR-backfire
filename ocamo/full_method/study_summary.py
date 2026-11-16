"""Summarize completed paired online outcomes from the study output directory."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from statistics import mean


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('results', type=Path)
    p.add_argument('output', type=Path)
    a = p.parse_args()
    rows = json.loads((a.results/'summary.json').read_text())['sequences']
    a.output.mkdir(parents=True, exist_ok=False)
    with (a.output/'online-summary.csv').open('w', newline='') as f:
        fields = [key for key in rows[0] if key != 'prefixes']
        writer = csv.DictWriter(f, fields, extrasaction='ignore', lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    paired = {}
    for row in rows:
        paired.setdefault((row['scene'], row['seed']), []).append(row)
    for pair in paired.values():
        if (len(pair) != 2 or pair[0]['observed'] != pair[1]['observed']
                or pair[0]['initial_degrees'] != pair[1]['initial_degrees']):
            raise ValueError('Unpaired online comparison')
    report = {}
    for method in sorted({r['method'] for r in rows}):
        subset = [r for r in rows if r['method'] == method]
        report[method] = {
            'outcomes': dict(Counter(r['final_outcome'] for r in subset)),
            'mean_initial_degrees': mean(r['initial_degrees'] for r in subset),
            'mean_final_degrees': mean(r['final_degrees'] for r in subset),
            'accepted': sum(r['accepted'] for r in subset),
            'rejected': sum(r['rejected'] for r in subset),
            'updates': sum(r['valid_updates'] for r in subset),
            'updates_range': [min(r['valid_updates'] for r in subset),
                              max(r['valid_updates'] for r in subset)],
            'severe_final_errors': sum(r['final_degrees'] > max(2*r['initial_degrees'], 2)
                                       for r in subset),
        }
    (a.output/'online-aggregate.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
