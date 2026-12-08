"""Reduce the full accepted E3-T Validation population to compact reviewable tables."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
from pathlib import Path
from statistics import median
import sys
import tarfile

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'e3truncated'))
import collect

c=collect.c
archive=c.archive
FORMATS=('raw','mass_m','mass_n','projected')
EXPECTED_BANKS=(0,9,19,29,39)
RADII=(.5,1.,2.)


def reduce_trajectory(item):
    ordinal,receipt=item
    ref=receipt['artifact']
    data=json.loads(gzip.decompress(collect.read_verified(archive.r,ref)))
    frames=data['frames']
    assert data['partition']=='validation' and not data['historical_test_opened']
    assert data['track_ordinal']==ordinal and [x['frame'] for x in frames]==list(range(40))
    groups=defaultdict(list)
    roster=None
    for frame in frames:
        seen=set()
        for cell in frame['conditions']:
            label=(cell['selector'],cell['retention'])
            assert label not in seen
            seen.add(label)
            extracted=frame['unique_subsets'][cell['subset_sha256']]
            assert ('bank' in extracted['variants']['raw'])==(frame['frame'] in EXPECTED_BANKS)
            groups[label].append(extracted)
        if roster is None:
            roster=seen
        else:
            assert roster==seen
    assert len(roster)==60
    summary=[]
    for (selector,retention),blocks in sorted(groups.items()):
        def middle(key):
            valid=[b[key] for b in blocks if b[key] is not None]
            return median(valid) if valid else None
        for mode in FORMATS:
            variants=[b['variants'][mode] for b in blocks if mode in b['variants']]
            banks=[v['bank'] for v in variants if 'bank' in v]
            errors=[x['error_deg'] for x in banks]
            summary.append({'selector':selector,'retention':retention,'mode':mode,
                'defined_frames':len(variants), 'bank_count':len(banks),
                'target_bank_count':len(EXPECTED_BANKS),
                'weighted_response_median':middle('oracle_response_mass_recall'),
                'unweighted_response_median':middle('response_mass_recall'),
                'net_relative_response_error_median':middle('net_relative_error'),
                'held_correct':sum(v['held_out']['correct'] for v in variants),
                'held_total':sum(v['held_out']['total'] for v in variants),
                'construction_correct':sum(v['construction']['correct'] for v in variants),
                'construction_total':sum(v['construction']['total'] for v in variants),
                'frame_minimum_margin_median':median(v['min_margin'] for v in variants) if variants else None,
                'frame_minimum_margin_worst':min((v['min_margin'] for v in variants),default=None),
                'frame_minimum_margin_positive':sum(v['min_margin']>0 for v in variants),
                'bank_hits':{str(r):sum(e<=r+1e-12 for e in errors) for r in RADII},
                'bank_error_median_deg':median(errors) if errors else None})
    print('verified and reduced',ordinal,flush=True)
    return {'ordinal':ordinal,'artifact':ref,'rows':summary,'frames':40,'banks':5,
            'oracle_held_correct':sum(f['full_held']['correct'] for f in frames),
            'oracle_held_total':sum(f['full_held']['total'] for f in frames)}


def main():
    qref=c.read(ROOT/'e3truncated/queue-r2-ref.json')
    q=json.loads(archive.checked_bytes(qref))['completed']['validation']
    assert set(q)==set(map(str,range(24)))
    # Only the population labels are needed from the pinned source package.
    import io
    with tarfile.open(fileobj=io.BytesIO(archive.checked_bytes(archive.r.freeze['sources']['original']))) as sources:
        pop=json.load(sources.extractfile('Phase_II/phase_ii/protocol/population.json'))
    validation=[x for x in pop['tracks'] if x['partition']=='validation']
    assert len(validation)==24
    names={name:f'V{idx+1:02}' for idx,name in enumerate(sorted({x['scene'] for x in validation}))}
    assert len(names)==4
    with ThreadPoolExecutor(max_workers=3) as pool:
        results=list(pool.map(reduce_trajectory,[(i,q[str(i)]) for i in range(24)]))
    for entry in results:
        entry['scene']=names[validation[entry['ordinal']]['scene']]
    rows=[]
    for scope in ['ALL',*sorted(names.values())]:
        subset=[v for v in results if scope in ('ALL',v['scene'])]
        for i,first in enumerate(subset[0]['rows']):
            condition={k:first[k] for k in ('selector','retention','mode')}
            cells=[v['rows'][i] for v in subset]
            assert all(all(row[k]==val for k,val in condition.items()) for row in cells)
            row={'scene':scope,**condition,'trajectories':len(subset)}
            for key in ('weighted_response_median','unweighted_response_median','net_relative_response_error_median',
                        'frame_minimum_margin_median','bank_error_median_deg'):
                vals=[cell[key] for cell in cells if cell[key] is not None]
                row[key+'_over_trajectories']=median(vals) if vals else None
                row[key+'_range_over_trajectories']=[min(vals),max(vals)] if vals else None
            for key in ('defined_frames','bank_count','target_bank_count','held_correct','held_total',
                        'construction_correct','construction_total','frame_minimum_margin_positive'):
                row[key]=sum(cell[key] for cell in cells)
            row['bank_hits']={str(r):sum(cell['bank_hits'][str(r)] for cell in cells) for r in RADII}
            rows.append(row)
    data={'status':'STATIC_VALIDATION_POPULATION_READBACK_COMPLETE','split':'Validation',
          'historical_test_locked':True,'trajectory_count':24,'frame_count':960,'banks':120,
          'local_conditions':24*40*60,'bank_conditions':24*5*60,
          'input_acceptance':qref,'scene_labels':'Four stable anonymous labels in lexicographic order of frozen scene identity',
          'trajectories':results,'summaries':rows}
    output=ROOT/'E3_T_VALIDATION_POPULATION.json'
    output.write_text(json.dumps(data,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n')
    print(output.name,output.stat().st_size,flush=True)


if __name__=='__main__':
    main()
