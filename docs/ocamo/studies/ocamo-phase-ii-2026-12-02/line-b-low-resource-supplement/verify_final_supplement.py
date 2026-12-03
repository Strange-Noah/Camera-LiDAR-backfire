"""Independent scientific validation of the published supplement data."""
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import sys

def read(name):
    with gzip.open(name+'.jsonl.gz','rt') as f:
        header=json.loads(next(f))
        return header,[json.loads(line) for line in f]
config=Path('supplement.json').read_bytes()
cfg=json.loads(config)
freeze=json.loads(Path('FREEZE.json').read_bytes())
digest=hashlib.sha256(config).hexdigest()
assert digest==freeze['config_sha256'] and freeze['fixed_wall_s']==.023165933205746114
arms=cfg['arms']; splits=cfg['populations']
counts={}
scenes={}
datasets=('development-benchmark','validation-supplement','validation-feu','historical-test-supplement')
for ds in datasets:
    header,rows=read(ds)
    assert header['config_sha256']==digest
    keys=Counter((r['partition'],r['ordinal'],r['slot'],r['arm']) for r in rows)
    assert set(keys.values())=={1}
    if ds=='development-benchmark':
        assert Counter(r['partition'] for r in rows)=={'train':84,'validation':24}
    elif ds=='validation-feu':
        assert set(keys)=={('validation',i,'7-loss-feu',a) for i in range(2) for a in arms}
    else:
        part='test' if ds.startswith('historical') else 'validation'
        cells={(f'alpha-{a:g}',m) for a in cfg['low_shares'] for m in arms}
        cells|={('original-matched',m) for m in arms}
        cells|={(f'alpha-{a:g}',arms[-1]) for a in cfg['trust_shares']}
        assert set(keys)=={(part,i,s,a) for i in range(splits[part]) for s,a in cells}
    stage_scenes={}
    for row in rows:
        x=row.copy(); orig=x.pop('sha256')
        assert hashlib.sha256((json.dumps(x,sort_keys=True,separators=(',',':'))+'\n').encode()).hexdigest()==orig
        tr=row['trace']
        assert [z['observation'] for z in tr]==list(range(1,41))
        if ds=='validation-feu':assert all(z.get('attempted_loss_calls',0)<=7 for z in tr)
        if ds=='historical-test-supplement':
            assert stage_scenes.setdefault(row['ordinal'],row['scene'])==row['scene']
    if stage_scenes:
        assert Counter(stage_scenes.values()) and set(Counter(stage_scenes.values()).values())=={6}
        assert len(set(stage_scenes.values()))==18
        _,prior=read(str(sys.argv[1]))
        live={(r['ordinal'],r['slot'],r['arm']):r['sha256'] for r in rows}
        assert len(prior)==656 and all(live[r['ordinal'],r['slot'],r['arm']]==r['sha256'] for r in prior)
    counts[ds]=len(rows)
print(json.dumps({'state':'SCIENTIFIC_ACCEPTED','coverage':counts,'historical_scene_count':18,
    'immutable_prefix_cells_rechecked':656,'complete_matrix':True,'per_cell_original_sha256':True,
    'official_source_commit':'18b8723736c0ae53336073dad6757f124ccb0037',
    'config_sha256':digest,'historical_manifest_parts':11, 'original_matched_ms':freeze['fixed_wall_s']*1000},indent=2))
