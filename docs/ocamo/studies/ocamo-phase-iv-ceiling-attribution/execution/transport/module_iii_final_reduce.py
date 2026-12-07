"""Reduce Module III reports from complete, independently verified R2 archives."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import json
import sys
from statistics import mean
import tarfile
import time

import module_ii_final_reduce as common

def result_member(ref, first_member):
    def get(start, stop, etag=None):
        args = {'Bucket':common.bucket,'Key':ref['key'],'Range':f'bytes={start}-{stop}'}
        if etag is not None:
            args['IfMatch'] = etag
        for attempt in range(3):
            try:
                response = common.client.get_object(**args)
                assert response['ContentRange'] == f'bytes {start}-{stop}/{ref["bytes"]}'
                with response['Body'] as stream:
                    data = stream.read()
                break
            except (common.IncompleteReadError,common.ReadTimeoutError,
                    common.ResponseStreamingError,common.ProtocolError):
                if attempt==2:
                    raise
                time.sleep(1+attempt)
        assert len(data) == stop-start+1
        return data,response['ETag']
    first, etag = get(0,511)
    header = tarfile.TarInfo.frombuf(first, 'utf-8', 'strict')
    assert header.isfile() and header.name == first_member
    offset = 0
    if first_member != 'result.json':
        offset = 512 + ((header.size + 511)//512)*512
        part, _ = get(offset,offset+511,etag)
        header = tarfile.TarInfo.frombuf(part,'utf-8','strict')
    assert header.isfile() and header.name == 'result.json'
    assert 0 < header.size < 2_000_000
    raw, _ = get(offset+512,offset+511+header.size,etag)
    return json.loads(raw),sha256(raw).hexdigest()

def track(job):
    ordinal, scene, ref = job
    receipt = common.read(ref)
    assert receipt['track'] == ordinal and receipt['freeze_sha256'] == common.freeze_hash
    assert receipt['status'] == 'INDEPENDENT_READBACK_COMPLETE'
    refs = receipt['artifacts']
    names = {f'III-ceiling-{f:02d}' for f in common.match_frames}
    names |= {f'extension-{f:02d}' for f in common.match_frames} | {'III-response-test'}
    assert refs.keys() == names
    result = {'trajectory':ordinal, 'scene':scene, 'members':{}, 'ceilings':{}, 'extensions':{}}
    for name in sorted(names):
        head = ('extension.npz' if name.startswith('extension-') else
                'predictions.npz' if name=='III-response-test' else 'result.json')
        payload, digest = result_member(refs[name],head)
        result['members'][name] = {'result_json_sha256':digest,'archive_sha256':refs[name]['sha256'],
                                   'key':refs[name]['key']}
        assert payload['trajectory'] == ordinal and payload['split'] == 'historical_test'
        if name == 'III-response-test':
            assert len(payload['full_frame_summary']) == 40
            result['response'] = payload['per_track_stratified_neighbors']
            result['strata_frames'] = payload['full_frame_summary']
        else:
            frame = int(name.rsplit('-',1)[-1])
            assert payload['frame'] == frame
            if name.startswith('extension-'):
                assert len(payload['records']) == 48
                result['extensions'][str(frame)] = {
                    'physical_new_evaluations':payload['physical_new_evaluations'],
                    'records':[{k:cell[k] for k in ('condition','epsilon','held_out_hard_min',
                                                    'original','own_extension','common_extension')}
                               for cell in payload['records']],
                }
            else:
                assert len(payload['configurations']) == 16
                result['ceilings'][str(frame)] = payload['configurations']
    return result

def resolve(configs, name):
    seen = set()
    current = name
    while 'equivalent_constraints_to' in configs[current]:
        assert current not in seen
        seen.add(current)
        current = configs[current]['equivalent_constraints_to']
    return configs[current], current

def summarize(tracks):
    geometry, local, extensions, responses = (defaultdict(list) for _ in range(4))
    for row in tracks:
        for frame, configurations in row['ceilings'].items():
            for condition in configurations:
                config, representative = resolve(configurations,condition)
                local[condition].append({
                    'lp_lower':config['local_lp']['lower'], 'lp_upper':config['local_lp']['upper'],
                    'qp_lower':config['response_qp']['lower'], 'qp_upper':config['response_qp']['upper'],
                    'qp_gap':config['response_qp']['gap'], 'constraint_reuse':representative!=condition,
                    'equivalent_to_free':representative=='Free',
                    'held_out_M':config['held_out_minimum']['M'],'held_out_R':config['held_out_minimum']['R'],
                })
                for ep, cell in config['geometry'].items():
                    metrics = {'lower':cell['lower'],'upper':cell['upper'],'gap':cell['upper']-cell['lower'],
                               'held_out_hard_min':cell['held_out_hard_min']}
                    for status in ('FEASIBLE','RULED_OUT','UNRESOLVED'):
                        metrics[status] = cell['status']==status
                    geometry[condition+'/'+ep].append(metrics)
        for frame in row['extensions'].values():
            for cell in frame['records']:
                for mode in ('own_extension','common_extension'):
                    metrics = {name:cell[mode][name] for name in
                               ('near_to_far','positive_witness_failed','positive_witness_retained',
                                'near_far_margin','witness_margin','worst_tied_so3_deg')}
                    extensions[f'{cell["condition"]}/{cell["epsilon"]}/{mode}'].append(metrics)
        for descriptor, neighbors in row['response'].items():
            for neighborhood, strata in neighbors.items():
                for stratum, record in strata.items():
                    metrics = {'coverage':record['coverage'],'population':record['population'],
                               'covered':record['covered']}
                    metrics.update({k:v for k,v in (record.get('metrics') or {}).items()
                                    if v is None or type(v) in (int,float,bool)})
                    for metric in ('nearest_distance','neighbor_radius'):
                        quantiles=(record.get('metrics') or {}).get(metric+'_p50_p95')
                        if quantiles is not None:
                            metrics.update({metric+'_p50':quantiles[0],metric+'_p95':quantiles[1]})
                    responses[f'{descriptor}/{neighborhood}/{stratum}'].append(metrics)
    def reduce(group):
        return {name:{field:common.distribution([row.get(field) for row in rows])
                      for field in sorted(set().union(*(row.keys() for row in rows)))}
                for name,rows in sorted(group.items())}
    return {'finite_bank_certificates':reduce(geometry),'local_certificates':reduce(local),
            'independent_extension':reduce(extensions),'response_prediction':reduce(responses)}

def paired_comparisons(tracks):
    geometry = defaultdict(dict)
    responses = defaultdict(dict)
    for row in tracks:
        identity = (row['scene'],row['trajectory'])
        within = defaultdict(list)
        for configs in row['ceilings'].values():
            for condition in configs:
                cell, _ = resolve(configs,condition)
                for ep, metrics in cell['geometry'].items():
                    for metric,value in (('lower',metrics['lower']),('upper',metrics['upper']),
                                         ('feasible',metrics['status']=='FEASIBLE'),
                                         ('held_out_hard_min',metrics['held_out_hard_min'])):
                        within[condition,ep,metric].append(value)
        for group, values in within.items():
            assert len(values) == 5
            geometry[group][identity] = mean(values)
        for descriptor, neighborhoods in row['response'].items():
            for neighbors, strata in neighborhoods.items():
                for stratum, values in strata.items():
                    for metric in ('normalized_rmse','odd_rmse','even_rmse','sign_accuracy',
                                   'signed_conflict_rate','contribution_weighted_mse'):
                        value = (values.get('metrics') or {}).get(metric)
                        responses[descriptor,neighbors,stratum,metric][identity] = value
    compared = {'geometry_vs_Free':{},'response_vs_X0':{}}
    for (condition,ep,metric),candidate in geometry.items():
        if condition != 'Free':
            compared['geometry_vs_Free'][f'{condition}/{ep}/{metric}'] = common.paired(
                geometry['Free',ep,metric],candidate,**common.options)
    for (descriptor,neighbors,stratum,metric),candidate in responses.items():
        if descriptor == 'X0':
            continue
        reference = responses['X0',neighbors,stratum,metric]
        if any(reference[k] is not None and candidate[k] is not None for k in candidate):
            compared['response_vs_X0'][f'{descriptor}/{neighbors}/{stratum}/{metric}'] = common.paired(
                reference,candidate,**common.options)
    return compared

def extract_cached(job):
    ordinal,scene,ref=job
    folder=Path(__file__).parent/'module-iii-stat-spool'
    folder.mkdir(mode=0o700,exist_ok=True)
    path=folder/f'{ordinal:03}-{ref["sha256"]}.json'
    if path.is_file():
        checked=json.loads(path.read_bytes())
        assert checked['trajectory']==ordinal and checked['scene']==scene and len(checked['members'])==11
        return checked
    result=track(job)
    temporary=path.with_suffix('.new')
    temporary.write_text(json.dumps(result,allow_nan=False))
    temporary.replace(path)
    return result

def main():
    partial=sys.argv[2:]==['--prepare-partial']
    assert partial or len(sys.argv)==2
    handoff_file = Path(sys.argv[1])
    raw = handoff_file.read_bytes()
    manifest = json.loads(raw)
    digest = sha256(raw).hexdigest()
    freeze = manifest['pretest_freeze']
    assert freeze['sha256'] == common.freeze_hash and common.read(freeze) == common.freeze
    key = freeze['key'].rsplit('/',1)[0]+'/FORMAL_CONTINUATION_'+digest[:12]+'.json'
    assert common.read({'key':key,'sha256':digest}) == manifest
    accepted = manifest['modules']['III']['verified']
    n = common.freeze['population']['tracks']
    assert set(accepted) <= {str(i) for i in range(n)}
    assert partial or len(accepted)==n
    plan = common.read(common.freeze['sources']['controls']['HISTORICAL_TEST_PLANNED_MATRIX.json'])
    scenes = {row['track']:row['scene'] for row in plan['tasks']}
    assert len(set(scenes.values())) == common.freeze['statistics']['scenes']
    with ThreadPoolExecutor(8) as pool:
        tracks = list(pool.map(extract_cached,((i,scenes[i],accepted[str(i)]) for i in sorted(map(int,accepted)))))
    if partial:
        print('Staged verified Module III trajectory summaries:',len(tracks))
        return
    doc = {'status':'MODULE_III_STATISTICAL_REDUCTION','tracks':n,'frames':n*40,'banks':n*5,
           'freeze_sha256':common.freeze_hash,'source_handoff_sha256':digest,
           'readback_basis':'Previously independently SHA-256 verified immutable archives. Only result.json TAR members were read for this reduction.',
           'statistics':summarize(tracks),'scene_paired_differences':paired_comparisons(tracks),'per_track':tracks}
    body = (json.dumps(doc,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
    digest = sha256(body).hexdigest()
    key = ('projects/ocamo/phase-iv/formal/'+common.freeze_hash+
           '/module-iii/aggregate-v1/DESCRIPTOR_STATISTICS_'+digest[:12]+'.json')
    common.client.put_object(Bucket=common.bucket, Key=key, Body=body, IfNoneMatch='*')
    ref = {'key':key,'sha256':digest,'bytes':len(body)}
    assert common.read(ref)['tracks'] == n
    (Path(__file__).parent/'module-iii-aggregate-ref.json').write_text(json.dumps(ref)+'\n')
    print(json.dumps(ref))

if __name__ == '__main__':
    main()
