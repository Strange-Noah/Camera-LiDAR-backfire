"""Reduce the frozen Module II artifacts after all 108 independent readbacks."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from statistics import mean, median
import json
import sys
import time

from botocore.config import Config
from botocore.exceptions import IncompleteReadError, ReadTimeoutError, ResponseStreamingError
from botocore.session import Session
from urllib3.exceptions import ProtocolError

bucket = 'ocamo-research'
client = Session(profile='r2-ocamo').create_client(
    's3', region_name='auto',
    endpoint_url='https://<R2_ACCOUNT_ID>.r2.cloudflarestorage.com',
    config=Config(signature_version='s3v4', max_pool_connections=8, s3={'addressing_style':'path'}),
)
base = Path(__file__).parent
freeze_raw = (base / 'run/PRETEST_FREEZE.json').read_bytes()
freeze_hash = sha256(freeze_raw).hexdigest()
freeze = json.loads(freeze_raw)
assert freeze['status'] == 'FROZEN' and freeze['historical_test_authorized']
thresholds = [str(value) for value in freeze['rules']['so3_thresholds_deg']]
options = {'seed':freeze['statistics']['seed'], 'draws':freeze['statistics']['draws']}

def read(ref):
    for attempt in range(3):
        try:
            with client.get_object(Bucket=bucket, Key=ref['key'])['Body'] as body:
                raw = body.read()
            break
        except (IncompleteReadError, ReadTimeoutError, ResponseStreamingError, ProtocolError):
            if attempt == 2:
                raise
            time.sleep(attempt + 1)
    assert sha256(raw).hexdigest() == ref['sha256']
    assert 'bytes' not in ref or len(raw) == ref['bytes']
    return json.loads(raw)

stats_src = (base / 'frozen-paired.py').read_bytes()
assert sha256(stats_src).hexdigest() == freeze['identities']['code']['paired.py']
stats = {}
exec(compile(stats_src, 'paired.py', 'exec'), stats)
paired = stats['paired_scene_interval']
stable = stats['stable_fresh_time']

share_arms = {'00':('S','Q','T','GQ','GT'), '02':('S','Q','T'), '05':('S','Q','T')}
modes = ('end_to_end','optimizer_only','kernel_ready_end_to_end')
online = {f'II-{s}-{m}-{a}' for s, arms in share_arms.items() for m in modes for a in arms}
match_frames = (0,9,19,29,39)
cumulative_frames = (0,4,9,19,39)
match = {f'II-matched-{f:02d}' for f in match_frames}
cumulative = 'II-cumulative-shared-test'

def replay_metrics(result):
    trace = result['trace']
    assert len(trace) == 40
    stable_trace = [dict(row, output_s=row['output_time']) for row in trace]
    fresh = [row for row in trace if row['fresh_output']]
    published = [row for row in fresh if row['candidate'] is not None and row['theta_before'] is not None]
    changed = sum(any(abs(a-b)>1e-12 for a,b in zip(row['candidate'], row['theta_before'], strict=True))
                  for row in published)
    horizon = trace[-1]['available_time'] + trace[-1]['slot_allowance']
    metrics = {'final_so3_deg':trace[-1]['so3_degrees'], 'fresh_output_fraction':len(fresh)/40,
               'changed_rotation_fraction':changed/40,
               'mean_output_latency_s':mean(row['output_latency'] for row in fresh) if fresh else None,
               'first_fresh_output_s':fresh[0]['output_time'] if fresh else None}
    for field in ('deadline_miss','budget_expired','completed_optimization','policy_or_optimizer_timeout',
                  'worker_cpu_seconds','worker_wall_seconds','physical_process_cpu_s',
                  'physical_process_wall_s','excluded_preparation_wall_s'):
        values = [row[field] for row in trace if row.get(field) is not None]
        metrics['mean_frame_'+field] = mean(values) if values else None
        metrics['coverage_frame_'+field] = len(values)/len(trace)
    for threshold in thresholds:
        value = stable(stable_trace, float(threshold))
        metrics['stable_'+threshold] = value is not None
        metrics['recovery_s_'+threshold] = value
        metrics['restricted_recovery_s_'+threshold] = value if value is not None else horizon
    return metrics

def track(job):
    ordinal, scene, ref = job
    receipt = read(ref)
    assert receipt['track'] == ordinal and receipt['freeze_sha256'] == freeze_hash
    assert receipt['status'] == 'INDEPENDENT_READBACK_COMPLETE'
    references = receipt['artifacts']
    assert set(references) == online | match | {cumulative}
    record = {'scene':scene, 'track':ordinal,
              'cpu_model':receipt.get('hardware_readback',{}).get('cpu_model','unrecorded'),
              'online':{}, 'matched':{}, 'cumulative':{}}
    for condition in sorted(online):
        payload = read(references[condition])
        assert payload['trajectory'] == ordinal and payload['split'] == 'historical_test'
        record['online'][condition] = replay_metrics(payload)
    for name in sorted(match):
        payload = read(references[name])
        record['matched'][str(payload['frame'])] = payload['attribution']
    payload = read(references[cumulative])
    for row in payload['prefixes']:
        record['cumulative'][str(row['frame'])] = {
            threshold:{mode:row['thresholds'][threshold][mode]['preference']
                       for mode in ('current','cumulative')}
            for threshold in thresholds
        }
    return record

def distribution(values):
    valid = [value for value in values if value is not None]
    return {'n':len(valid), 'mean':mean(valid) if valid else None, 'median':median(valid) if valid else None}

def analyze(records):
    summary, differences = {}, {}
    for condition in sorted(online):
        cells = [row['online'][condition] for row in records]
        summary[condition] = {metric:distribution([cell[metric] for cell in cells]) for metric in cells[0]}
    for share, arms in share_arms.items():
        for mode in modes:
            def c(arm):
                return f'II-{share}-{mode}-{arm}'
            for reference, candidate in [('S',a) for a in arms if a!='S'] + ([('Q','GQ'),('T','GT')] if share=='00' else []):
                key = c(candidate)+'-vs-'+reference
                differences[key] = {}
                for metric in summary[c(candidate)]:
                    left = {(row['scene'],row['track']):row['online'][c(reference)][metric] for row in records}
                    right = {(row['scene'],row['track']):row['online'][c(candidate)][metric] for row in records}
                    if any(left[k] is not None and right[k] is not None for k in left):
                        differences[key][metric] = paired(left,right,**options)
    return {'absolute':summary,'scene_paired_differences':differences}

def offline(records):
    result = {'matched':{},'cumulative':{}}
    for frame in match_frames:
        for threshold in thresholds:
            for arm in ('Q','T'):
                rows = [r['matched'][str(frame)][arm][threshold] for r in records]
                metrics = {key:distribution([row[key] for row in rows]) for key in
                           ('A_deg','B_deg','C_deg','G','gap_per_feature','uncertain','rescue_raw','harm_raw')}
                metrics['classification'] = {s:sum(row['classification']==s for row in rows) for s in ('S0','S1','S2','S3','S4')}
                metrics['net_rescue_rate'] = mean(int(row['rescue_raw'])-int(row['harm_raw']) for row in rows)
                failures = [row for row in rows if row['C_deg'] > float(threshold)]
                metrics['rescue_given_local_failure'] = distribution([row['rescue_raw'] for row in failures])
                result['matched'][f'{frame:02d}/{threshold}/{arm}'] = metrics
    for frame in cumulative_frames:
        for threshold in thresholds:
            transitions = defaultdict(int)
            for row in records:
                r = row['cumulative'][str(frame)][threshold]
                transitions[r['current']+'->'+r['cumulative']] += 1
            result['cumulative'][f'{frame:02d}/{threshold}'] = dict(transitions)
    return result

def main():
    handoff = Path(sys.argv[1]).read_bytes()
    handoff_hash = sha256(handoff).hexdigest()
    m = json.loads(handoff)
    freeze_ref = m['pretest_freeze']
    assert freeze_ref['sha256'] == freeze_hash
    assert read(freeze_ref) == freeze
    root = freeze_ref['key'].rsplit('/',1)[0]
    assert read({'key':root+'/FORMAL_CONTINUATION_'+handoff_hash[:12]+'.json','sha256':handoff_hash}) == m
    accepted = m['modules']['II']['verified']
    n = freeze['population']['tracks']
    assert set(accepted) == {str(i) for i in range(n)}, 'Full independent Module II acceptance required'
    plan = read(freeze['sources']['controls']['HISTORICAL_TEST_PLANNED_MATRIX.json'])
    scenes = {r['track']:r['scene'] for r in plan['tasks']}
    assert len(set(scenes.values())) == freeze['statistics']['scenes']
    with ThreadPoolExecutor(8) as pool:
        records = list(pool.map(track, ((i,scenes[i],accepted[str(i)]) for i in range(n))))
    by_cpu = defaultdict(list)
    for row in records:
        by_cpu[row['cpu_model']].append(row)
    report = {'status':'MODULE_II_STATISTICAL_REDUCTION', 'freeze_sha256':freeze_hash,
              'source_handoff_sha256':handoff_hash, 'tracks':n, 'matched_frames':n*5,
              'online_replays':n*len(online), 'timings_and_outcomes_by_cpu':
              {cpu:{'tracks':len(rows),**analyze(rows)} for cpu,rows in sorted(by_cpu.items())},
              'offline':offline(records), 'per_track':records}
    body = (json.dumps(report,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
    digest = sha256(body).hexdigest()
    key = 'projects/ocamo/phase-iv/formal/'+freeze_hash+'/module-ii/aggregate-v1/SEARCH_STATISTICS_'+digest[:12]+'.json'
    client.put_object(Bucket=bucket, Key=key, Body=body, IfNoneMatch='*')
    ref = {'key':key,'sha256':digest,'bytes':len(body)}
    assert read(ref)['tracks'] == n
    (base/'module-ii-aggregate-ref.json').write_text(json.dumps(ref)+'\n')
    print(json.dumps(ref))

if __name__ == '__main__':
    main()
