"""Offline final reconciliation of the two preflight sessions. No GPU creation."""
from packctl import *
from poll import existing
from concurrent.futures import ThreadPoolExecutor

def reconcile(first,verify):
    for tag in (first,verify):
        if existing('pf14-dev-'+tag):raise RuntimeError('not yet released')
    with ThreadPoolExecutor(6) as ex:
        a,b,c=[json.loads(v) for v in ex.map(get,[base+first+'/done',base+verify+'/done',base+'pack-27a/report'])]
    assert a['stage']==b['stage']=='verified' and a['readback'] and b['readback']
    proof=json.loads(get(base+verify+'/spec.json',b['freeze']))
    assert proof['parent']['done_sha']==sha(get(base+first+'/done')) and proof['parent']['source']==a['freeze']
    assert proof['recovery']==sha(Path('pf14/recover.py').read_bytes())
    raw=a['measurement']; check=b['measurement']; stats=raw['stats']
    expected=sum(t['frames']*t['jobs'] for t in c['packets'])
    assert expected==stats['rows']==21120 and check['duplicate_skipped']==check['recovered']==528
    assert sum(x['valid'] for x in check['checks'])==stats['valid']
    empty=sum(x['empty_reprojected'] for x in check['checks'])
    assert stats['valid']+empty==expected and stats['invalid']==0
    assert stats['center_drift_m']<=1e-6 and raw['checks'][-1]['pass']
    assert a['smoke']['keys']==b['smoke']['keys']==426 and a['gpu'].split(',')[0]==b['gpu'].split(',')[0]
    telemetry=json.loads(get(base+first+'/telemetry',a['telemetry']['sha256']))
    assert len(telemetry)==stats['gpu_samples']
    public=dict(stage='DEVELOPMENT_ONLY',test_launched=False,original_all_updated_gate=raw['numerical_pass'],
              replay_gate=bool(check['passed']),zero_visibility_verified=empty,pressure=stats,independent=check,
              admission=raw['checks'],package_s=c['seconds'],pressure_session_s=a['elapsed'],verifier_session_s=b['elapsed'],
              write_and_restore_s=a['including_smoke_and_storage_s']-a['timings']['pressure'],
              max_observed_device_mem_MiB=max(x[1] for x in telemetry),
              controls=dict(pressure=a['freeze'],recovery=b['freeze']),
              private_receipts={tag:sha(enc(doc)) for tag,doc in [(first,a),(verify,b)]})
    for i,r in enumerate(check['checks']):
        assert r['n']==c['packets'][i]['frames'] and r['matched']==[160,240][i]
    return public

if __name__=='__main__':
    print(json.dumps(reconcile(sys.argv[1],sys.argv[2]),indent=2))
