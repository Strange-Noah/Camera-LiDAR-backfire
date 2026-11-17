"""Read-only live balance and conservative reserve policy; never adds credit."""
import json,math,time,tomllib,urllib.request
from pathlib import Path

def read_balance():
    key=tomllib.loads((Path.home()/'.runpod/config.toml').read_text())['apikey']
    request=urllib.request.Request('https://api.runpod.io/graphql',method='POST',data=json.dumps({'query':'query { myself { clientBalance currentSpendPerHr } }'}).encode(),headers={'Authorization':'Bearer '+key,'Content-Type':'application/json'})
    with urllib.request.urlopen(request,timeout=15) as response:body=json.load(response)
    if body.get('errors'):raise RuntimeError('Balance API rejected query')
    value=body['data']['myself'];balance=float(value['clientBalance']);rate=float(value.get('currentSpendPerHr') or 0)
    if not math.isfinite(balance) or not math.isfinite(rate) or rate<0:raise ValueError('Invalid balance response')
    return {'balance_usd':balance,'account_hourly_usd':rate,'epoch':time.time()}

def reserve_decision(snapshot,now,minimum_hourly,policy):
    age=max(0,now-snapshot['epoch']);rate=max(minimum_hourly,snapshot['account_hourly_usd'])
    available=snapshot['balance_usd']-rate*age/3600
    reason='OK'
    if available<=policy['reserve_usd']+policy['pause_buffer_usd']:reason='LOW_FUNDS'
    elif age>policy['max_stale_seconds']:reason='BALANCE_STALE'
    return {'reason':reason,'conservative_available_usd':available,'observed_balance_usd':snapshot['balance_usd'],'balance_age_seconds':age,'hourly_depletion_upper_usd':rate,'reserve_usd':policy['reserve_usd']}

def remaining_authorization(grant,ledger):
    entries=ledger.get('entries',[])
    spent=sum(row['gpu_compute_usd_upper'] for row in entries)
    used_seconds=sum(row['runtime_seconds_upper'] for row in entries)
    return {'gpu_compute_remaining_usd':grant['max_compute_usd']-grant['container_cost_reserve_usd']-spent,'runtime_remaining_seconds':grant['max_runtime_seconds']-used_seconds,'spent_gpu_compute_usd_upper':spent,'runtime_used_seconds_upper':used_seconds}

def record_spend(grant,ended,reason):
    if not grant.get('spend_ledger_path'):return
    import fcntl,os
    p=Path(grant['spend_ledger_path']);p.parent.mkdir(parents=True,exist_ok=True)
    with p.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        ledger=json.loads(p.read_text()) if p.exists() else {'authorization_max_usd':27.,'entries':[]}
        previous=next((row for row in ledger['entries'] if row['pod_id']==grant['pod_id']),None)
        if previous and previous['ended_epoch_upper']>=ended:return
        if previous:
            ledger.setdefault('superseded_estimate_history',[]).append(previous)
            ledger['entries']=[row for row in ledger['entries'] if row['pod_id']!=grant['pod_id']]
        seconds=max(0,ended-grant['started_epoch'])
        ledger['entries'].append({'pod_id':grant['pod_id'],'started_epoch':grant['started_epoch'],'ended_epoch_upper':ended,'runtime_seconds_upper':seconds,'gpu_hourly_usd':grant['actual_hourly_usd'],'gpu_compute_usd_upper':seconds*grant['actual_hourly_usd']/3600,'reason':reason,'basis':'request-to-account-404 upper estimate, not posted invoice'})
        temporary=p.with_suffix('.part')
        with temporary.open('w') as f:json.dump(ledger,f,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())
        temporary.replace(p)
