"""Report observed inference separately from unmeasured scoring overhead."""
import json, math, time
from pathlib import Path
from ocamo.online_spatial.ops.production import atomic


def summarize(observations, grant, balance):
    last = observations[-1]
    first = last['first_formal_inference_epoch']
    end = last['last_formal_inference_epoch']
    n = last['fresh_frames']
    assert first and end > first and n > 1
    fps = (n - 1) / (end - first)
    committed = last['prediction_commits']
    remaining = max(0, 150475 - committed)
    inference_hours = remaining / fps / 3600
    # Planning allowance only; official scoring has not been timed on this GPU.
    scoring_allowance_hours = 6.0
    forecast_hours = inference_hours * 1.15 + scoring_allowance_hours
    rate = grant['actual_hourly_usd']
    accrued = (last['epoch'] - grant['started_epoch']) / 3600 * rate
    spent_before = grant.get('spent_before_usd_upper', 0)
    projected = spent_before + accrued + forecast_hours * rate + .30
    util, vram = [], []
    for row in observations:
        if row['epoch'] < first: continue
        try:
            values = [float(x.strip()) for x in row['nvidia_smi'].split(',')]
            util.append(values[0]);vram.append(values[1])
        except (ValueError, KeyError): pass
    observations_in_window=[o for o in observations if o['epoch']>=first and o.get('persistent_output_allocated_bytes') is not None]
    writing=None
    if len(observations_in_window)>=2:
        a,b=observations_in_window[0],observations_in_window[-1]
        writing={'durable_samples_per_second':(b['prediction_commits']-a['prediction_commits'])/(b['epoch']-a['epoch']),'allocated_bytes_per_second':(b['persistent_output_allocated_bytes']-a['persistent_output_allocated_bytes'])/(b['epoch']-a['epoch'])}
    cash_remaining = forecast_hours * (rate + .015) + .30
    top_up = math.ceil(max(0, cash_remaining * 1.2 + 2 - balance['balance_usd']))
    return {'status':'TEN_MINUTE_PRODUCTION_MEASUREMENT','epoch':last['epoch'],
            'pod_id':grant['pod_id'],'fresh_forward_frames':n,
            'observed_interval_seconds':end-first,'frames_per_second':fps,
            'durable_output_writing_throughput':writing,'durable_readback':last.get('persisted-readback.json'),'committed_samples':committed,'remaining_samples':remaining,
            'gpu_hourly_usd':rate,'account_hourly_usd':balance['account_hourly_usd'],
            'gpu_utilization_mean_percent':sum(util)/len(util) if util else None,
            'gpu_memory_peak_MiB':max(vram) if vram else None,
            'memory_and_disk':{k:last.get(k) for k in ['host_meminfo','cgroup_memory_bytes','cgroup_memory_limit','ephemeral_free_bytes','persistent_output_allocated_bytes','storage_admission']},
            'remaining_inference_hours_at_observed_rate':inference_hours,
            'unmeasured_scoring_allowance_hours':scoring_allowance_hours,
            'planning_remaining_hours_with_15_percent_inference_margin':forecast_hours,
            'projected_total_usd_including_prior_attempts_and_disk_reserve':projected,
            'balance_usd':balance['balance_usd'],'recommended_top_up_usd_with_20_percent_margin_and_2_usd_reserve':top_up,
            'authorized_total_cap_usd':27,'forecast_within_authorized_cap':projected<=27,
            'caveat':'Inference rate measured; scoring allowance and container-disk reserve are estimates. Top-up never raises authorization.'}


def write(attempt):
    from ocamo.online_spatial.ops.funding import read_balance
    rows=[json.loads(s) for s in (attempt/'supervision.jsonl').read_text().splitlines()]
    report=summarize(rows,json.loads((attempt/'bound-grant.json').read_text()),read_balance())
    atomic(attempt/'ten-minute-report.json',report)
    (attempt/'TEN_MINUTE_REPORT.md').write_text(
        '# First ten minutes of formal inference\n\n'+
        f"GPU: {report['pod_id']}; ${report['gpu_hourly_usd']:.2f}/hour.\n\n"+
        f"Observed {report['frames_per_second']:.3f} frames/s; {report['committed_samples']} durable samples. " +
        f"Remaining inference: {report['remaining_inference_hours_at_observed_rate']:.2f} hours at this rate.\n\n"+
        f"Planning remaining time: {report['planning_remaining_hours_with_15_percent_inference_margin']:.2f} hours, including 15% inference margin and six hours of unmeasured scoring allowance. " +
        f"Projected total: ${report['projected_total_usd_including_prior_attempts_and_disk_reserve']:.2f}; recommended top-up: ${report['recommended_top_up_usd_with_20_percent_margin_and_2_usd_reserve']}.\n\n"+
        'Budget remains $27 total. JSON records measured utilization, memory and disk. No unpublished results were pushed.\n')
    return report
