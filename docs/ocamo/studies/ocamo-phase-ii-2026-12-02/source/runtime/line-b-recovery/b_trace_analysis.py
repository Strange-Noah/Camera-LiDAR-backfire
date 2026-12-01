"""Read existing replay traces and attribute the realized current/prefix workload."""
from collections import defaultdict
from pathlib import Path
from time import time
import json,sys
import numpy as np

from phase_ii.common import atomic_json,population
from fair_curves import case,horizon

def run(root,previous,anchor):
    arms=[(anchor,'line-b-physical','Original'),(anchor,'line-b-physical','Powell'),
          *[(previous,'line-b-physical',a) for a in ('TimeAdaptiveSGD','CurrentRepeated','Cumulative')],
          *[(previous,'line-b-fair',f'{scope}--{method}') for scope in ('current','prefix')
                                                   for method in ('Schaul','BOBYQA','AnalyticalTrust')]]
    cohorts=population('train')+population('validation')
    def metrics(values):
        if not values:return None
        return dict(mean=float(np.mean(values)),p10_p50_p90=np.quantile(values,[.1,.5,.9]).tolist())
    def diagnostics(row):
        trace=row['trace']
        gate=[x.get('accepted_physical_observations') for x in trace if 'accepted_physical_observations' in x]
        if any(a>b for a,b in zip(gate,gate[1:])) or any(x.get('accepted_physical_observations',0)>x['observation'] for x in trace):
            raise ValueError('tracker observations changed illegally')
        for x in trace:
            if 'support_observations' in x:
                if len(set(x['support_observations']))!=len(x['support_observations']) or max(x['support_observations'])>x['observation']:
                    raise ValueError('noncausal or duplicate physical support')
        sums={}
        for lo,hi in ((1,10),(11,20),(21,30),(31,40)):
            samples=trace[lo-1:hi]
            sums[f'{lo}-{hi}']=dict(
                logical_frame_calls=sum(x['logical_FEU'] for x in samples),
                completed_objectives=sum(x.get('objectives',0) for x in samples),
                frame_bounds=sum(x.get('frame_bounds',0) for x in samples),
                derivative_frames=sum(x.get('derivative_frames',0) for x in samples),
                slot_overruns=sum(x['slot_overrun'] for x in samples),
                slot_boundaries=sum(x['quota_boundary'] for x in samples),
                next_arrival_misses=sum(x['deadline_miss'] for x in samples),
                worker_cpu_seconds=sum(x['worker_cpu_seconds'] for x in samples),
                slot_seconds=sum(x['slot_allowance'] for x in samples),
                realized_worker_seconds=sum(x['finish_time']-x['start_time'] for x in samples),
                support_median=float(np.median([len(x.get('support_observations',[])) for x in samples])),
                fresh_outputs=sum(x['fresh_output'] for x in samples),
                additional_intra_slot_steps=sum(x.get('intra_frame_steps',0) for x in samples))
        return dict(by_observation_ranges=sums, accepted_tracker_observations=gate[-1] if gate else None,
          physical_measurement='observation-numbered real wall replay', curve_C=row['so3_error'],
          final_so3=row['final_so3_error'],accepted=row['stable_calibration']['0.5'],
          curve_A_B_G='requires exact same-track and same-prefix reference join')
    summarized={}
    for split in ('train','validation'):
        for folder,source,arm in arms:
            records=[]
            for i,t in enumerate(cohorts):
                if t.partition!=split:continue
                saved=case(folder,i,t,arm,.5,source)
                if saved is None:continue
                records.append(dict(index=i,scene=t.scene,camera=t.camera,**diagnostics(saved)))
            bands={band:{k:metrics([r['by_observation_ranges'][band][k] for r in records])
                          for k in records[0]['by_observation_ranges'][band]}
                   for band in records[0]['by_observation_ranges']} if records else {}
            summarized[split+'/'+arm]=dict(population=len(records),bands=bands,records=records,
               source=folder.name,source_namespace=source)
    atomic_json(root/'B2_CUMULATIVE_WORK_DIAGNOSTICS.json',dict(groups=summarized,
      scope='exact archived trajectory receipts, privileged fixed Oracle objective; no replay'))
