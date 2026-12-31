"""Logical counts. No measured runtime model or provider commitment."""
from pathlib import Path
import json

def counts(cfg):
    assert cfg['version']=='ABC-v1.1'
    events=len(cfg['events'])
    n=len(cfg['inner'])+len(cfg['validation'])
    physical=n*40
    anchors=n*5
    schedules=anchors*events
    splits=len(cfg['model_seeds'])+3
    q=dict(full_GT=physical*events, centers=anchors*(20+6)+anchors*3+(anchors-n),
           group_cross_self=schedules*splits*2*2,group_GT=schedules*splits*2,
           history_and_current=schedules*5)
    # No wall-clock for Hold. Direct current proxy reused as the compact search control.
    timed=3+len(cfg['model_seeds'])+4+4+6+4
    trajectories=len(cfg['validation'])*(5+(events-1)*3)
    frames=timed*trajectories*40
    return dict(logical_before_disjoint_cache_and_failures=True,
                track_frames=physical,events_per_track=events,static_states=physical*events,
                static_pose_pairs=physical*events*1451,
                lp_terms=q,lp_total=sum(q.values()),extra_qp_relax=anchors*7+anchors*3+anchors-n,
                timed_instances=timed,per_instance_trajectories=trajectories,
                timed_frames=frames,seconds_per_frame_reference=cfg['budget_s'],
                reference_cpu_hours_if_every_frame_took_budget=frames*cfg['budget_s']/3600)

if __name__=='__main__':
    path=Path(__file__).resolve().parents[2]/'unified_iii/ABC-v1.1/config.json'
    import sys
    print(json.dumps(counts(json.loads((Path(sys.argv[1]) if len(sys.argv)>1 else path).read_text())),
                     indent=2,sort_keys=True))
