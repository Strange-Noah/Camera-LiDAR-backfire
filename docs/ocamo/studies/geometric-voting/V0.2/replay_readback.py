"""Blind replay reader for d28a. The separate consumer reads every original object."""
from cloudio import ensure,progress,digest

def verify(job,reports,read_episode,records,audit):
    checks=job['reverse']
    all_ids=[o['uid'] for o in checks]
    fresh={v['uid']:v for v in reports}
    ensure(job['mode']=='replay' and job['processes']==1 and 'truth' not in job,'blind replay')
    ensure(len(all_ids)==len(set(all_ids))>0 and len(fresh)==len(reports)==len(job['tasks'])
           and set(fresh)=={o['uid'] for o in job['tasks']},'replay coverage')
    ensure(not set(fresh).intersection(job['carried']) and set(fresh)|set(job['carried'])==set(all_ids),'resume coverage')
    reverse={}
    for i,t in enumerate(reversed(checks)):
        u=t['uid'];sha=t['blob'][1]
        if u in fresh:ensure(fresh[u]['sha256']==sha and fresh[u]['states']==job['n']*8,'new replay')
        else:ensure(job['carried'][u]==sha,'carried replay')
        blob=read_episode(t['blob'])
        ensure(digest(blob)==sha and audit(records(blob),job['n'])==8*job['n'],'reverse digest or states')
        del blob
        reverse[u]=sha
        progress(job,'reverse-read',done=i+1,total=len(checks),solved=len(fresh))
    return {u:reverse[u] for u in fresh},reverse
