"""Pure plan, no file-system discovery or remote calls."""
import hashlib,json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent
UP=BASE.parent
PILOT=BASE/'pilot'
TRACKS=tuple(range(72,84))
CLOCK_TRACKS=(72,83)
ARMS=('all','random','d1','d2','d3','d4','self','cross','current_direct',
      'past_direct','current','past','mean','median','rank','medoid')
COLD=('all','d1','cross','mean')
AXES=('+x','-x','+y','-y','+z','-z')
BUDGET=.174775165
N=40
ANCHOR=19
REG='6ea8cb8933a1ae7985036c8e6bfa8f61c36c856dc9f32d74b783fee9b3c00e31'
SOURCE='9c05a9178e7191be17b9930d6461ead04f24c627'
ENGINE='screen-01'
def sha(b):
    return hashlib.sha256(b).hexdigest()
def insist(x,msg):
    if not x:
        raise ValueError(msg)
def enc(x):
    return json.dumps(x,sort_keys=True,allow_nan=False,separators=(',',':')).encode()
def events(i):
    insist(i in TRACKS,'train-inner only')
    sign=AXES[(i-72)%6]
    return ('original','0.5'+sign,'5'+sign)
def tasks():
    # The two clock blocks are always isolated and have separate input bindings.
    rows=[dict(id=f'clock-{i}',track=i,kind='clock',event='original',arms=list(COLD)) for i in CLOCK_TRACKS]
    for k in range(3):
        for i in TRACKS:
            rows.append(dict(id=f'fixed-{i}-{k}',track=i,kind='fixed',event=events(i)[k],arms=list(ARMS)))
    for r in rows:
        r['frames']=N
        r['anchor']=20 if r['kind']=='fixed' else None
    return rows
def make():
    rows=tasks()
    return dict(name=ENGINE,base=SOURCE,registration=REG,track_frames=len(TRACKS)*N,
        static_states=36*N,arm_frames=36*N*len(ARMS),clock_frames=len(CLOCK_TRACKS)*len(COLD)*N,
        lp_upper=12*(26+4)+36*(6+3),additional_qp_upper=12*(7+4),
        budget_s=BUDGET,worker_cutoff_s=15120,release_by_s=15600,total_s=16200,max_usd=.40,
        test_locked=True,clock_separate=True,task_count=len(rows),tasks=rows)
if __name__=='__main__':
    print(json.dumps(make(),indent=2))
