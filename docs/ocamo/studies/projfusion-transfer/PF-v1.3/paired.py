"""Offline summaries for a single cohort/arm. Keep all denominator checks outside the model."""
from collections import defaultdict
from layout import CAM
from stability import summarize
import numpy as np

def compare_views(rows,expected):
    """rows after scoring: (scene,log,condition,donor,camera,e0,eT,stable).
    expected is the admitted iterable (scene,condition,donor,camera), matched panel only.
    """
    expected=list(expected)
    want=set(expected)
    if len(want)!=len(expected):raise ValueError('duplicate plan')
    parts=defaultdict(dict)
    logs={}
    for s,l,k,d,c,e0,eT,stable in rows:
        item=s,k,d,c
        if item not in want or c not in CAM or not np.isfinite([e0,eT]).all():
            raise ValueError('extra, duplicate or invalid record')
        want.remove(item)
        if logs.setdefault(s,l)!=l:raise ValueError('inconsistent log')
        parts[s,k,d][c]=(e0,eT,float(stable))
    if want:raise ValueError('incomplete panel: report missing data bounds before inference')
    differences=defaultdict(list)
    for (s,k,d),cameras in parts.items():
        if set(cameras)!=set(CAM):raise ValueError('six cameras required')
        ini,terminal,stable=np.array([cameras[c] for c in CAM]).T
        if np.ptp(ini)>1e-5:raise ValueError('unequal rotation magnitude')
        if k=='clean' or ini[0]<=1:continue
        for metric,vals in [('degrees',terminal),('stable_rate',stable)]:
            diffs=vals[1:]-vals[0]
            for label,x in zip((*CAM[1:],'five_mean'),[*diffs,np.mean(diffs)]):
                differences[metric,label].append((s,logs[s],k,float(x)))
    return {metric+'_'+name:summarize(data) for (metric,name),data in differences.items()}
