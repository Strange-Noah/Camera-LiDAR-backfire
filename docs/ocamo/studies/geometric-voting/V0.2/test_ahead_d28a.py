"""No network, no sensors. Check disjoint CPU lookahead and pre-freeze isolation."""
from ahead_d28a import listing,ready,room,p
from prepare_v import CAM
pop={str(i):dict(split='fit' if i<18 else 'extension',frames=40) for i in range(138)}
inputs={s:dict(tasks={}) for s in pop}
for u,(s,c,j,n) in p.matrix(pop).items():inputs[s]['tasks'][u]=CAM.index(c)
routes={'%02d'%(i+1):dict(ids=list(pop)[i::10]) for i in range(10)}
m=dict(order=list(pop)[2:],batch=66)
a,b=p.graph(dict(inputs=inputs,routes=routes),m)
seq=listing(a,b,list(pop))
tags=list(seq)
assert room('job',1,{'job','next'},{'next'})==2 and room('job',0,{},set())==4
for k,t in enumerate(tags):
    for frozen in (True,False):
        claimed=set(tags[k+2:k+5])
        r=list(ready(seq,t+'-r1',claimed,{},frozen))
        assert all(seq[j][0]!='run' for j in r)
        choices=list(ready(seq,t,claimed,a,frozen))
        assert choices==[j for j in tags[k+1:] if j not in claimed and (frozen or seq[j][0]!='score')]
print('SIMULATED ONLY. Disjoint lookahead at 420 owner positions, capacity and scoring isolation OK.')

