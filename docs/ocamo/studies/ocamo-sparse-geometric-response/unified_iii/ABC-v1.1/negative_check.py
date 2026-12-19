"""Verify the offline B1 negative-control population. No scientific data required."""
from verify11 import verify
from plan11 import SEEDS
a=dict(stage='negative',index='72',key='synthetic')
rows=[dict(method='B1.'+str(s),e=e,j=j) for s in SEEDS for e in range(14) for j in range(40)]
z=dict(stage='negative',part='72',key='synthetic',rows=rows)
assert len(rows)==2800 and verify(z,a)
for bad in (rows[:-1],rows+[rows[0]],rows[:-1]+[dict(rows[-1],method='B2.20261223')]):
 try:verify(z|dict(rows=bad),a)
 except ValueError:continue
 raise AssertionError('negative control identity not enforced')
