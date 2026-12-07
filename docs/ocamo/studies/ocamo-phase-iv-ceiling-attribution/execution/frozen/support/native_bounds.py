"""Canonical scoring coordinates for the frozen symmetric rotvec cube."""
from math import isfinite, ulp

def canonicalize(theta, limit):
    values=tuple(float(x) for x in theta)
    if len(values)!=3 or not all(isfinite(x) for x in values):
        raise ValueError('expected three finite native rotvec coordinates')
    excess=max(0., max(map(abs,values))-limit)
    if excess>8*ulp(limit):
        raise ValueError(f'native rotvec exceeds frozen cube by {excess:.17g} rad: {values!r}')
    if excess:
        values=tuple(min(limit,max(-limit,x)) for x in values)
    return values,excess
