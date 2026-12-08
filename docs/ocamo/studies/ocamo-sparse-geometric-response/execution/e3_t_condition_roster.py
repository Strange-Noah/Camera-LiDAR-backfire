"""Immutable-roster expansion for the E3-T static denominator."""
from itertools import product

RETENTIONS=(.01,.05,.10,.20,.50,1.)
SORTS=('T1','T2','T3','T4','T5',*(f'T6-{seed}' for seed in range(20261130,20261135)))
BANK_FRAMES=(0,9,19,29,39)


def expected_static(split,ordered_tracks,observable_selectors=()):
    counts={'Validation':24,'Historical Test':108}
    if split not in counts or len(set(ordered_tracks))!=counts[split] or len(ordered_tracks)!=counts[split]:
        raise ValueError('Frozen trajectory population does not match this split')
    # Legal T7 identities are admitted only by the independent Validation freeze.
    selectors=(*SORTS,*(f'T7-{name}' for name in observable_selectors))
    if split=='Historical Test' and not observable_selectors:
        raise ValueError('T7 requires the complete approved selector inventory')
    for family,phase,frames in (('e3.local-independent','local',range(40)),('e3.bank','bank',BANK_FRAMES)):
        for track,frame,selector,rho in product(ordered_tracks,frames,selectors,RETENTIONS):
            yield {'scope':'E3-T','family':family,'split':split,'track':track,'frame':frame,
                   'selector':selector,'retention_ratio':rho,'phase':phase}


def verify_static_denominator(plan_coordinates,split,ordered_tracks,observable_selectors=()):
    keys=('family','track','frame','selector','retention_ratio','phase')
    expected={tuple(x[k] for k in keys) for x in expected_static(split,ordered_tracks,observable_selectors)}
    found={tuple(x[k] for k in keys) for x in plan_coordinates
           if x.get('scope')=='E3-T' and x.get('split')==split and x.get('phase') in ('local','bank')}
    if found!=expected:
        raise ValueError(f'E3-T static roster has {len(expected-found)} missing or {len(found-expected)} unexpected cells')
