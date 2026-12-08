"""Deterministic SGR admission checks. No Historical Test access on failed gates."""
from collections import Counter
import hashlib
import json

REQUIRED={
 'e1.response':'SCIENTIFIC_ACCEPTED',
 'e2.train-scales':'TRAIN_ONLY_ACCEPTED',
 'e2.selection':'SCIENTIFIC_ACCEPTED',
 'e3.full-parity':'RECONSTRUCTED_F4_NUMERICAL_ORACLE',
 'e3.local-independent':'SCIENTIFIC_ACCEPTED',
 'e3.local-f4':'SCIENTIFIC_ACCEPTED',
 'e3.bank':'SCIENTIFIC_ACCEPTED',
 'e3.bank-f4':'SCIENTIFIC_ACCEPTED',
 'e3.cumulative':'SCIENTIFIC_ACCEPTED',
 'e3.online':'SCIENTIFIC_ACCEPTED',
 'e4.benchmark':'SCIENTIFIC_ACCEPTED',
 'validation.selection':'VALIDATION_SELECTION_FROZEN',
}
POST_FREEZE={'sgr.pretest-freeze','sgr.historical-test','sgr.attribution'}


def sha256(document):
    return hashlib.sha256((json.dumps(document,sort_keys=True,allow_nan=False,
                                     separators=(',',':'))+'\n').encode()).hexdigest()


COORDINATE_KEYS=frozenset(('family','split','scene','track','frame','selector','retention_ratio',
    'oracle_formulation','delta_deg','candidate_bank','optimizer','resource_condition','timing_mode',
    'seed','phase','reference','scope','prefix','pose','condition','pipeline','descriptor','method',
    'comparison','control','tolerance','variant','evaluation'))
OUTCOMES={'ACCEPTED','INFEASIBLE_ACCEPTED','NONRECOVERY_ACCEPTED','NEGATIVE_ACCEPTED'}
NONSTANDARD=OUTCOMES-{'ACCEPTED'}


def index_matrix(conditions, *, family=None):
    if not isinstance(conditions,list) or not conditions:
        raise ValueError('Expected a nonempty concrete condition ledger')
    registry={}
    for row in conditions:
        coords=row['coordinates']
        if (not isinstance(coords,dict) or set(coords)-COORDINATE_KEYS
                or not isinstance(coords.get('family'),str)
                or family is not None and coords['family']!=family):
            raise ValueError('Invalid experiment coordinates')
        if (not isinstance(row.get('input_sha256'),str) or len(row['input_sha256'])!=64
                or not isinstance(row.get('adapter_sha256'),str) or len(row['adapter_sha256'])!=64):
            raise ValueError('Every condition requires pinned inputs and adapter')
        key=sha256(coords)
        if row['condition_id']!=key or key in registry:
            raise ValueError('Duplicated or incorrectly identified condition')
        registry[key]=row
    return registry


def verify_exact_coverage(expected, observed, verify):
    """Check the independently committed denominator and each result's provenance."""
    planned=index_matrix(expected)
    accepted={}
    for row in observed:
        result=verify(row['artifact'])
        key=row['condition_id']
        if key in accepted or key not in planned:
            raise ValueError('Duplicate or unauthorized execution condition')
        job=planned[key]
        if (result['condition_id']!=key or result['coordinates']!=job['coordinates']
                or result['input_sha256']!=job['input_sha256']
                or result['adapter_sha256']!=job['adapter_sha256']):
            raise ValueError('Accepted artifact does not match the frozen execution condition')
        outcome=result['status']
        if outcome not in OUTCOMES:
            raise ValueError('Unaccepted or incomplete scientific execution condition')
        if outcome in NONSTANDARD:
            evidence=verify(result['independent_outcome_evidence'])
            if evidence['condition_id']!=key or evidence['outcome']!=outcome:
                raise ValueError('Missing matched acceptance evidence for exceptional outcome')
        accepted[key]=row['artifact']
    if set(planned)!=set(accepted):
        raise ValueError(f'Missing {len(planned.keys()-accepted.keys())} frozen conditions')
    return accepted


def scoped_coverage(graph, verify, plan_reference):
    """Load the immutable, reviewed explicit matrix. An incomplete DAG may not supply it."""
    digest=graph['configuration'].get('approved_development_condition_plan_sha256')
    if not digest or not plan_reference or digest!=plan_reference.get('sha256'):
        raise ValueError('No immutable approved Development condition plan')
    plan=verify(plan_reference)
    if (plan['protocol_sha256']!=graph['configuration']['protocol_sha256']
            or plan['status']!='DECLARED_CONDITION_MATRIX_FROZEN'
            or set(plan['families'])!=set(REQUIRED)):
        raise ValueError('Condition plan is incomplete or belongs to a different protocol')
    supplements=graph['configuration'].get('supplement_protocols',{})
    if plan.get('supplement_protocols',{})!=supplements:
        raise ValueError('Development plan omits an applicable frozen supplement')
    if 'E3-T' in supplements:
        needs={'e3.local-independent','e3.bank','e3.cumulative','e3.online','e4.benchmark'}
        for family in needs:
            if not any(row.get('coordinates',{}).get('scope')=='E3-T'
                       for row in plan['families'][family]):
                raise ValueError('Expected roster omits the E3-T conditions of '+family)
        from e3_t_condition_roster import required_dynamic_core, verify_static_denominator
        roster=plan.get('validation_track_ids')
        selectors=plan.get('e3_t_observable_selectors')
        if not roster or not selectors:
            raise ValueError('E3-T requires the Validation roster and frozen T7 selector identities')
        verify_static_denominator(
            (row['coordinates'] for family in ('e3.local-independent','e3.bank') for row in plan['families'][family]),
            'Validation',roster,selectors)
        for family in ('e3.cumulative', 'e3.online', 'e4.benchmark'):
            declared=[row['coordinates'] for row in plan['families'][family]
                      if row['coordinates'].get('scope')=='E3-T']
            expected=[cell for cell in required_dynamic_core('Validation',roster,selectors)
                      if cell['family']==family]
            projections={tuple(sorted(cell)) for cell in expected}
            declared_keys={tuple((key,cell[key]) for key in fields)
                           for cell in declared for fields in projections if set(fields)<=cell.keys()}
            missing=sum(tuple(sorted(cell.items())) not in declared_keys for cell in expected)
            if missing:
                raise ValueError(f'E3-T {family} omits {missing} mandatory dynamic cells')
    for family,conditions in plan['families'].items():
        index_matrix(conditions,family=family)
    return plan


def reconcile(graph,receipts,verify,active,plan_reference=None):
    """Distinguish artifact progress from final scientific and delivery states."""
    families={x['id'] for x in graph['task_families']}
    if families!=set(REQUIRED)|POST_FREEZE:
        raise ValueError('Unexpected SGR task family set')
    plan=scoped_coverage(graph,verify,plan_reference) if plan_reference else None
    family_state={}
    accepted={}
    for family,required in REQUIRED.items():
        item=receipts.get(family)
        if item is None:
            family_state[family]='RUNNING' if family in active else 'WAITING_DEPENDENCY'
            continue
        readback=verify(item)
        if readback['status']=='PROJECT_BLOCKED':
            family_state[family]='PROJECT_BLOCKED'
        elif (readback['status']==required and readback.get('historical_test_used') is False
              and readback['family']==family and readback['protocol_sha256']==graph['configuration']['protocol_sha256']):
            if plan is None or readback.get('expected_conditions_sha256')!=sha256(plan['families'][family]):
                family_state[family]='COMPONENT_ACCEPTED_MATRIX_PENDING'
                continue
            try:
                verify_exact_coverage(plan['families'][family],readback.get('condition_results',[]),verify)
            except (KeyError,ValueError):
                family_state[family]='WAITING_CONDITION_ACCEPTANCE'
                continue
            family_state[family]='ACCEPTED'
            accepted[family]=item
        else:
            family_state[family]='WAITING_DEPENDENCY'
    truth=len(accepted)==len(REQUIRED)
    return {'family_state':family_state,'accepted_gate_receipts':accepted,
            'pretest_eligible':truth,'historical_test_locked':True,
            'status':('PROJECT_BLOCKED' if 'PROJECT_BLOCKED' in family_state.values() else
                      'PRETEST_READY' if truth else 'WAITING_DEPENDENCY')}


def instantiate_verified(readback,expected_hash,population,*,expected_conditions_sha256):
    """Instantiate only a content-verified freeze with the approved per-family matrix."""
    if sha256(readback)!=expected_hash or readback.get('status')!='SGR_PRETEST_FROZEN':
        raise ValueError('The independently read-back PRETEST_FREEZE is required')
    if set(readback['accepted_gate_receipts'])!=set(REQUIRED) or readback.get('historical_test_used') is not False:
        raise ValueError('The freeze lacks its complete Development evidence')
    if len(population)!=108 or len({tr['track_id'] for tr in population})!=108:
        raise ValueError('Expected the full 108 distinct Historical Test trajectories')
    if any(tr['split']!='Historical Test' or len(tr['frames'])!=40 for tr in population):
        raise ValueError('Invalid Historical Test split or observation population')
    if (readback.get('formal_conditions_sha256')!=expected_conditions_sha256
            or sha256(readback['frozen_conditions'])!=expected_conditions_sha256):
        raise ValueError('Formal conditions differ from the separately frozen matrix')
    if any(tuple(tr['bank_frames'])!=(0,9,19,29,39) for tr in population):
        raise ValueError('Incomplete formal shared and extension Bank frame population')
    families=Counter(condition['family'] for condition in readback['frozen_conditions'])
    needed={'e1.response','e2.selection','e3.local-independent','e3.local-f4',
            'e3.bank','e3.bank-f4','e3.cumulative','e3.online','e4.benchmark'}
    if families.keys()!=needed:
        raise ValueError('The phase-specific frozen condition matrix is incomplete')
    result=[]
    for tr in population:
        for condition in readback['frozen_conditions']:
            identity=sha256({'test_track':tr['track_id'],'condition':condition,'pretest_sha256':expected_hash})
            result.append({'id':identity,'track':tr['track_id'],'family':condition['family'],
                           'coordinates':condition,'input_identity':tr['artifact_manifest_sha256'],
                           'pretest_sha256':expected_hash,'status':'PENDING'})
    if len({job['id'] for job in result})!=len(result):
        raise ValueError('Duplicated condition identities')
    return result
