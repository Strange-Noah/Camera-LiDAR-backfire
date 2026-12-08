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


def reconcile(graph,receipts,verify,active):
    """Distinguish artifact progress from final scientific and delivery states."""
    families={x['id'] for x in graph['task_families']}
    if families!=set(REQUIRED)|POST_FREEZE:
        raise ValueError('Unexpected SGR task family set')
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
            family_state[family]='ACCEPTED'
            accepted[family]=item
        else:
            family_state[family]='WAITING_DEPENDENCY'
    truth=len(accepted)==len(REQUIRED)
    return {'family_state':family_state,'accepted_gate_receipts':accepted,
            'pretest_eligible':truth,'historical_test_locked':True,
            'status':('PROJECT_BLOCKED' if 'PROJECT_BLOCKED' in family_state.values() else
                      'PRETEST_READY' if truth else 'WAITING_DEPENDENCY')}


def instantiate_verified(readback,expected_hash,population):
    """Instantiate only a content-verified freeze with the approved per-family matrix."""
    if sha256(readback)!=expected_hash or readback.get('status')!='SGR_PRETEST_FROZEN':
        raise ValueError('The independently read-back PRETEST_FREEZE is required')
    if set(readback['accepted_gate_receipts'])!=set(REQUIRED) or readback.get('historical_test_used') is not False:
        raise ValueError('The freeze lacks its complete Development evidence')
    if len(population)!=108 or len({tr['track_id'] for tr in population})!=108:
        raise ValueError('Expected the full 108 distinct Historical Test trajectories')
    if any(tr['split']!='Historical Test' or len(tr['frames'])!=40 for tr in population):
        raise ValueError('Invalid Historical Test split or observation population')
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
