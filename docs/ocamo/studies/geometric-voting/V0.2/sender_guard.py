"""d28a admission overlay: parse the pinned sender's final control line.
Two reviewed, unresolved attempts may re-enter the ordinary dual inventory gate.
"""
import json, os, re, subprocess, time
from unittest.mock import patch
import transport_guard as transport
from transport_guard import prior as rate
from rate_guard import D, HERE, g, p, r, v, enc, digest, ensure

PARENT = '2f656796540823e876afc0dfc30b45f9627c3d83b0345885c4a02be78a9f8562'
KEY = rate.ROOT + 'sender-v2.json'
REVIEWED = {
    'v02-s085b01-d28a': '2c7cd23972746eefa1ae77f4e34d35cbf1892a6b4b9f3d2590edc0ebdd255f11',
    'v02-s088b01-d28a': 'aa1433ed8f9f60f5c307f9e63d411051160737c6ae68ddef53c676672eabde9e',
}
ordinary = rate.next_attempt
register_transport = transport.register

def decode(result):
    if result.returncode == 0:
        return 'SUBMITTED', 0
    # The Kaggle SDK can print a version warning on import. The pinned sender
    # exits 75 only after a typed HTTPError with response.status_code == 429.
    if result.returncode == 75:
        lines = [s.strip() for s in result.stdout.splitlines() if s.strip()]
        if lines and sum(s.startswith(b'HTTP_429') for s in lines) == 1:
            marker = re.fullmatch(rb'HTTP_429 ([0-9]{1,12})', lines[-1])
            if marker:
                return 'HTTP_429', int(marker[1])
    return 'UNKNOWN', 0

def dispatch(tag, boot):
    cmd = [os.environ['KAGGLE_PYTHON'], str(HERE / 'rate_guard.py'), '--send', tag, '40500']
    try:
        result = subprocess.run(cmd, input=boot.encode(), capture_output=True, timeout=150)
    except (OSError, subprocess.TimeoutExpired):
        return 'UNKNOWN', 0
    state, seconds = decode(result)
    if state == 'UNKNOWN':
        print('UNRESOLVED_SEND', tag, result.returncode, flush=True)
    return state, seconds

def reviewed_next(tag):
    if tag not in REVIEWED:
        return ordinary(tag)
    lines = (D / 'critical.log').read_text().splitlines()
    if (lines.count('CONFIRM_EXISTING_ONLY ' + tag) != 1 or 'SUBMITTED ' + tag in lines
            or any(line.startswith('UNCONFIRMED ' + tag + ' ') for line in lines)):
        return None
    spec = digest(g.get(g.ref(tag) + 'spec.json'))
    parent = None
    for n in range(len(rate.BACKOFF)):
        key, out = rate.intent(tag,n), rate.outcome(tag,n)
        if not g.exists(key):
            if n == 0 or g.exists(out):
                return None
            return n, parent, spec
        if not g.exists(out):
            return None
        result = v.load(out, REVIEWED[tag] if n == 0 else None)
        row = v.load(key, result['intent'])
        ensure(row['tag'] == tag and row['spec'] == spec and
               row['previous'] == parent and row['protocol'] == rate.ROOT and
               row['attempt'] == n and result['intent'] == digest(enc(row)), 'review binding')
        if n == 0:
            if result['state'] != 'UNKNOWN' or time.time() < result['clock'] + rate.BACKOFF[0]:
                return None
        elif result['state'] != 'HTTP_429' or time.time() < result['until']:
            return None
        parent = result['intent']
    return len(rate.BACKOFF), parent, spec

def record():
    pin = json.loads((D/'sender.code.json').read_bytes())
    ensure(set(pin['files']) == {'sender_guard.py', 'test_sender_guard.py'} and
           re.fullmatch('[0-9a-f]{40}', pin['revision']) and
           all(digest((HERE/k).read_bytes()) == h for k,h in pin['files'].items()),
           'sender pin')
    transport.code_pin()
    g.get(transport.KEY, PARENT)
    ensure(p.LIMIT == 5, 'CPU limit')
    return enc(dict(previous=PARENT, code=pin, cap=5, reviewed=REVIEWED,
                    gate='unchanged staged grant and two fresh negative inventories'))

def register():
    register_transport()
    body = record()
    r.ORIGINAL(KEY, body)
    print('SENDER_REGISTERED', digest(body), flush=True)

def main():
    import sys
    from pathlib import Path
    ensure(sys.platform=='darwin' and Path.cwd()==D and
           os.environ.get('OCAMO_HOST_MODE')=='approved-mac-d28a', 'approved host')
    r.check_files()
    g.connect()
    with patch.object(r.f, 'transient', transport.transient):
        body = r.f.retry_reads('sender pin', record)
        if g.exists(KEY):
            ensure(g.get(KEY) == body, 'sender drift')
    with patch.object(transport, 'register', register), patch.object(rate, 'next_attempt', reviewed_next), \
            patch.object(rate, 'dispatch', dispatch):
        transport.main()

if __name__ == '__main__':
    main()
