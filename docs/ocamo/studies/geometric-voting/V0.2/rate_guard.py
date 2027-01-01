"""d28a Mac overlay. Reconcile a rejected admission without deleting its fence."""
import json, math, os, re, runpy, subprocess, sys, time
from email.utils import parsedate_to_datetime
from pathlib import Path
from unittest.mock import patch

def retry_seconds(value):
    try:
        value = value.strip()
        if re.fullmatch('[0-9]+', value):
            return int(value)
        return max(0, math.ceil(parsedate_to_datetime(value).timestamp() - time.time()))
    except (AttributeError, TypeError, ValueError, OverflowError, OSError):
        return 0

def send_child():
    # Run in the original Kaggle interpreter. Keep all private transport details
    # inside that process. A string containing "429" is never a retry signal.
    from requests.exceptions import HTTPError
    try:
        runpy.run_path(str(Path(__file__).with_name('send_cpu.py')), run_name='__main__')
    except HTTPError as exc:
        if exc.response is None or exc.response.status_code != 429:
            return 1
        print('HTTP_429', retry_seconds(exc.response.headers.get('Retry-After')))
        return 75
    return 0

if __name__ == '__main__' and sys.argv[1:2] == ['--send']:
    if (sys.platform != 'darwin' or os.environ.get('OCAMO_HOST_MODE') != 'approved-mac-d28a'
            or len(sys.argv) != 4 or not re.fullmatch('v02-s[0-9]{3}b[0-9]{2}-d28a', sys.argv[2])
            or sys.argv[3] != '40500'):
        raise SystemExit(1)
    del sys.argv[1]
    raise SystemExit(send_child())

import guard_admission as old
from guard_admission import g, p, r, v, a, D, HERE, digest, enc, ensure

GUARD = 'b913e05a0f82fab1473d5fe29709766d869aa601c34af5669947f993c279b497'
ROOT = a.ROOT + 'rate-v1/'
LEGACY = {
    'v02-s074b00-d28a': 'b92a00af7f376575ce15fbfc8f45b3f7222f72ea5924cea562b65040ab2472d0',
    'v02-s076b00-d28a': 'd99c696bc03193f000156cc9c02d3086b72f6645e1489cd711273e78930142dc',
    'v02-s078b01-d28a': '92541a12a69223a65371ad5a94b96a890b5444861f6953b3b63ae5bf516d13e8',
}
BACKOFF = (900, 1800, 3600, 7200)
PREVIOUS = old.register
ORIGINAL_TRANSIENT = r.f.transient

def transient(exc):
    # botocore uses a separate exception when its HTTP proxy disconnects.
    if type(exc).__module__ == 'botocore.exceptions' and type(exc).__name__ == 'ProxyConnectionError':
        return True
    return ORIGINAL_TRANSIENT(exc)

def policy():
    pin = json.loads((D / 'rate.code.json').read_bytes())
    ensure(set(pin['files']) == {'rate_guard.py', 'test_rate_guard.py'} and
           re.fullmatch('[0-9a-f]{40}', pin['revision']) and
           all(digest((HERE / n).read_bytes()) == h for n, h in pin['files'].items()), 'rate pin')
    ensure(p.LIMIT == 5 and v.load(a.ROOT + 'guard.json', GUARD)['code'] == old.code_pin(), 'guard lineage')
    a.source()
    return enc(dict(parent=GUARD, code=pin, legacy=LEGACY, cooldown=BACKOFF, cap=p.LIMIT))

def register():
    PREVIOUS()
    r.ORIGINAL(ROOT + 'policy.json', policy())

def intent(tag, n):
    return a.ROOT + tag + '-once.json' if n == 0 else ROOT + tag + '/try-%d.json' % n

def outcome(tag, n):
    return ROOT + tag + '/result-%d.json' % n

def next_attempt(tag):
    lines = (D / 'critical.log').read_text().splitlines()
    if 'CONFIRM_EXISTING_ONLY ' + tag not in lines or 'SUBMITTED ' + tag in lines:
        return None
    logged = [s for s in lines if s.startswith('UNCONFIRMED ' + tag + ' ')]
    if logged and tag not in LEGACY:
        return None
    spec = digest(g.get(g.ref(tag) + 'spec.json'))
    parent = None
    for n in range(len(BACKOFF)):
        key = intent(tag, n)
        if not g.exists(key):
            if g.exists(outcome(tag, n)) or (n == 0 and tag in LEGACY):
                return None
            return n, parent, spec
        raw = g.get(key)
        row = json.loads(raw)
        ensure(row['tag'] == tag and row['spec'] == spec, 'admission identity')
        if n == 0 and tag in LEGACY:
            if (digest(raw) != LEGACY[tag] or logged != ["UNCONFIRMED " + tag + " 1 ['429']"]
                    or g.exists(outcome(tag, n)) or time.time() < row['clock'] + BACKOFF[0]):
                return None
        else:
            if row.get('protocol') != ROOT or row.get('previous') != parent or row.get('attempt') != n:
                return None
            if not g.exists(outcome(tag, n)):
                return None
            result = v.load(outcome(tag, n))
            ensure(result['intent'] == digest(raw), 'admission result identity')
            if result['state'] != 'HTTP_429' or time.time() < result['until']:
                return None
        parent = digest(raw)
    return len(BACKOFF), parent, spec

def dispatch(tag, boot):
    cmd = [os.environ['KAGGLE_PYTHON'], str(HERE / 'rate_guard.py'), '--send', tag, '40500']
    try:
        result = subprocess.run(cmd, input=boot.encode(), capture_output=True, timeout=150)
    except (OSError, subprocess.TimeoutExpired):
        return 'UNKNOWN', 0
    if result.returncode == 0:
        return 'SUBMITTED', 0
    matched = re.fullmatch(rb'HTTP_429 ([0-9]{1,12})', result.stdout.strip())
    if result.returncode == 75 and matched:
        return 'HTTP_429', int(matched[1])
    return 'UNKNOWN', 0

class RateGuard(old.Guard):
    cooldown = 0

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        for obj in v.objects(ROOT):
            if '/result-' in obj['Key']:
                result = v.load(obj['Key'])
                if result['state'] == 'HTTP_429':
                    self.cooldown = max(self.cooldown, result['until'])

    def room(self):
        return time.time() >= self.cooldown and super().room()

    def reconcile_missing(self, tag, obs, now):
        first, obs['first'] = obs['first'], None
        if not self.owner.owned or time.time() < self.cooldown or g.exists(g.ref(tag) + 'heartbeat.json'):
            return
        etag = a.stage(tag)
        grant = g.ref(tag) + 'temporary.grant'
        head = g.s.head_object(Bucket=g.B, Key=grant)
        if head['ETag'] != etag or time.time() - head['LastModified'].timestamp() < 300:
            return
        attempt = next_attempt(tag)
        if attempt is None:
            return
        if first is None or obs.get('binding') != (attempt, etag):
            a.absent(tag)
            obs['first'] = time.monotonic()
            obs['binding'] = (attempt, etag)
            obs['after'] = obs['first'] + 120
            return
        if now - first < 120:
            obs['first'] = first
            return
        n, parent, spec = attempt
        summary, current, payload, boot = a.build(tag)
        ensure(current == etag and spec == summary['spec'] and tag == summary['tag'], 'claim changed')
        inventory = a.absent(tag)
        ext, active = p.slots()
        ensure(active <= self.claimed, 'unregistered active session')
        ensure(tag in self.live and self.owner.owned, 'unreserved admission')
        ensure(tag not in active, 'CPU slot')
        ensure(etag == a.stage(tag) and attempt == next_attempt(tag), 'claim changed')
        full = len((self.live | active) - {tag}) + ext >= p.LIMIT
        # With an external session, counting all three proven rejections as
        # active here would block every repair. Release just this reservation
        # after two negatives. Keep the claim and every durable fence.
        if n > 0 and (full or n == len(BACKOFF)):
            self.live.discard(tag)
            self.seen.discard(tag)
            self.next_scan = 0
        if n == len(BACKOFF):
            raise v.LocalStop('429 retry budget exhausted')
        ensure(not full, 'CPU slot')
        body = enc(dict(summary, protocol=ROOT, previous=parent, attempt=n, clock=time.time(),
                        external=ext, active=sorted(active), inventory=inventory))
        g.put(intent(tag, n), body)
        ensure(etag == a.stage(tag), 'claim changed')
        g.s.put_object(Bucket=g.B, Key=grant, Body=payload, IfMatch=etag)
        ensure(g.get(grant, digest(payload)) == payload, 'grant reread')
        a.stage(tag)
        state, delay = dispatch(tag, boot)
        clock = time.time()
        until = clock + max(delay, BACKOFF[n]) if state == 'HTTP_429' else 0
        self.cooldown = max(self.cooldown, until)
        self.next_scan = 0
        g.put(outcome(tag, n), enc(dict(intent=digest(body), state=state, clock=clock, until=until)))
        print('ADMISSION_RESULT', tag, n, state, int(until), flush=True)

def snapshot():
    """One read-only observation, including before a controller handover."""
    ext, active = p.slots()
    counts = {}
    for tag in sorted(active | LEGACY.keys()):
        ensure(re.fullmatch('v02-[a-z0-9-]+-d28a(?:-[a-z0-9-]+)?', tag), 'unexpected tag')
        prefix = g.ref(tag)
        keys = {k['Key'][len(prefix):] for k in v.objects(prefix)}
        pulse = v.load(prefix + 'heartbeat.json') if 'heartbeat.json' in keys else {}
        state = g.terminal(tag) if tag in active else 'NOT_IN_ACTIVE_INVENTORY'
        counts[tag] = dict(provider=state, phase=pulse.get('phase'), clock=pulse.get('clock'),
            done=pulse.get('done'), total=pulse.get('total'),
            journals=sum(k.startswith('journal/') and k.endswith('.json') for k in keys),
            receipt='receipt.json' in keys, accepted='accepted.json' in keys)
    prefix = r.ROOT + 'checkpoints/'
    checkpoints = sum(bool(re.fullmatch('[0-9]{3}[.]json', k['Key'][len(prefix):]))
                      for k in v.objects(prefix))
    return dict(clock=time.time(), external=ext, active=len(active),
                running=sum(row['provider']=='RUNNING' for row in counts.values()),
                regular_checkpoints=checkpoints, predictions=g.exists(r.ROOT+'predictions.json'),
                scoring=g.exists(r.ROOT+'scoring.json'), batches=counts)

def startup():
    g.connect()
    record = policy()
    if g.exists(ROOT + 'policy.json'):
        ensure(g.get(ROOT + 'policy.json') == record, 'rate policy drift')
    return record

def main():
    with patch.object(r.f, 'transient', transient):
        run()

def run():
    ensure(sys.platform == 'darwin' and Path.cwd() == D and
           os.environ.get('OCAMO_HOST_MODE') == 'approved-mac-d28a', 'approved host')
    r.check_files()
    if sys.argv[1:] in ([], ['--status']):
        g.connect()
        print(json.dumps(snapshot(), sort_keys=True), flush=True)
        return
    record = r.f.retry_reads('rate preflight', startup)
    if len(sys.argv) == 3 and sys.argv[1] == '--takeover':
        old.wait_for_yield(int(sys.argv[2]))
        del sys.argv[1:]
    elif sys.argv[1:] == ['--resume']:
        del sys.argv[1:]
    ensure(len(sys.argv) == 1 and r.f.retry_reads('rate handoff', policy) == record, 'handoff drift')
    with patch.object(old, 'Guard', RateGuard), patch.object(old, 'register', register):
        old.main()

if __name__ == '__main__':
    main()
