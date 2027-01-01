"""Mac d28a controller. Preserve TLS verification and the original bounded retry budget."""
import json, re
from unittest.mock import patch
from botocore import exceptions as transport
import rate_guard as prior
from rate_guard import D, HERE, g, r, enc, digest, ensure

PARENT = '387a9d7449e0899c79529a8d8c0318ac812ea8f0fb444ed8216b89814ad5e88f'
KEY = prior.ROOT + 'transport-v1.json'
previous_transient = prior.transient
previous_register = prior.register

def transient(exc):
    # botocore.SSLError is a botocore ConnectionError, not a built-in one.
    # A retry must still pass normal certificate and hostname verification.
    return isinstance(exc, (transport.ConnectionError, transport.HTTPClientError,
                            transport.IncompleteReadError)) or previous_transient(exc)

def recover_read(fn):
    # Retry a failed, idempotent GET or existence query where it failed.
    # Never wrap submissions, grants or writes in this retry.
    def read(*args, **kwargs):
        for delay in (5, 15):
            try:
                return fn(*args, **kwargs)
            except (transport.ConnectionError, transport.HTTPClientError,
                    transport.IncompleteReadError) as exc:
                print('WAIT_READ', fn.__name__, type(exc).__name__, delay, flush=True)
                prior.time.sleep(delay)
        return fn(*args, **kwargs)
    return read

def code_pin():
    pin = json.loads((D/'transport.code.json').read_bytes())
    ensure(set(pin['files']) == {'transport_guard.py', 'test_transport_guard.py'}
           and re.fullmatch('[0-9a-f]{40}', pin['revision'])
           and all(digest((HERE/k).read_bytes()) == h for k,h in pin['files'].items()),
           'transport pin')
    return pin

def register():
    previous_register()
    g.get(prior.ROOT + 'policy.json', PARENT)
    body = enc(dict(code=code_pin(), parent=PARENT, cap=prior.p.LIMIT,
                    read_delays=[5,15], tls='verified', graph=prior.p.BASE))
    r.ORIGINAL(KEY, body)
    print('TRANSPORT_REGISTERED', digest(body), flush=True)

def main():
    code_pin()
    with patch.object(prior, 'transient', transient), patch.object(prior, 'register', register), \
            patch.object(g, 'get', recover_read(g.get)), patch.object(g, 'exists', recover_read(g.exists)):
        prior.main()

if __name__ == '__main__':
    main()
