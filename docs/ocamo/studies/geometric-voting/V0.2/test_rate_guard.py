"""Synthetic admission and restart tests. No credentials, provider requests or workers."""
import datetime, json, os, subprocess, unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import rate_guard as m
from rate_guard import old, a, p, g, v, digest, enc

T, U, V = list(m.LEGACY)
LIVE = {'v02-s078b00-d28a', 'v02-s079b00-d28a'}
NEW = 'v02-s080b00-d28a'

class Cases(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.swap = lambda *x, **kw: stack.enter_context(patch.object(*x, **kw))
        self.t = 5000
        self.swap(m.time, 'time', side_effect=lambda: self.t)
        self.swap(m.time, 'monotonic', side_effect=lambda: self.t)
        self.store, self.tags, self.log, self.spec, allow = {}, {}, [], {}, {}
        for tag in (T, U, V, NEW):
            k = g.ref(tag)
            self.tags[k+'temporary.grant'] = 'E0'
            for name in ('spec.json', 'source.json.z', 'expected.json', 'temporary.grant'):
                self.store[k+name] = enc(dict(tag=tag))
            self.spec[tag] = digest(self.store[k+'spec.json'])
            self.log.append('CONFIRM_EXISTING_ONLY '+tag)
            if tag == NEW:
                continue
            b = enc(dict(tag=tag, spec=self.spec[tag], clock=1))
            self.store[m.intent(tag, 0)] = b
            allow[tag] = digest(b)
            self.log.append("UNCONFIRMED "+tag+" 1 ['429']")
        self.swap(m, 'LEGACY', allow)
        self.swap(Path, 'read_text', side_effect=lambda: '\n'.join(self.log))
        self.swap(g, 'exists', side_effect=self.store.__contains__)
        self.swap(g, 'get', side_effect=self.get)
        self.swap(g, 'put', side_effect=self.create)
        self.swap(g, 'B', 'offline', create=True)
        self.s = self.swap(g, 's', create=True)
        self.s.head_object.side_effect = lambda Key, **kw: dict(
            ETag=self.tags[Key], LastModified=datetime.datetime.fromtimestamp(0))
        self.s.put_object.side_effect = self.grant
        self.swap(v, 'objects', side_effect=lambda k: [
            dict(Key=x, ETag=self.tags.get(x)) for x in self.store if x.startswith(k)])
        self.swap(a, 'build', side_effect=lambda t: (
            dict(tag=t, spec=self.spec[t]), a.stage(t), b'new', 'offline'))
        self.absent = self.swap(a, 'absent', return_value=dict(control='COMPLETE'))
        self.slots = self.swap(p, 'slots', return_value=(0, LIVE.copy()))
        self.send = self.swap(m, 'dispatch', return_value=('SUBMITTED', 0))
        self.swap(old.Guard, '__init__', return_value=None)
        self.x = self.controller()
        self.obs = {}

    def controller(self):
        x = m.RateGuard()
        x.owner = NS(owned=True, poll=lambda: True)
        x.live = LIVE | {T, U, V}
        x.seen, x.claimed, x.known = LIVE.copy(), x.live.copy(), x.live.copy()
        x.blocks, x.reserving, x.next_scan, x.ext = {}, False, 0, 0
        return x

    def create(self, k, b):
        self.assertNotIn(k, self.store)
        self.store[k] = b

    def get(self, k, sha=None):
        b = self.store[k]
        if sha:
            self.assertEqual(sha, digest(b))
        return b

    def grant(self, Key, Body, IfMatch, **kw):
        self.assertEqual(IfMatch, self.tags[Key])
        self.assertTrue(Key.endswith('/temporary.grant'))
        self.store[Key] = Body
        self.tags[Key] += 'x'

    def poll(self, tag=T, advance=0):
        self.t += advance
        self.x.reconcile_missing(tag, self.obs.setdefault(tag, dict(first=None)), self.t)

    def test_snapshot_is_read_only(self):
        live, queued = sorted(LIVE)
        self.store[g.ref(live)+'heartbeat.json'] = enc(dict(phase='journal', done=1, total=66))
        self.store[g.ref(live)+'journal/example.json'] = b'{}'
        self.store[m.r.ROOT+'checkpoints/000.json'] = b'{}'
        self.swap(g, 'terminal', side_effect={live:'RUNNING', queued:'QUEUED'}.__getitem__)
        got = m.snapshot()
        self.assertEqual((got['running'],got['active'],got['regular_checkpoints']), (1,2,1))
        self.assertEqual(got['batches'][live]['journals'], 1)
        self.assertEqual(got['batches'][T]['provider'], 'NOT_IN_ACTIVE_INVENTORY')
        self.assertFalse(got['scoring'] or got['predictions'])
        g.put.assert_not_called()
        self.s.put_object.assert_not_called()
        self.send.assert_not_called()

    def test_two_real_three_placeholders(self):
        before = self.store.copy()
        with patch.object(old.q.Priority, 'step', side_effect=ValueError('Kaggle status')):
            def tick():
                self.x.cycle([T,U,V], lambda t: self.x.step(t,40500,None))
            with patch.object(m.RateGuard, 'reconcile_missing', old.Guard.reconcile_missing):
                tick()
                self.assertEqual(len(self.x.live), 5)
                self.absent.assert_not_called()
            self.t += 120
            tick()
            self.assertEqual(self.absent.call_count, 3)
            self.t += 119
            tick()
            self.send.assert_not_called()
            self.t += 1
            tick()
            self.assertEqual([c.args[0] for c in self.send.call_args_list], [T,U,V])
            self.assertEqual(self.absent.call_count, 6)
            self.assertFalse(self.x.room())
            self.t += 1500
            self.x = self.controller()
            tick()
            self.assertEqual(self.send.call_count, 3)
        for tag in (T,U,V):
            self.assertEqual(self.store[m.intent(tag,0)], before[m.intent(tag,0)])
            self.assertEqual(v.load(m.outcome(tag,1))['state'], 'SUBMITTED')

    def test_marker_or_message_alone_insufficient(self):
        self.log.remove("UNCONFIRMED "+T+" 1 ['429']")
        self.store[m.intent(U,0)] += b' '
        self.log.append('SUBMITTED '+V)
        self.store[m.intent(NEW,0)] = enc(dict(tag=NEW, spec=self.spec[NEW], clock=1))
        for tag in (T,U,V,NEW):
            self.assertIsNone(m.next_attempt(tag))
        self.log.append("UNCONFIRMED "+T+" 1 ['403']")
        self.assertIsNone(m.next_attempt(T))
        del self.store[m.intent(T,0)]
        self.assertIsNone(m.next_attempt(T))

    def test_inventory_and_pulse(self):
        self.poll()
        self.absent.side_effect = ValueError('absence unconfirmed')
        with self.assertRaisesRegex(ValueError,'absence unconfirmed'):
            self.poll(advance=120)
        self.absent.side_effect = None
        self.poll(advance=120)
        self.store[g.ref(T)+'heartbeat.json'] = b'{}'
        self.poll(advance=120)
        self.send.assert_not_called()
        self.assertNotIn(m.intent(T,1), self.store)

    def test_racing_output(self):
        self.poll()
        self.store[g.ref(T)+'journal.json'] = b'{}'
        with self.assertRaisesRegex(ValueError,'output present'):
            self.poll(advance=120)
        self.send.assert_not_called()

    def test_external_or_active(self):
        for slots in ((1,LIVE), (0,LIVE|{T})):
            self.x.live.add(T)
            self.slots.return_value = slots
            self.poll()
            with self.assertRaisesRegex(ValueError,'CPU slot'):
                self.poll(advance=120)
        self.send.assert_not_called()
        self.s.put_object.assert_not_called()

    def test_one_external_two_vacancies(self):
        self.slots.return_value = (1,LIVE)
        with patch.object(old.q.Priority, 'step', side_effect=ValueError('Kaggle status')):
            for _ in range(2):
                self.x.cycle([T,U,V], lambda tag: self.x.step(tag,40500,None))
                self.t += 120
        self.assertEqual([c.args[0] for c in self.send.call_args_list], [U,V])
        self.assertIn(T, self.x.claimed)
        self.assertNotIn(T, self.x.live)
        self.assertNotIn(m.intent(T,1), self.store)
        self.assertFalse(self.x.room())

    def test_changed_proof_stops(self):
        self.send.return_value = ('HTTP_429',0)
        self.poll()
        self.poll(advance=120)
        self.t += 1800
        key = m.outcome(T,1)
        self.store[key] = enc(dict(v.load(key), intent='unrelated'))
        with self.assertRaisesRegex(ValueError, 'result identity'):
            self.poll()
        self.send.assert_called_once()

    def test_lost_owner(self):
        self.poll()
        self.x.owner.owned = False
        self.poll(advance=120)
        self.send.assert_not_called()
        self.assertNotIn(m.intent(T,1),self.store)

    def test_grant_change_resets_observation(self):
        self.poll()
        self.tags[g.ref(T)+'temporary.grant'] = 'changed'
        self.poll(advance=120)
        self.send.assert_not_called()
        self.poll(advance=120)
        self.send.assert_called_once()

    def test_interrupted_intent(self):
        self.poll()
        self.s.put_object.side_effect = ConnectionError()
        with self.assertRaises(ConnectionError):
            self.poll(advance=120)
        self.assertIn(m.intent(T,1), self.store)
        self.x = self.controller()
        self.poll(advance=10000)
        self.assertIsNone(m.next_attempt(T))
        self.send.assert_not_called()

    def test_unknown_response(self):
        self.send.return_value = ('UNKNOWN',0)
        self.poll()
        self.poll(advance=120)
        self.poll(advance=9999)
        self.assertIsNone(m.next_attempt(T))
        self.send.assert_called_once()

    def test_backoff_restart_and_bound(self):
        self.send.return_value = ('HTTP_429',3000)
        self.poll()
        self.poll(advance=120)
        self.x = self.controller()
        self.assertEqual(self.x.cooldown, self.t+3000)
        self.x.live.remove(V)
        self.assertFalse(self.x.room())
        self.poll(U,2999)
        self.assertEqual(self.absent.call_count,2)
        self.t += 1
        self.assertTrue(self.x.room())
        for delay in (3600,7200):
            self.poll()
            self.poll(advance=120)
            self.assertEqual(self.x.cooldown,self.t+delay)
            self.t += delay
        self.poll()
        with self.assertRaises(v.LocalStop):
            self.poll(advance=120)
        self.assertNotIn(T,self.x.live)
        self.assertEqual(self.send.call_count,3)

    def test_future_first_repair(self):
        self.x.live.remove(V)
        self.x.live.add(NEW)
        self.x.claimed.add(NEW)
        self.send.return_value = ('HTTP_429',0)
        self.poll(NEW)
        self.poll(NEW,120)
        self.assertEqual(self.x.cooldown,self.t+900)
        self.send.return_value = ('SUBMITTED',0)
        self.poll(NEW,900)
        self.poll(NEW,120)
        self.assertEqual(self.send.call_count,2)
        self.assertIsNone(m.next_attempt(NEW))

class Transport(unittest.TestCase):
    def test_proxy_retry(self):
        proxy = type('ProxyConnectionError', (Exception,), {'__module__':'botocore.exceptions'})
        self.assertFalse(m.transient(ValueError('claim changed')))
        self.assertFalse(m.transient(PermissionError('access denied')))
        with patch.object(m.r.f,'transient',m.transient), patch.object(m.time,'sleep') as wait:
            outcomes = iter([proxy(), 'ok'])
            def read():
                outcome = next(outcomes)
                if isinstance(outcome, Exception):
                    raise outcome
                return outcome
            self.assertEqual(m.r.f.retry_reads('offline',read),'ok')
            wait.assert_called_once_with(15)

    def test_child(self):
        from requests.exceptions import HTTPError
        with patch.object(m.runpy,'run_path') as run:
            for code in (403,429,503):
                run.side_effect = HTTPError('429',response=NS(status_code=code,headers={'Retry-After':'3210'}))
                self.assertEqual(m.send_child(),75 if code==429 else 1)
        with patch.object(m.time,'time',return_value=0):
            self.assertEqual(m.retry_seconds('Thu, 01 Jan 1970 01:00:00 GMT'),3600)
            self.assertEqual(m.retry_seconds(None),0)

    def test_exit(self):
        with patch.dict(os.environ,KAGGLE_PYTHON='offline'), patch.object(subprocess,'run') as k:
            for code,text,expected in [(1,b'429','UNKNOWN'),(75,b'HTTP_429 2','HTTP_429'),
                    (75,b'Timeout 429','UNKNOWN'),(0,b'OK','SUBMITTED')]:
                k.return_value = NS(returncode=code,stdout=text)
                self.assertEqual(m.dispatch(T,'')[0],expected)
            k.side_effect = subprocess.TimeoutExpired([],150)
            self.assertEqual(m.dispatch(T,''),('UNKNOWN',0))

if __name__ == '__main__':
    unittest.main()
