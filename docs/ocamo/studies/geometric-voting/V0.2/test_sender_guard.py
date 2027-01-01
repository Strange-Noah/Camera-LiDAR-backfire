"""Synthetic tests for the d28a sender overlay. Never invoke a provider."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import sender_guard as sg
import test_rate_guard as prior
from sender_guard import rate as m
from rate_guard import g, enc, digest

class Sender(unittest.TestCase):
    def test_warning(self):
        for prefix in (b'',b'Warning: version info\n',b'warning\r\n\n'):
            self.assertEqual(sg.decode(SimpleNamespace(returncode=75,
                stdout=prefix+b'HTTP_429 300\n')),('HTTP_429',300))
        for code,data in [(1,b'HTTP_429 15'),(75,b'warning 429'),(75,b'HTTP_429 10\nHTTP_429 5'),
                          (75,b'HTTP_429 10\nextra'),(75,b'HTTP_429 -1'),(75,b'')]:
            self.assertEqual(sg.decode(SimpleNamespace(returncode=code,stdout=data)),('UNKNOWN',0))
        self.assertEqual(sg.decode(SimpleNamespace(returncode=0,stdout=b'warning 429')),('SUBMITTED',0))

class Review(unittest.TestCase):
    def setUp(self):
        b=self.fx=prior.Cases()
        b.setUp()
        self.addCleanup(b.doCleanups)
        t=self.tag=prior.NEW
        b.x.live.remove(prior.V)
        b.x.live.add(t)
        b.x.claimed.add(t)
        b.send.return_value=('UNKNOWN',0)
        b.poll(t)
        b.poll(t,120)
        self.assertEqual(b.send.call_count,1)
        self.assertIsNone(m.next_attempt(t))
        self.key=m.outcome(t,0)
        self.initial=b.store[self.key]
        b.swap(sg,'REVIEWED',{t:digest(self.initial)})
        b.swap(m,'next_attempt',sg.reviewed_next)
        b.absent.reset_mock()
        b.send.reset_mock()
        b.send.return_value=('SUBMITTED',0)
        b.x=b.controller()
        b.x.live.remove(prior.V)
        b.x.live.add(t)
        b.x.claimed.add(t)

    def test_two_fresh_proofs_and_no_resend(self):
        b,t=self.fx,self.tag
        b.poll(t,899)
        b.absent.assert_not_called()
        b.poll(t,1)
        b.poll(t,119)
        b.send.assert_not_called()
        b.poll(t,1)
        self.assertEqual(b.absent.call_count,2)
        b.send.assert_called_once()
        self.assertEqual(b.store[self.key],self.initial)
        b.poll(t,5000)
        self.assertIsNone(m.next_attempt(t))
        b.send.assert_called_once()

    def test_changed_proof_and_missing_outcome(self):
        b,t=self.fx,self.tag
        del b.store[self.key]
        self.assertIsNone(m.next_attempt(t))
        b.store[self.key]=self.initial+b' '
        with self.assertRaises(AssertionError):
            b.poll(t,5000)
        b.send.assert_not_called()

    def test_live_or_output(self):
        b,t=self.fx,self.tag
        b.poll(t,900)
        b.slots.return_value=(0,prior.LIVE|{t})
        with self.assertRaisesRegex(ValueError,'CPU slot'):
            b.poll(t,120)
        b.store[g.ref(t)+'heartbeat.json']=b'{}'
        b.poll(t,120)
        b.send.assert_not_called()

    def test_absence_failure(self):
        b,t=self.fx,self.tag
        b.poll(t,900)
        b.absent.side_effect=ValueError('absence unconfirmed')
        with self.assertRaisesRegex(ValueError,'absence unconfirmed'):
            b.poll(t,120)
        b.send.assert_not_called()

    def test_new_unknown_still_fenced(self):
        b,t=self.fx,self.tag
        b.send.return_value=('UNKNOWN',0)
        b.poll(t,900)
        b.poll(t,120)
        b.poll(t,5000)
        b.poll(t,120)
        b.send.assert_called_once()
        self.assertIsNone(m.next_attempt(t))

    def test_backoff(self):
        b,t=self.fx,self.tag
        b.send.return_value=('HTTP_429',2600)
        b.poll(t,900)
        b.poll(t,120)
        b.poll(t,2599)
        b.send.assert_called_once()
        b.poll(t,1)
        b.send.return_value=('SUBMITTED',0)
        b.poll(t,120)
        self.assertEqual(b.send.call_count,2)
        self.assertIsNone(m.next_attempt(t))

if __name__=='__main__':
    unittest.main()
