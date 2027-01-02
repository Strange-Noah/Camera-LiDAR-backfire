"""Offline regressions for d28a status isolation, admission fences and queue spacing."""
import unittest
from unittest.mock import patch
import test_rate_guard as prior
import queue_guard as q
from queue_guard import p,g,m,digest

class QueueTests(unittest.TestCase):
    def setUp(self):
        b=self.b=prior.Cases()
        b.setUp()
        self.addCleanup(b.doCleanups)
        b.x.__class__=q.Queue
        self.x=b.x
        self.x.live.discard(prior.V)
        self.send=b.swap(q,'dispatch',return_value=('SUBMITTED',0))
        self.verify=b.swap(q,'absence',return_value={'control':'COMPLETE'})
        self.tag=q.CHECK
        b.swap(q,'original_step',side_effect=ValueError('Kaggle status'))
        b.swap(q,'rebuild',side_effect=lambda ctl,t,build:(
            dict(tag=t,spec=digest(b.store[g.ref(t)+'spec.json'])),q.stage(t),b'new','boot'))
        self.claim(self.tag)
    def claim(self,t):
        b=self.b
        self.x.claimed.add(t)
        b.tags[g.ref(t)+'temporary.grant']='E0'
        b.log.append('CONFIRM_EXISTING_ONLY '+t)
        for k in ('expected.json','spec.json','source.json.z','temporary.grant'):
            b.store[g.ref(t)+k]=k.encode()
    def poll(self,delay=0):
        self.b.t+=delay
        with self.assertRaises(p.Pending):
            q.step(self.x,self.tag,40500,None)
    def test_isolated_replay_and_fence(self):
        self.poll()
        self.assertIn(self.tag,self.x.live)
        self.poll(119)
        self.send.assert_not_called()
        self.poll(1)
        self.assertEqual(self.verify.call_count,2)
        self.send.assert_called_once()
        self.assertEqual(self.x.next_start,self.b.t+q.PACE)
        self.poll(5000)
        self.send.assert_called_once()
    def test_active_or_unconfirmed(self):
        self.poll()
        self.b.slots.return_value=(0,prior.LIVE|{self.tag})
        self.poll(120)
        self.verify.side_effect=ValueError('absence unconfirmed')
        self.poll(120)
        self.send.assert_not_called()
    def test_no_rebuild_if_output(self):
        self.poll()
        self.b.store[g.ref(self.tag)+'journal/x']=b'partial'
        self.poll(120)
        self.send.assert_not_called()
    def test_scope_and_sibling(self):
        self.assertTrue(q.sibling(self.tag,self.tag[:-6]+'-r1'))
        for other in [self.tag,'v02-s098b00-d28a','v02-s099b01-d28a','v02-s099b00-d28a-check-r1']:
            self.assertFalse(q.sibling(self.tag,other))
        self.tag='v02-score003-d28a'
        self.claim(self.tag)
        self.poll()
        self.poll(160)
        self.verify.assert_not_called()
        self.send.assert_not_called()
    def test_integrity_exceptions_propagate(self):
        q.original_step.side_effect=ValueError('journal binding')
        with self.assertRaisesRegex(ValueError,'journal binding'):
            q.step(self.x,self.tag,40500,None)
    def test_inner_retry_identity(self):
        self.tag+='-r1'
        self.claim(self.tag)
        self.poll()
        self.poll(125)
        self.send.assert_called_once_with(self.tag,'boot')
        self.assertNotIn(m.intent(q.CHECK,0),self.b.store)
    def test_reviewed_extension_only(self):
        b=self.b
        t=prior.NEW
        b.x.live.add(t)
        b.x.claimed.add(t)
        b.send.return_value=('HTTP_429',0)
        for seconds in m.BACKOFF:
            b.poll(t)
            b.poll(t,120)
            b.t+=seconds
        self.assertEqual(m.next_attempt(t)[0],4)
        b.swap(q,'REVIEW',{t:digest(b.store[m.outcome(t,3)])})
        self.assertEqual(len(q.cooldowns(t)),6)
        self.assertEqual(len(q.cooldowns(prior.T)),4)
        self.tag=t
        self.poll()
        b.send.return_value=('SUBMITTED',0)
        self.poll(120)
        self.assertEqual(b.send.call_count,5)
        self.assertIn(m.outcome(t,4),b.store)
        self.poll(150)
        self.assertEqual(b.send.call_count,5)
    def test_spacing(self):
        t='v02-s114b00-d28a'
        def new(ctl,tag,*args):
            ctl.claimed.add(tag)
            raise p.Pending()
        q.original_step.side_effect=new
        with self.assertRaises(p.Pending):
            q.step(self.x,t,40500,None)
        self.assertFalse(self.x.room())
        self.assertEqual(self.x.next_start,self.b.t+q.PACE)

if __name__=='__main__':
    unittest.main()
