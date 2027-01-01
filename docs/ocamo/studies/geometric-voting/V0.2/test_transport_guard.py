"""No network. Verify transport recovery and unchanged identity / admission guards."""
import unittest
from unittest.mock import Mock, patch
from botocore import exceptions as b
import transport_guard as t

class TransportTests(unittest.TestCase):
    def test_hierarchy(self):
        for error in (b.SSLError(endpoint_url='test',error='disconnect'),
                      b.ProxyConnectionError(proxy_url='test'),
                      b.ReadTimeoutError(endpoint_url='test',error='late'),
                      b.IncompleteReadError(actual_bytes=5,expected_bytes=10)):
            self.assertTrue(t.transient(error))
        self.assertTrue(t.transient(ValueError('Kaggle status')))
        self.assertFalse(t.transient(ValueError('control hash')))
        self.assertFalse(t.transient(b.ClientError(dict(Error={'Code':'AccessDenied'},
                        ResponseMetadata={'HTTPStatusCode':403}),'GetObject')))

    def test_resume_same_read(self):
        def get(key, sha=None):
            self.assertEqual((key,sha),('object','hash'))
            return next_result()
        error=b.SSLError(endpoint_url='test',error='disconnect')
        next_result=Mock(side_effect=[error,error,b'ok'])
        with patch.object(t.prior.time,'sleep') as sleep:
            self.assertEqual(t.recover_read(get)('object',sha='hash'),b'ok')
            self.assertEqual([c.args[0] for c in sleep.call_args_list],[5,15])

    def test_bound_and_integrity(self):
        with patch.object(t.prior.time,'sleep') as sleep:
            for exc, expected in [(ValueError('claim changed'),1),
                    (b.SSLError(endpoint_url='test',error='certificate validation failed'),3)]:
                read=Mock(side_effect=exc)
                read.__name__='get'
                with self.assertRaises(type(exc)):
                    t.recover_read(read)('key')
                self.assertEqual(read.call_count,expected)
            self.assertEqual(sleep.call_count,2)

    def test_only_read_hooks(self):
        before=[t.g.put,t.g.submit,t.prior.dispatch,t.prior.a.build,t.g.connect]
        original=t.g.get
        def observe():
            self.assertIsNot(t.g.get,original)
            self.assertEqual(before,[t.g.put,t.g.submit,t.prior.dispatch,t.prior.a.build,t.g.connect])
            self.assertIs(t.prior.transient,t.transient)
        with patch.object(t,'code_pin'), patch.object(t.prior,'main',side_effect=observe):
            t.main()
        self.assertIs(t.g.get,original)

if __name__=='__main__':
    unittest.main()
