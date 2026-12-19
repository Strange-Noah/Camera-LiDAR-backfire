"""No network. Confirm the admission rule with a private, disposable synthetic receipt."""
from unittest.mock import patch
import tempfile
import control11 as c

def run():
 h={}
 assert c.admission_limit(h,4)==4
 with tempfile.TemporaryDirectory() as temp:
  root=c.Path(temp)
  d=dict(id='current-200',ds='current-grant',keymap={'78':'a','79':'b'},entry={},stage='B')
  prev=root/'previous';prev.mkdir()
  path=root/'current';path.mkdir()
  c.dump(prev/'receipt',dict(id='previous-100'));(prev/'push').touch()
  c.dump(path/'uncertain',dict(time=c.time.time()-400,reason=['429','too many']))
  def probe(*args):
   if args[1]=='list':return 'previous-100'
   if args[:2]==('kernels','files'):raise RuntimeError('403')
   if args[:2]==('datasets','status'):return 'ready'
   if args[:2]==('datasets','delete'):return 'deleted successfully'
   raise AssertionError('unexpected call')
  with patch.object(c,'D',root),patch.object(c,'get',return_value=d),patch.object(c,'cli',side_effect=probe),patch.object(c,'persist',return_value={}) as save:
   with patch.object(c,'listing',return_value=[{'Key':'partial'}]):assert not c.reconcile_ambiguous(path,d)
   with patch.object(c,'cli',return_value='previous-100 current-200'):assert not c.reconcile_ambiguous(path,d)
   with patch.object(c,'time') as t:
    t.time.return_value=c.load(path/'uncertain')['time']+30
    assert not c.reconcile_ambiguous(path,d)
   assert not save.called
   with patch.object(c,'listing',return_value=[]):assert c.reconcile_ambiguous(path,d)
   h['absent']=c.load(path/'release')
   assert c.admission_limit(h,4)==3 and c.admission_limit(h,1)==1
   assert h['absent']['accepted']=={} and h['absent']['failed']==['78','79']
if __name__=='__main__':run()
