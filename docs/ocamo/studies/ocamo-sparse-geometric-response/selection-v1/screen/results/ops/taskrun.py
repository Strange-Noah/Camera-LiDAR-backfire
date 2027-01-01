"""Record zero history queries when the frontend alone uses the budget. No change to the decision."""
from pathlib import Path
import sys,types
sys.path.insert(0,str(Path.cwd()))
import worker
worker.pin(int(sys.argv[sys.argv.index('--cpu')+1]))
p=Path.cwd()/'closed.py'
code=p.read_text()
old="dict(reason='frontend_deadline',calls=0)"
assert code.count(old)==1
mod=types.ModuleType('closed')
sys.modules['closed']=mod
exec(compile(code.replace(old,"dict(reason='frontend_deadline',calls=0,history=0)"),str(p),'exec'),mod.__dict__)
worker.main()
