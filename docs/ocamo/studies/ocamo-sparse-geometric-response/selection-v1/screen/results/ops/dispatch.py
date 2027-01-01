"""Same immutable launch program. Record failed IDs, keep independent work, mark upload boundary."""
from pathlib import Path
import sys
here=Path.cwd()
sys.path.insert(0,str(here))
src=(here/'launch.py').read_text()
begin=src.index('                        insist(p.returncode==0,')
end=src.index('                        del running[cpu]',begin)
src=src[:begin]+"""                        try:
                            insist(p.returncode==0,'nonzero exit')
                            read(out/(task['id']+'.json.gz'),task,s.get('cal_sha'))
                        except Exception as ex:
                            print('failure',task['id'],p.returncode,type(ex).__name__,flush=True)
                            if (out/(task['id']+'.json.gz')).exists():
                                (out/(task['id']+'.json.gz')).rename(out/(task['id']+'.invalid'))
"""+src[end:]
src=src.replace("    run([a for a in tasks() if a['kind']=='fixed']", "    (out.parent/'timing-ended').touch()\n    run([a for a in tasks() if a['kind']=='fixed']")
src=src.replace("str(ROOT/'worker.py')","str(ROOT.parent.parent/'taskrun.py')")
exec(compile(src,'launch.py','exec'),dict(__name__='__main__'))
