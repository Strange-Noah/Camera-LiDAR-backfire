"""Synthetic tests. All source packages in this test remain local."""
import sys,subprocess,tempfile
from pathlib import Path
from unittest.mock import patch

def equality():
    import gateway as g,speed_bundle as b,tier3_bundle
    src=b.build(g.modules)
    base=tier3_bundle.build(g.modules)
    # Preserve the unchanged geometry implementation for independent reference.
    src['ref_fusion.py']=base['fusion.py']
    src['ref_solver.py']=base['solver.py'].replace('from fusion import','from ref_fusion import')
    template=Path(__file__).with_name('test_ballot3.py').read_text()
    template=b.replace(template,"        out=[];legacy=[]","""        import ref_solver
        from fast_window import stats
        baseline=ref_solver.episode([l]*n,[pic]*n,anchor,'mock')
        out=[];legacy=[]""")
    template=b.replace(template,"            slim=c.compact(z)","""            reference,_=next(baseline)
            assert encode(reference)==encode(z)
            slim=c.compact(z)""")
    template=b.replace(template,"        print('SYNTHETIC PASS'", """        assert stats['reuse']>0 and stats['matched_from_cache']>0
        print('SYNTHETIC PASS'""")
    with tempfile.TemporaryDirectory() as tmp:
        for k,v in src.items():Path(tmp,k).write_text(v)
        x=Path(tmp,'exercise.py')
        x.write_text(template)
        subprocess.run([sys.executable,'-u',str(x),tmp],check=True)

if __name__=='__main__':equality()
