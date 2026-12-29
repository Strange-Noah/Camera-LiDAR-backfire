"""Build against the immutable critical package. Only explicitly matched sites change."""
from pathlib import Path
import tier3_bundle as origin
from tier3_bundle import replace
ROOT=Path(__file__).resolve().parent

def build(modules):
    src=origin.build(modules)
    for n in ('fast_window.py','fast_runtime.py'):
        src[n]=(ROOT/n).read_text()
    # Use the original per-candidate code, including tie order. No change to
    # polish calls without the optional selector.
    f=src['fusion.py']
    f=replace(f,'def matches(f,data,n,domain):','def matches(f,data,n,domain,requested=None,dest=None):')
    f=replace(f,'''    results=[]
    for h,(line,arc,s) in enumerate(zip(lines,arcs,seg)):''','''    results=[] if dest is None else dest
    for h in (range(n) if requested is None else requested):
        line,arc,s=lines[h],arcs[h],seg[h]''')
    f=replace(f,'results.append(np.empty((0,9)));continue','''v=np.empty((0,9))
            if dest is None:results.append(v)
            else:results[h]=v
            continue''')
    f=replace(f,'results.append(b[np.lexsort((b[:,1],b[:,0]))])','''v=b[np.lexsort((b[:,1],b[:,0]))]
        if dest is None:results.append(v)
        else:results[h]=v''')
    src['fusion.py']=f
    s=src['solver.py']
    s=replace(s,'raw=[measure(f,U) for f in w]','from fast_window import geometry,selected\n    raw=[geometry(f,U) for f in w]')
    src['solver.py']=replace(s,'pairs=[matches(f,x,len(U),name)','pairs=[selected(f,x,len(U),name,ids)')
    w=src['private_worker.py']
    w=replace(w,'workers in (1,2,3)','workers in (1,2,3,4)')
    w=replace(w,'    task,paths,mode=item;t0=monotonic()','''    from fast_window import stats
    stats.clear()
    cpu=time.process_time()
    task,paths,mode=item;t0=monotonic()''')
    w=replace(w,'import numpy as np','import numpy as np\nimport time')
    w=replace(w,'counts=sizes,reasons=dict(counter),','counts=sizes,reasons=dict(counter),reuse=dict(stats),cpu=time.process_time()-cpu,')
    w=replace(w,"if job['mode']=='codec':","if job['mode']=='speed':\n            import fast_runtime\n            r=fast_runtime.verify(job)\n        elif job['mode']=='codec':")
    src['private_worker.py']=w
    a=src['archive_cpu.py']
    start=a.index('    with tempfile.TemporaryDirectory() as d:')
    # Preserve archive extraction and verification; overlap only the validated front end.
    pos=a.index('        with ProcessPoolExecutor',start)
    src['archive_cpu.py']=a[:pos]+"""        import fast_runtime
        return fast_runtime.fronts(job,keep,route,path,elapsed,wall)
"""
    for n,v in src.items():
        if n.endswith('.py'):compile(v,n,'exec')
    return src
