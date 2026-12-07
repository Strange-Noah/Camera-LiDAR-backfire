"""Run original numeric qualification functions on one frozen Test trajectory."""
from pathlib import Path

def source_code(original, ordinal):
    source = original.read_text()
    def swap(old,new):
        nonlocal source
        if source.count(old)!=1:
            raise ValueError('Frozen numerical worker source markers changed')
        source=source.replace(old,new)
    swap("    item=population('validation')[0]",f"    ordinal={ordinal!r}\n    item=population('test')[ordinal]")
    a=source.index('    cache=ExactTrackCache(')
    b=source.index('    def frozen_module(',a)
    source=source[:a]+source[b:]
    a=source.index("    stage_x=json.loads(")
    b=source.index('    from approximate_groups import fit_tree,apply_tree',a)
    source=source[:a]+'''    from phase_ii.line_a.cloud import load_track
    archive=archive_module.Archive()
    observed_metadata=archive.camera_metadata([item])
    archived=load_track(archive,item,observed_metadata,frozen_module(checkout,'data'),'Xnew',held_out=True)
    track=RealTrack('test',ordinal,checkout,loaded_track=archived,source=item)
    norms={k:tuple(np.asarray(x) for x in v) for k,v in json.loads((training/'A_FORMAL_NORMALIZATION.json').read_text()).items()}
'''+source[b:]
    a=source.index("    if seen['III-development-neighbors']")
    b=source.index('    train=None',a)
    source=source[:a]+source[b:]
    a=source.index("    for f in FIXED_BANK_FRAMES:")
    b=source.index("    for f in FIXED_BANK_FRAMES:",a+1)
    source=source[:b]+'''
    from formal_response import response_diagnostic
    from gates_science import extension_tasks
    def extension_fetch(task,name):
        path=fetch(task,name)
        if task.startswith('I-bank') and name=='result.json':
            normalized=output/(task+'-compatible.json')
            normalized.write_text(json.dumps({'bank':json.loads(path.read_text())}))
            return normalized
        return path
    if seen['III-response-test']!='ACCEPTED':
        response_diagnostic(track,archived,prior,norms,ordinal,output,check,commit)
    extension_tasks(track,output,seen,extension_fetch,commit,check)
'''
    swap("'scope':'bounded full-bank Validation witness qualification'", "'scope':'Historical Test bounded full-bank witness','split':'historical_test','trajectory':ordinal")
    return compile(source,str(original),'exec')

def run(source,assets,output,freeze_sha,ordinal,seen,check,commit,fetch):
    source=Path(source)
    driver=source/'driver.py'
    env={'__file__':str(driver),'__name__':'formal_module_iii'}
    exec(source_code(driver,ordinal),env)
    env['science'](source,assets,output,freeze_sha,seen,check,commit,fetch,{})
