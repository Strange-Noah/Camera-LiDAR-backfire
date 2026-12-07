"""Bind frozen Phase IV search functions to a verified Module I trajectory."""
from pathlib import Path

def source_code(original, ordinal):
    source=original.read_text()
    def swap(old,new):
        nonlocal source
        if source.count(old)!=1:
            raise ValueError('Frozen search worker source markers changed')
        source=source.replace(old,new)
    swap("    item=population('validation')[0]",f"    ordinal={ordinal!r}\n    item=population('test')[ordinal]")
    a=source.index('    cache=ExactTrackCache(')
    b=source.index('    def frozen_module(',a)
    source=source[:a]+source[b:]
    a=source.index("    stage_x=json.loads(")
    source=source[:a]+'''    from phase_ii.line_a.cloud import load_track
    archive=archive_module.Archive()
    observed_metadata=archive.camera_metadata([item])
    data=frozen_module(checkout,'data')
    archived=load_track(archive,item,observed_metadata,data,'Xnew',held_out=True)
    track=RealTrack('test',ordinal,checkout,loaded_track=archived,source=item)
'''+source[a:]
    a=source.index("    for name in ('Original OCaMo','Uniform'")
    b=source.index('    # Do not overlap these runs',a)
    source=source[:a]+source[b:]
    a=source.index('    # Offline throughput check:')
    b=source.index('    for f in FIXED_BANK_FRAMES:',source.index("    if seen['III-development-neighbors']",a))
    b=source.index('    for f in FIXED_BANK_FRAMES:',b+1)
    source=source[:a]+'''    from local_probe import matched_local_probe
    from matched_bank import score_matched_bank
    from cumulative import prefix_preference
'''+source[b:]
    swap("(None,('kernel_ready_end_to_end',))","(None,('end_to_end','optimizer_only','kernel_ready_end_to_end'))")
    swap("'split':'validation','trajectory':0","'split':'historical_test','trajectory':ordinal")
    swap("task='II-cumulative-shared-validation'","task='II-cumulative-shared-test'")
    swap("Validation shared frame-0 bank","Historical Test shared frame-0 bank")
    return compile(source,str(original),'exec')

def run(source,assets,output,freeze_sha,ordinal,seen,check,commit,fetch):
    source=Path(source)
    driver=source/'driver.py'
    env={'__file__':str(driver),'__name__':'formal_module_ii'}
    exec(source_code(driver,ordinal),env)
    env['science'](source,assets,output,freeze_sha,seen,check,commit,fetch,{})
