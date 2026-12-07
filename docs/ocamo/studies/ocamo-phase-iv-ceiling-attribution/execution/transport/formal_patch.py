from pathlib import Path
import importlib.util
import json
import sys

def run_formal(source, assets, output, freeze, track_id, deadline):
    """Run the frozen Module I evaluation for a deterministic provisioned Test shard."""
    sys.path[:0]=[str(source/k) for k in ('phaseiv','support','Phase_II','base','')]
    from phase_ii import archive
    from phase_ii.line_a import cloud
    def verified_frozen_module(checkout,name):
        p=checkout/cloud.V1_PATH/(name+'.py')
        spec=importlib.util.spec_from_file_location('_phase_ii_frozen_'+name,p)
        model=importlib.util.module_from_spec(spec)
        sys.modules[spec.name]=model
        spec.loader.exec_module(model)
        return model
    cloud.frozen_module=verified_frozen_module
    original_init=archive.Archive.__init__
    def init(self):
        original_init(self,assets/'project-archives/2026-11-27-cloud-migration-v1',
                      assets/'datasets/nuscenes/v1.0-trainval')
    archive.Archive.__init__=init
    script=source/'phaseiv/a_final_evaluate.py'
    code=script.read_text()
    replacements={
       'Path(chosen["checkpoint"]).resolve()':'(training / "N2" / "epoch-21.pt") if str(chosen["checkpoint"]).endswith("/ocamo-phase-iii-a-ii-1796206092/N2/epoch-21.pt") else None',
       'model_n2=load_model(Path(chosen["checkpoint"]),':'model_n2=load_model(training/"N2/epoch-21.pt",',
       'metadata=archive.camera_metadata(items)\nfor i,item in enumerate(items):':'metadata=archive.camera_metadata((items[STABLE_TRACK_ID],))\nfor i,item in ((STABLE_TRACK_ID,items[STABLE_TRACK_ID]),):',
    }
    for old,new in replacements.items():
        if code.count(old)!=1:raise RuntimeError('Module I adapter no longer matches original exact worker')
        code=code.replace(old,new)
    assert code.count('if f not in FIXED_BANK_FRAMES:\n            return')==1
    code=code.replace('        if f not in FIXED_BANK_FRAMES:\n            return\n','')
    code=code.replace('audit = capture_inputs if arm == "N2" and f in FIXED_BANK_FRAMES else None',
                      'audit = capture_inputs if arm == "N2" else None')
    code=code[:code.index('\ndef stable(trace,threshold):')]
    (output/'PRETEST_FREEZE.json').write_bytes(freeze.read_bytes())
    training=assets/'results/phase-iii/ocamo-phase-iii-a-ii-1796206092'
    sys.argv=[str(script),str(training),str(training/'stage-vx-formal'),str(source),str(output),str(int(deadline))]
    exec(compile(code,str(script),'exec'),{'__file__':str(script),'__name__':'__main__','STABLE_TRACK_ID':track_id})
    return output/'final'/f'{track_id:03}.json'
