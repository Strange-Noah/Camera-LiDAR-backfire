"""Disposable exact Phase II track cache. Never reads Test or replaces Oracle assets."""

import json
from pathlib import Path
import tempfile

import numpy as np

from phase_ii.archive import CLOUD_HASH
from phase_ii.common import PROTOCOL, file_digest, identity
from phase_ii.line_a.data import Track
from phase_ii.line_a.responses import Response


class ExactTrackCache:
    def __init__(self, directory, descriptor, fingerprints):
        self.root = Path(directory)
        self.root.mkdir(parents=True, exist_ok=True)
        self.configuration = dict(archive=CLOUD_HASH, descriptor=descriptor,
            population=file_digest(PROTOCOL / "population.json"),
            response_scales=file_digest(PROTOCOL / "v1_response_scales.json"),
            oracle_design=file_digest(PROTOCOL / "oracle_design.json"), source=fingerprints)

    def get(self, track, load):
        if track.partition not in ("train", "validation"):
            raise ValueError("exact cache accepts Train and Validation only")
        token=identity(dict(configuration=self.configuration,scene=track.scene,camera=track.camera,
                            condition=track.condition,partition=track.partition,observations=track.tokens))
        target=self.root/(token+".npz")
        if not target.exists():
            obj=load()
            if obj.held_out is not None or obj.m2_g is not None:
                raise ValueError("cache is for Phase II training inputs only")
            r=obj.response
            entries=dict(odd=r.odd,even=r.even,counts=r.counts,radii=r.radii,
                         scale_a=r.scale_a,scale_c=r.scale_c,base_loss=r.gt_feature_loss,teacher=obj.teacher,
                         x0=obj.x0,feature_ids=np.concatenate(obj.feature_ids),identity=np.array(token))
            entries.update({"module_"+k:v for k,v in obj.modules.items()})
            with tempfile.NamedTemporaryFile(dir=self.root,suffix=".npz",delete=False) as stream:
                staged=Path(stream.name)
                try:
                    np.savez(stream,**entries)
                    stream.flush()
                    staged.replace(target)
                finally:
                    staged.unlink(missing_ok=True)
            return obj
        with np.load(target, allow_pickle=False) as p:
            if str(p["identity"]) != token:
                raise ValueError("exact cache input identity mismatch")
            counts=p["counts"]
            feature_ids=tuple(np.split(p["feature_ids"],np.cumsum(counts)[:-1]))
            response=Response(*(p[k] for k in ("odd","even","counts","radii","scale_a","scale_c","base_loss")))
            return Track(track.scene,track.camera,track.condition,track.partition,track.tokens,feature_ids,
                         response,p["teacher"],p["x0"],{k[7:]:p[k] for k in p.files if k.startswith("module_")})
