"""Read-only adapter for frozen Numerical Oracle packet identities."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .responses import Response, signed_to_ac, validate_weights, RADII
from .descriptors import physical_descriptors, conservative_certificate


@dataclass
class Track:
    scene: str
    camera: str
    condition: str
    partition: str
    observations: tuple
    feature_ids: tuple
    response: Response
    teacher: np.ndarray
    x0: np.ndarray
    modules: dict
    held_out: Response | None = None
    m2_g: np.ndarray | None = None

    def verify(self):
        if (self.partition not in ("train","validation","test") or len(self.observations) != 40
                or len(set(self.observations)) != 40 or len(self.feature_ids) != 40
                or len(self.response.counts) != 40):
            raise ValueError("incomplete track address or population")
        for count, ids in zip(self.response.counts, self.feature_ids, strict=True):
            if len(ids) != count or len(np.unique(ids)) != count:
                raise ValueError("feature ID mismatch")
        if len(self.x0) != len(self.teacher) or any(len(x) != len(self.teacher) for x in self.modules.values()):
            raise ValueError("descriptor/teacher misalignment")
        validate_weights(self.teacher, self.response.counts)
        if self.held_out is not None and not np.array_equal(self.held_out.counts, self.response.counts):
            raise ValueError("held-out responses do not use construction feature identities")
        return self


class ArchiveProvider:
    """Use the frozen v1 descriptor function with an explicit observable pose adapter.

    The observable loader must return the original ordered feature IDs and camera
    points at the requested pose, and must separately provide the frame's native
    camera model. The v1 frozen temporal manifest is the identity authority.
    """
    def __init__(self, root, frozen_data, normalization, radii_deg, observable_loader=None, packet_loader=None, held_out=False):
        self.root = Path(root)
        self.frozen_data = frozen_data
        self.scale = normalization
        self.radii_deg = list(radii_deg)
        self.observable_loader = observable_loader
        self.packet_loader = packet_loader
        self.held_out = held_out

    def track(self, row):
        scene, camera, condition = (row[k] for k in ("scene","camera","condition"))
        tokens = tuple(row["observations"])
        if any(Path(str(v)).name != v or str(v) in (".","..") for v in (*tokens, scene, camera)):
            raise ValueError("invalid archive identity path")
        counts, ids, teacher, raw, pairs, held = [], [], [], [], [], []
        base_losses = []
        extra = {k: [] for k in ("XS","XJ","XV")}
        con = [self.radii_deg.index(r) for r in (.01,.1,.5)]
        other = [i for i in range(len(self.radii_deg)) if i not in con]
        for token in tokens:
            from contextlib import nullcontext
            source = (nullcontext(self.packet_loader(len(counts))) if self.packet_loader is not None
                      else np.load(self.root/scene/camera/(token+".npz"), allow_pickle=False))
            with source as packet:
                if packet["conditions"].tolist() != [condition]:
                    raise ValueError(f"frozen condition mismatch: {scene}/{camera}/{token}")
                this_ids = packet["feature_id"]
                if "feature_counts" in row and row["feature_counts"][len(counts)] != len(this_ids):
                    raise ValueError("frozen manifest feature count mismatch")
                ids.append(this_ids)
                counts.append(len(this_ids))
                teacher.append(packet["weights"][6])
                base_losses.append(packet["gt_loss"])
                raw.append(self.frozen_data.inputs(packet)[0])
                response = packet["delta"]
                delta = response[con,:26]
                pairs.append(delta.reshape(3,13,2,-1).transpose(3,0,1,2).reshape(len(this_ids),39,2))
                if self.held_out and other and response.shape[1] > 26:
                    d = response[other,26:]
                    if d.shape[1] % 2:
                        raise ValueError("held-out archive directions are not in signed pairs")
                    held.append(d.reshape(len(other),-1,2,len(this_ids)).transpose(3,0,1,2).reshape(len(this_ids),-1,2))
                if self.observable_loader is not None:
                    observed_ids, observed = self.observable_loader(scene,camera,condition,token,packet)
                    if not np.array_equal(observed_ids, this_ids):
                        raise ValueError("observable feature IDs reordered or changed")
                    rows = physical_descriptors(observed, conservative_certificate,b1_certificates=True)
                    for k in extra:
                        extra[k].append(rows[k])
        counts = np.asarray(counts)
        a, c = signed_to_ac(np.concatenate(pairs), RADII)
        gt = np.concatenate(base_losses)
        response = Response(a,c,counts,RADII,np.repeat(self.scale["s_a"],13),np.repeat(self.scale["s_c"],13),gt)
        holdout = None
        if held:
            signed = np.concatenate(held)
            radii = np.repeat(np.deg2rad(np.asarray(self.radii_deg)[other]), signed.shape[1]//len(other))
            a, c = signed_to_ac(signed,radii)
            nearest = np.abs(np.log(radii[:,None]/RADII[::13])).argmin(axis=1)
            holdout = Response(a,c,counts,radii,np.asarray(self.scale["s_a"])[nearest],np.asarray(self.scale["s_c"])[nearest],gt)
        return Track(scene,camera,condition,row["partition"],tokens,tuple(ids),response,
                     np.concatenate(teacher),np.concatenate(raw),
                     {k:np.concatenate(v) for k,v in extra.items() if v}, holdout).verify()


@dataclass(frozen=True)
class LazyTrack:
    """Metadata plus a one-track loader. Instances hold no feature arrays."""
    scene: str
    camera: str
    condition: str
    partition: str
    loader: object

    def load(self):
        return self.loader()


def materialize(track):
    return track.load() if isinstance(track, LazyTrack) else track
