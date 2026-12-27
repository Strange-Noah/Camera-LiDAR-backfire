"""Verify PF files on a disposable runner without inference or importing upstream code."""
import ast
import hashlib
import json
import math
import tarfile
from pathlib import Path
import torch
import yaml


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for b in iter(lambda: stream.read(2**20), b""):
            h.update(b)
    return h.hexdigest()


def inspect_local_copy(folder):
    result = {}
    with tarfile.open(folder / "projfusion.tar.gz", "r:gz") as archive:
        members = {i.name.split("/", 1)[1]: i for i in archive if i.isfile() and "/" in i.name}
        def data(key):
            return archive.extractfile(members[key]).read()
        split = {}
        for name in ("train", "val"):
            split[name] = set(data("cache/nuscenes_split/"+name+".txt").decode().split())
        assert not split["train"] & split["val"]
        files = sorted(n for n in members if n.startswith("cache/nuscenes_r10_t0.5/scene-") and n.endswith(".txt"))
        angles = [math.degrees(math.hypot(*map(float,line.split()[:3]))) for name in files for line in data(name).splitlines() if line.strip()]
        test = {Path(i).stem for i in files}
        result["cache"] = dict(train=len(split["train"]),val=len(split["val"]),test=len(files),
                             train_test_intersection=len(test & split["train"]), val_test_intersection=len(test & split["val"]),
                             rows=len(angles),mean_deg=sum(angles)/len(angles),at_least_5=sum(v>=5 for v in angles),
                             raw_data=[i for i in members if i.endswith(".pcd.bin") or "/samples/" in i],
                             extension_setup=[i for i in members if i.endswith("setup.py")])
        targets = ["models/pointgpt/PointGPT.py","cfg/pointgpt/finetune_kitti_tiny.yaml",
                   "cfg/pointgpt/KITTI.yaml","models/tools/attention.py","models/tools/core.py",
                   "models/pointgpt/chamfer_dist/setup.py","core/tools.py","test.py","dataset.py","metrics.py"]
        result["source_hashes"]={n:hashlib.sha256(data(n)).hexdigest() for n in targets}
        tree=ast.parse(data(targets[0]))
        result["pointgpt_load_calls"]=[node.func.attr for fn in ast.walk(tree)
            if isinstance(fn,ast.FunctionDef) and fn.name=="load_model_from_ckpt"
            for node in ast.walk(fn) if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute)]
    cfg = yaml.safe_load((folder / "nusc_r10_t0.5.yml").read_bytes())
    result["dataset"]={k:{field:cfg["dataset"][k]["dataset"]["base"].get(field)
                         for field in ("cam_sensor_name","pcd_sample_num","version","resize_size","extend_ratio")}
                       for k in ("test","test_time")}
    def weights(file):
        return torch.load(folder / file, map_location="cpu", weights_only=True)
    model=weights("model_nusc_r10_t0.5.pth")["model"]
    result["model_keys"]=len(model)
    import collections
    result["parts"]=dict(collections.Counter(".".join(k.split(".")[:2]) for k in model))
    for fname,modality in [("kitti_pointgpt_tiny.pth","fnet_3d"),("nusc_pointgpt_tiny.pth","fnet_3d"),("dinov2_vits14_pretrain.pth","fnet_2d")]:
        try:
            src=weights(fname)
            src=src.get("base_model",src)
            def norm(k):
                for token in ("module.","GPT_Transformer.","base_model.","_net."):
                    k=k.removeprefix(token)
                return k
            ref={norm(k):v for k,v in src.items() if torch.is_tensor(v)}
            dst={norm(k.split(modality+".",1)[1]):v for k,v in model.items() if modality+"." in k and torch.is_tensor(v)}
            keys=[k for k in dst if k in ref and ref[k].shape==dst[k].shape]
            result[fname]=dict(source=len(ref),target=len(dst),aligned=len(keys),identical=sum(torch.equal(dst[k],ref[k]) for k in keys))
        except Exception as exc:
            result[fname]={"error":type(exc).__name__}
    return result


if __name__ == "__main__":
    import sys
    print(json.dumps(inspect_local_copy(Path(sys.argv[1])),indent=2))
