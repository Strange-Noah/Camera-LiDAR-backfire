"""Offline preparation on a private Linux runner. Mount the verified R2 prefix as input.
Do not put signed URLs, original imagery or user paths in Git. This file never launches inference.
"""
from pathlib import Path
import argparse, hashlib, json, shutil, tarfile


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as source:
        for part in iter(lambda: source.read(1048576), b''):
            h.update(part)
    return h.hexdigest()


def main(src, dest):
    manifest = json.loads(Path(__file__).with_name("artifacts.json").read_text())
    dest.mkdir(parents=True, exist_ok=False)
    for k, item in manifest["objects"].items():
        path = src / k
        if path.stat().st_size != item['bytes'] or sha(path) != item['sha256']:
            raise ValueError('bad remote object '+k)
    def unpack(name, target, subroot=None):
        with tarfile.open(src / name, 'r:*') as f:
            tmp = dest / ('.extract-' + target.name)
            tmp.mkdir()
            members=(m for m in f if not (name=='wheel-27a/python310.tar.gz' and m.name.startswith('python/share/terminfo/')))
            f.extractall(tmp, members=members, filter='data')
        if subroot:
            [inner] = list(tmp.iterdir())
            assert inner.is_dir() and not inner.is_symlink()
            inner.rename(target)
            tmp.rmdir()
        else:
            tmp.rename(target)
    project = dest / 'ProjFusion'
    unpack('deps-27b/projfusion.tar.gz', project, True)
    cache = dest / 'torch' / 'hub'
    (cache / 'checkpoints').mkdir(parents=True)
    unpack('deps-27b/dinov2.tar.gz',cache / 'facebookresearch_dinov2_main',True)
    unpack('deps-27b/pointnet2.tar.gz',dest / 'pointnet2',True)
    unpack('wheel-27a/python310.tar.gz',dest / 'runtime')
    def copy(name, target):
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src / name, target)
    copy('deps-27b/dinov2_vits14_pretrain.pth',cache / 'checkpoints' / 'dinov2_vits14_pretrain.pth')
    for variant in ('kitti', 'nusc'):
        name = variant + '_pointgpt_tiny.pth'
        copy('deps-27b/'+name,project / 'pretrained' / name)
    copy('deps-27b/model_nusc_r10_t0.5.pth',project / 'pretrained' / 'model_nusc_r10_t0.5.pth')
    copy('deps-27b/nusc_r10_t0.5.yml',project / 'original.yml')
    whl = dest / 'wheels'
    whl.mkdir()
    wheels = json.loads((src / 'wheel-27a/wheels.json').read_text())
    for part in wheels["parts"]:
        with tarfile.open(src / 'wheel-27a' / part,'r:') as t:
            for member in t:
                if (not member.isfile() or Path(member.name).name != member.name
                        or wheels['files'][member.name]['part'] != part):
                    raise ValueError('invalid wheel member')
                t.extract(member, whl, filter='data')
    for name, item in wheels['files'].items():
        if sha(whl / name) != item["sha256"]:
            raise ValueError('bad wheel '+name)
    for name in manifest['objects']:
        if name.endswith('.whl'):
            copy(name,whl / Path(name).name)
    for name in manifest['objects']:
        if name.startswith('build-27a/cuda_') and name.endswith('.tar.xz'):
            unpack(name,dest / Path(name).name.split('.')[0],True)
    print("Verified",len(manifest["objects"]),"objects and",len(wheels['files']),"wheels")


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument("src",type=Path)
    p.add_argument("dest",type=Path)
    a=p.parse_args()
    main(a.src,a.dest)
