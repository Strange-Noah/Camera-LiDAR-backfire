"""Restore exactly the six PF-v1.2 CUDA plugins into a fresh compatible work tree.
Requires an authorized copy of runtime-12c/runtime.tar.gz and the verified manifest.
"""
from pathlib import Path
import argparse,hashlib,json,tarfile

def sha(data):
    return hashlib.sha256(data).hexdigest()

def restore(archive,root):
    expected=json.loads(Path(__file__).with_name('environment.json').read_text())['runtime']
    root=root.resolve(strict=True)
    if not root.is_dir() or not (root/'ProjFusion').is_dir():raise ValueError('wrong work root')
    if archive.stat().st_size!=expected['size'] or sha(archive.read_bytes())!=expected['sha256']:
        raise ValueError('unexpected archive')
    pending=[]
    with tarfile.open(archive,'r:gz') as f:
        names=f.getnames()
        if len(names)!=6 or set(names)!=set(expected['members']):raise ValueError('manifest mismatch')
        for m in f:
            dest=(root/m.name).resolve()
            if not m.isfile() or not dest.is_relative_to(root) or dest.suffix!='.so':
                raise ValueError('unsafe member')
            data=f.extractfile(m).read()
            if sha(data)!=expected['members'][m.name]:raise ValueError(m.name)
            if dest.exists():
                if sha(dest.read_bytes())!=sha(data):raise FileExistsError(dest)
            else:pending.append((dest,data))
    for dest,data in pending:
        dest.parent.mkdir(parents=True,exist_ok=True)
        with dest.open('xb') as f:f.write(data)
        if sha(dest.read_bytes())!=sha(data):raise IOError(dest)
    print('verified 6 plugins, restored',len(pending))

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('archive',type=Path)
    a.add_argument('work',type=Path)
    opts=a.parse_args()
    restore(opts.archive,opts.work)
