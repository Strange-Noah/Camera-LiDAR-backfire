"""Fetch only verified public source files under a temporary directory. No repository clone."""
import hashlib, sys, tempfile, subprocess, time, urllib.request
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import re

FILES = {
    "PF-v1.0/artifacts.json": "f5d3b3210673a6ca3eac156337dafb26b6713b7dfeff91eb76d87dbd36401eed",
    "PF-v1.0/requirements-target.txt": "da11d0d1b4f2993c784a747d0303469130433a518e07fe0b24d4ebb6527a6b44",
    "PF-v1.2/batch.py": "abd74bc7bf520584d6979efa1f7bc3ffe4bc1383ff7f7b5ab5da6f1651307cc8",
    "PF-v1.2/check_gpu.py": "46f64295a1f0df1a2303764ee10a90eeb23f09386cdfb9404f41602337e529ba",
    "PF-v1.2/environment.json": "39c9c43c246742b70172530db228ebeb33388e90a5b6dcf8a6e41536a28ee8e8",
    "PF-v1.2/pf_backend.py": "b43878ef788e8afe3a933b8cc0095824111e2230636a7a8c1c4e69a12897c74e",
    "PF-v1.2/prepare_offline.py": "9e6b396a6e3e6379ee441ef0b0d58eb2baed1269b4d508771e469e1642a2a1c5",
    "PF-v1.2/registry.json": "96c37245851e34714722146b69e5fa262b3059c46b6ccb5471c33ac27c25d0dc",
    "PF-v1.2/restore_runtime.py": "299743d7ce466cc5689ee73d3a5fb1332448f2fb7a744a8ba75e08a4abcc40a2",
    "PF-v1.3/layout.py": "1a18ab5ba9ee9a0a19baecd34167bcdfebfbc4480852d7b9e1b02ed1ce1998ed",
    "PF-v1.3/online13.py": "ef38d1e80343254d19533dc3ad395a100d2656a3d894c7012cfa203bfaefd96f",
    "PF-v1.3/scene.py": "34323e4fcb30c58fc527b7beb1d5b318825426dfe01ff92f59fa7ea64df9a697",
    "PF-v1.3/transport.py": "29e74d296d3afe5e53a9af8d1510202ccee05757af414da47093931b0cddf6d4",
    "PF-v1.4/angles/delivery.json": "3a998fa92dcd3628bd178aa743dc6a8017291336598c30f681e790748361b6d8",
    "PF-v1.4/angles/tracks.csv": "0a0e36ed0198286863774c7dc192e01b7f2f00dd6d79503cade03ca467e992cd",
    "PF-v1.4/basis/check.py": "a3130ab19c094504617f45c9d02f66873e93abfe7a57e494c3ece57d652e99e2",
    "PF-v1.4/basis/deploy.py": "0e083886faa9e9b2b78933c5c0178e7fb37ae7e460f49c45e4ddb56c85047804",
    "PF-v1.4/basis/pf_basis.py": "b4c67dd556fbeb739152016d037f63c7ec257d34ea3fb29b5ad29fb036196e44",
    "PF-v1.4/basis/score_basis.py": "ac679a46c464b7c42ecee62bacabaef81e7a5efe483e7790666fb8f09daf9f68",
    "PF-v1.4/cloud.py": "55e4d5d834870f5829a54ced870f6d2e908bb723fa974736a88720d5fc0f4c65",
    "PF-v1.4/design.py": "f1bce2cbde303c64fd378a3570966096d0755406adf9ae794a85b2f93ccad365",
    "PF-v1.4/inventory.json": "77561f2fbdc444144e2f8c0696bd5093cc41c43d7acc76ccc5fc65e0d4c50a16",
    "PF-v1.4/packctl.py": "7fdb5cc1c3c3425d2edbefa24efcf790e14b9534c6cd507afd91140e3c77e8bc",
    "PF-v1.4/pipeline.py": "ad1e9d9d4a808925cb83f57358a0b0c781bd57ed9b864018545d4e3a3c075370",
    "PF-v1.4/poll.py": "bd086b9a0c274f7bca64aeda83fb2dca42d9b36b6a336f1a15feea1f621ff6e0",
    "PF-v1.4/worker.py": "cfe24530da307f6f933315a49784816079690a11958fe78ba93b08ff98489913"
}
def main():
    if len(sys.argv)!=3 or not re.fullmatch('[a-f0-9]{40}',sys.argv[1]) or sys.argv[2] not in ('dry','run','verify'):
        raise SystemExit('fetch.py FULL_COMMIT dry|run|verify')
    sha,action=sys.argv[1:]
    base=f'https://raw.githubusercontent.com/Strange-Noah/Camera-LiDAR-backfire/{sha}/docs/ocamo/studies/projfusion-transfer/'
    with tempfile.TemporaryDirectory(prefix='oexca-basis-') as wd:
        def transfer(k):
            p=Path(wd)/k
            p.parent.mkdir(parents=True,exist_ok=True)
            for j in range(4):
                try:
                    with urllib.request.urlopen(base+k,timeout=30) as r:b=r.read()
                    break
                except OSError:
                    if j==3: raise
                    time.sleep(2**j)
            if hashlib.sha256(b).hexdigest()!=FILES[k]:raise ValueError('Source mismatch: '+k)
            # Reproduce exactly the two PF-v1.0 text artifacts packaged for angles27a.
            # FILES above authenticates the Git bytes first. deploy.py also checks the R2 spec.
            prior = {
                "PF-v1.0/requirements-target.txt": "19d7aa2cc568ce13a65b8f7f07bd44bf8f9b82c0bca4cfcedfad5dd48de550d8",
                "PF-v1.0/artifacts.json": "871a35c3472ae19a6949fa440f0d58de57c860d675deea1225a78224909ce708",
            }
            if k in prior:
                b += b'\n'
                if hashlib.sha256(b).hexdigest()!=prior[k]:raise ValueError('Parent mismatch: '+k)
            p.write_bytes(b)
        with ThreadPoolExecutor(5) as pool:list(pool.map(transfer,FILES))
        path=Path(wd)/'PF-v1.4/basis'
        if action!='verify':subprocess.run([sys.executable,'check.py'],cwd=path,check=True)
        subprocess.run([sys.executable,'deploy.py',action],cwd=path,check=True)
if __name__=='__main__':main()
