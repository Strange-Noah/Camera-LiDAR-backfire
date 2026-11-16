"""Stream official keyframe archives; retain only the preallocated sensor paths."""
import argparse
import concurrent.futures
import csv
import hashlib
import json
import os
import tarfile
import threading
import time
import urllib.request
from pathlib import Path

from run import write_json

BASE = 'https://d36yt3mvayqw5m.cloudfront.net/public/v1.0/'
LOCK = threading.Lock()


class Reader:
    def __init__(self, raw):
        self.raw, self.count = raw, 0
    def read(self, size=-1):
        data = self.raw.read(size)
        self.count += len(data)
        return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--used-bytes', type=int, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    allocation = json.loads((a.plan/'allocation.json').read_text())
    requested = list(csv.DictReader((a.plan/'requested-files.csv').open()))
    wanted = {r['relative_path']: r for r in requested}
    assert len(wanted) == len(requested) == 16054
    root = Path('/workspace/datasets/nuscenes-ocamo-200')
    roots = [Path('/workspace/datasets')/s for s in ['nuscenes', 'nuscenes-validation', 'nuscenes-trainval-smoke']]
    root.mkdir(exist_ok=False)
    assert len(json.loads((roots[0]/'v1.0-trainval/scene.json').read_text())) == 850
    (root/'v1.0-trainval').symlink_to(roots[0]/'v1.0-trainval', target_is_directory=True)
    state = {'initial_used_bytes': a.used_bytes, 'quota_bytes': 150_000_000_000,
             'safety_reserve_bytes': 5*1024**3, 'output_reserve_bytes': 1024**3,
             'buffer_reserve_bytes': 64*1024**2, 'retained_bytes': 0,
             'inflight_bytes': 0, 'peak_incremental_payload_bytes': 0,
             'compressed_archive_disk_bytes': 0, 'reused_files': 0, 'reused_bytes': 0}
    estimate = json.loads((a.plan/'storage-plan.json').read_text())['retained_expected_bytes']
    assert a.used_bytes + estimate + sum(state[k] for k in ['safety_reserve_bytes','output_reserve_bytes','buffer_reserve_bytes']) < state['quota_bytes']
    paths = dict(wanted)
    for name in list(wanted):
        for existing_root in roots:
            existing = existing_root/name
            if existing.is_file():
                assert existing.stat().st_size > 0
                target = root/name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.symlink_to(existing)
                state['reused_files'] += 1
                state['reused_bytes'] += existing.stat().st_size
                del wanted[name]
                break
    print('CAPACITY_AND_REUSE', json.dumps(state), 'pending',len(wanted),flush=True)
    write_json(a.output/'start.json', state)
    archive_reports = []
    journal = (a.output/'acquired-files.jsonl').open('x', buffering=1)
    def acquire(index):
        name = f'v1.0-trainval{index:02d}_keyframes.tgz'
        for attempt in range(2):
            reader = None
            try:
                start = time.time(); matched = 0
                with urllib.request.urlopen(BASE+name, timeout=90) as raw:
                    reader = Reader(raw)
                    with tarfile.open(fileobj=reader, mode='r|gz', bufsize=1024**2) as archive:
                        for member in archive:
                            relative = member.name.removeprefix('./')
                            with LOCK:
                                if not wanted: break
                                needed = relative in wanted
                            if not needed: continue
                            assert member.isfile() and not Path(relative).is_absolute() and '..' not in Path(relative).parts
                            dest = root/relative; dest.parent.mkdir(parents=True, exist_ok=True)
                            temporary = dest.with_name(dest.name+'.ocamo200.part')
                            with LOCK:
                                peak = state['retained_bytes']+state['inflight_bytes']+member.size
                                assert state['initial_used_bytes']+peak+state['safety_reserve_bytes']+state['output_reserve_bytes']+state['buffer_reserve_bytes'] <= state['quota_bytes'], 'Selected members exceed existing storage budget; no resize/deletion allowed'
                                assert relative in wanted and not dest.exists()
                                state['inflight_bytes'] += member.size
                                state['peak_incremental_payload_bytes'] = max(state['peak_incremental_payload_bytes'], peak)
                            digest = hashlib.sha256(); count = 0
                            try:
                                with archive.extractfile(member) as source, temporary.open('xb') as output:
                                    for block in iter(lambda:source.read(1024**2), b''):
                                        output.write(block); digest.update(block); count += len(block)
                                assert count == member.size
                                temporary.rename(dest)
                                with LOCK:
                                    state['inflight_bytes'] -= member.size
                                    state['retained_bytes'] += member.size
                                    del wanted[relative]
                                    journal.write(json.dumps({'path':relative,'bytes':member.size,'sha256':digest.hexdigest(),'archive':name})+'\n')
                                    matched += 1
                                    if len(wanted)%500 == 0:
                                        write_json(a.output/'progress.json',dict(state,remaining_files=len(wanted)))
                                        print('ACQUIRED',name,'remaining',len(wanted),'retained',state['retained_bytes'],flush=True)
                            except Exception:
                                with LOCK: state['inflight_bytes'] -= member.size
                                if temporary.exists(): temporary.unlink()  # Only this task's incomplete new member.
                                raise
                report = {'archive':name,'attempt':attempt+1,'compressed_bytes_read':reader.count,
                          'matched_files':matched,'seconds':time.time()-start,'whole_archive_checksum_claim':False}
                with LOCK: archive_reports.append(report); print('ARCHIVE',json.dumps(report),flush=True)
                return
            except (OSError,EOFError,tarfile.TarError) as e:
                with LOCK: print('ARCHIVE_ERROR',name,attempt+1,type(e).__name__,str(e),flush=True)
                if reader:
                    with LOCK: archive_reports.append({'archive':name,'attempt':attempt+1,'compressed_bytes_read':reader.count,'error':type(e).__name__})
                if attempt == 1: raise
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        for _ in pool.map(acquire, range(1,11)): pass
    journal.close()
    assert not wanted, 'Requested physical files not found in official keyframe archives'
    assert all((root/name).is_file() for name in paths)
    final = dict(state, status='ACQUIRED', selected_scenes=200, requested_sensor_files=len(paths),
                 archives=archive_reports, compressed_bytes_read=sum(r['compressed_bytes_read'] for r in archive_reports),
                 missing_files=0, dataset_root=str(root), allocation_sha256=hashlib.sha256((a.plan/'allocation.json').read_bytes()).hexdigest())
    write_json(a.output/'complete.json', final)
    print('ACQUISITION_COMPLETE', json.dumps(final), flush=True)


if __name__ == '__main__':
    main()
