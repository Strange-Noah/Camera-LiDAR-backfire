"""Root supervisor copies only this pilot's new outputs off ephemeral disk."""
import hashlib,json,os,shutil
from pathlib import Path
SOURCE=Path('/home/bfbaseline/results/online-spatial')
DEST=Path('/workspace/results/ocamo/2026-11-16-online-spatial/e2e/published')

def main():
    if not SOURCE.exists():return
    DEST.mkdir(parents=True,exist_ok=True);copied=0
    for source in SOURCE.rglob('*'):
        if not source.is_file() or source.is_symlink() or source.name.endswith('.part'):continue
        before=source.stat();relative=source.relative_to(SOURCE);target=DEST/relative;target.parent.mkdir(parents=True,exist_ok=True)
        if source.suffix=='.json':
            try:json.loads(source.read_text())
            except (ValueError,OSError):continue
        if target.exists() and target.stat().st_size==before.st_size and target.stat().st_mtime_ns==before.st_mtime_ns:continue
        part=target.with_name(target.name+'.part');shutil.copy2(source,part);after=source.stat()
        if before.st_size!=after.st_size or before.st_mtime_ns!=after.st_mtime_ns:part.unlink();continue
        part.replace(target);copied+=1
    print('PILOT_FILES_PERSISTED',copied,flush=True)

if __name__=='__main__':main()
