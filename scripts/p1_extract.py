"""Usage: python scripts/p1_extract.py ../recordings. Accept ID-named files and check inputs."""
from core import RAW, table, extract, prepare
from pathlib import Path
import argparse, hashlib
import numpy as np

def run(base):
    rows=table(); idx={r['id']:r for r in rows}
    clips=sorted(p for p in base.rglob('*') if p.is_file() and not p.name.startswith('.') and p.suffix.lower() in ('.mp4','.avi','.mkv','.mov','.webm','.m4v'))
    RAW.mkdir(parents=True,exist_ok=True)
    seen=set(); ids=set()
    for path in clips:
        k=path.stem.upper()
        if k not in idx or k in ids:raise ValueError('Unknown or repeated ID: '+path.name)
        with open(path,'rb') as f: d=hashlib.file_digest(f,'sha256').hexdigest()
        if d in seen:raise ValueError('Duplicate source video: '+path.name)
        seen.add(d);ids.add(k)
    if not clips: raise ValueError('No videos in '+str(base))
    for path in clips:
        k=path.stem.upper()
        z=extract(path,float(idx[k]['center_sec']))
        try:feat,qa=prepare(z)
        except ValueError as e: raise ValueError(k+': '+str(e)) from e
        print(k,qa,flush=True)
        np.savez_compressed(RAW/(k+'.npz'),**z)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path)
    run(p.parse_args().folder)
