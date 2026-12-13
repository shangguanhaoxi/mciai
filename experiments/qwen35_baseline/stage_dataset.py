"""Stage only paired image data and existing manifest/splits into Colab local storage."""
import argparse
import csv
import hashlib
import json
import os
import shutil
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

def copy_file(src,dst):
    dst.parent.mkdir(parents=True,exist_ok=True)
    tmp=dst.with_name(dst.name+".part")
    # Always compare file size; a completed copy is atomic.
    size=src.stat().st_size
    if size<=0:
        raise ValueError(f"Empty source: {src}")
    if dst.is_file() and dst.stat().st_size==size:
        return size
    shutil.copyfile(src,tmp)
    if tmp.stat().st_size!=size:
        raise IOError(f"Copy size mismatch: {src}")
    os.replace(tmp,dst)
    return size

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--source-manifest",type=Path,default=Path("/content/drive/MyDrive/data/experiments/qwen35_baseline/data_manifest/manifest.csv"))
    p.add_argument("--source-splits",type=Path,default=Path("/content/drive/MyDrive/data/experiments/qwen35_baseline/data_manifest/splits.json"))
    p.add_argument("--output-dir",type=Path,default=Path("/content/mciai_dataset"))
    p.add_argument("--workers",type=int,default=4)
    a=p.parse_args()
    if a.workers<1:
        raise ValueError("workers must be positive")
    root=a.output_dir.resolve()
    if root==Path("/content") or Path("/content") not in root.parents or root==Path("/content/drive") or Path("/content/drive") in root.parents:
        raise ValueError("Output must be a dedicated local directory below /content, not Drive")
    root.mkdir(parents=True,exist_ok=True)
    manifest_bytes=a.source_manifest.read_bytes()
    split_bytes=a.source_splits.read_bytes()
    fingerprint=hashlib.sha256(manifest_bytes+b"\0"+split_bytes).hexdigest()
    marker=root/"source_fingerprint.txt"
    if marker.exists() and marker.read_text().strip()!=fingerprint:
        raise RuntimeError("Source manifest/splits changed. Choose a new --output-dir.")
    if not marker.exists() and any(root.iterdir()):
        raise RuntimeError("Output directory is not empty and has no source fingerprint")
    marker.write_text(fingerprint)
    import io
    reader=csv.DictReader(io.StringIO(manifest_bytes.decode("utf-8-sig")))
    fields=reader.fieldnames
    rows=list(reader)
    if not rows or not fields or not {"case_id","image_path","volume_path"}.issubset(fields):
        raise ValueError("Invalid manifest")
    ids=[r["case_id"] for r in rows]
    if len(set(ids))!=len(ids):
        raise ValueError("Duplicate case IDs")
    json.loads(split_bytes)
    def stage(r):
        case=r["case_id"]
        import re
        if not re.fullmatch(r"[A-Za-z0-9_-]+", case) or case in {".", ".."}:
            raise ValueError(f"Unsafe case ID: {case}")
        b=Path(r["volume_path"])
        c=Path(r["image_path"])
        if b.name!=case+".nrrd" or not c.name.startswith("CDFI_") or c.suffix.lower()!=".png" or b.parent!=c.parent:
            raise ValueError(f"Unexpected paired image paths for {case}")
        target=root/"images"/case
        print(f"[copy] case={case}",flush=True)
        n=copy_file(b,target/b.name)+copy_file(c,target/c.name)
        row=dict(r)
        row["volume_path"]=str(target/b.name)
        row["image_path"]=str(target/c.name)
        return row,n
    start=time.monotonic()
    staged=[]
    total=0
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        for i,(row,n) in enumerate(pool.map(stage,rows),1):
            staged.append(row)
            total+=n
            print(f"[dataset] {i}/{len(rows)} {total/2**20:.1f} MiB",flush=True)
    # Strictly validate local decoded images before publishing local manifest.
    from dual_image_io import audit_images
    audit_images(staged)
    tmp=root/"manifest.csv.part"
    with tmp.open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        writer.writerows(staged)
    os.replace(tmp,root/"manifest.csv")
    tmp=root/"splits.json.part"
    tmp.write_bytes(split_bytes)
    os.replace(tmp,root/"splits.json")
    print(f"[ready] {len(staged)} cases, {total/2**20:.1f} MiB, {time.monotonic()-start:.1f}s",flush=True)
    print(root/"manifest.csv",flush=True)
    print(root/"splits.json",flush=True)

if __name__=="__main__":
    main()
