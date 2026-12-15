"""Stage only the additional supervision files, never copy the whole Drive tree."""
import argparse,sys,shutil,os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import pandas as pd

def copy(src,dst):
    if not src.is_file() or src.stat().st_size<=0:raise FileNotFoundError(src)
    dst.parent.mkdir(parents=True,exist_ok=True)
    if dst.is_file() and dst.stat().st_size==src.stat().st_size:return
    tmp=dst.with_name(dst.name+'.part')
    shutil.copyfile(src,tmp)
    if tmp.stat().st_size!=src.stat().st_size:raise IOError(src)
    os.replace(tmp,dst)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--source-root',type=Path,default=Path('/content/drive/MyDrive/data'))
    p.add_argument('--data-root',type=Path,default=Path('/content/mciai_dataset'))
    p.add_argument('--workers',type=int,default=4)
    a=p.parse_args()
    assert Path('/content') in a.data_root.resolve().parents and Path('/content/drive') not in a.data_root.resolve().parents
    df=pd.read_csv(a.data_root/'manifest.csv',dtype={'case_id':str,'patient_id':str})
    assert len(df)==392 and df.case_id.is_unique
    def work(row):
        case=row.case_id
        src=a.source_root/'重新标注_按编号整理'/case/(case+'.seg.nrrd')
        assert Path(row.mask_path).name==src.name and Path(row.mask_path).parent.name==case
        copy(src,a.data_root/'images'/case/src.name)
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        for i,_ in enumerate(pool.map(work,df.itertuples(index=False)),1):
            if i%40==0 or i==len(df):print(f'Masks {i}/{len(df)}',flush=True)
    rel=Path('超声报告文字版本-Gemini/ultrasound_cot_clean_392_v3.json')
    copy(a.source_root/rel,a.data_root/rel)
    print('Auxiliary data staged',flush=True)

if __name__=='__main__':main()
