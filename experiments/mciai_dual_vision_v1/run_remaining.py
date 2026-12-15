"""Run remaining Fold-0 experiments, one process at a time on one GPU."""
import argparse,json,subprocess,sys
from pathlib import Path
import pandas as pd
import yaml
HERE=Path(__file__).resolve().parent
GROUPS=('C','D1','D2','D3')
REQUIRED=('best.pt','last.pt','history.csv','metrics.json','val_predictions.csv','test_predictions.csv','test_patient.csv')

def complete(out,group):
    try:
        status=json.loads((out/'status.json').read_text())
        if status.get('status')!='completed' or status.get('phase')!='evaluation':return False
        if not all((out/f).is_file() and (out/f).stat().st_size>0 for f in REQUIRED):return False
        if group.startswith('D') and not (out/'aux_metrics.csv').is_file():return False
        metrics=json.loads((out/'metrics.json').read_text())
        return metrics['test_patient']['n']==77 and metrics['test_exam']['n']==80 and 1<=metrics['best_epoch']<=30
    except (OSError,ValueError,KeyError):return False

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data-root',type=Path,default=Path('/content/mciai_dataset'))
    p.add_argument('--groups',nargs='+',choices=GROUPS,default=list(GROUPS))
    p.add_argument('--smoke-only',action='store_true')
    args=p.parse_args()
    assert len(set(args.groups))==len(args.groups)
    configs={g:yaml.safe_load((HERE/g/'config.yaml').read_text()) for g in args.groups}
    def output(g):
        c=configs[g];return args.data_root/c['output_root']/g/'fold_0'/f"seed_{c['seed']}"
    def run(g,mode,*flags):
        print(f'=== {g}: {mode} ===',flush=True)
        cmd=[sys.executable,'-u',str(HERE/'C/train.py'),'--config',str(HERE/g/'config.yaml'),'--data-root',str(args.data_root),'--mode',mode,*flags]
        subprocess.run(cmd,check=True)
    # Validate all unfinished configurations before committing to long runs.
    for g in args.groups:
        out=output(g)
        if complete(out,g):print(f'{g}: already evaluated, skip',flush=True);continue
        run(g,'smoke')
    if args.smoke_only:return
    for g in args.groups:
        out=output(g)
        if complete(out,g):continue
        run(g,'train',*(['--resume'] if (out/'last.pt').is_file() else []))
        run(g,'evaluate')
        if not complete(out,g):raise RuntimeError(f'{g}: incomplete evaluation artifacts')
    print('All requested groups completed',flush=True)

if __name__=='__main__':main()
