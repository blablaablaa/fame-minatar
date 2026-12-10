#!/usr/bin/env python3
"""Evaluate pre/post task checkpoints without training or changing model files."""
import argparse,json,fcntl
from pathlib import Path
from run import configure
from fame_server.evaluation import evaluate_task
from fame_server.plots import plot_run
from fame_server.report import aggregate

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir',required=True);p.add_argument('--device',default='cuda:0')
    p.add_argument('--threads',type=int,default=1);p.add_argument('--tasks',nargs='+',type=int)
    p.add_argument('--eval-seeds',nargs='+',type=int);p.add_argument('--budget',type=int);p.add_argument('--cap',type=int)
    p.add_argument('--replace-evaluation',action='store_true',help='Required to change the saved evaluation protocol; replaces all evaluation outputs')
    a=p.parse_args();configure(a.device,a.threads);root=Path(a.run_dir).resolve()
    with (root/'.run.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('Run is active; wait for it to finish before re-evaluating')
        cfg=json.loads((root/'config.json').read_text());protocol=cfg['evaluation']
        desired=dict(seeds=a.eval_seeds if a.eval_seeds is not None else protocol['seeds'],
            budget=a.budget if a.budget is not None else protocol['budget'],cap=a.cap if a.cap is not None else protocol['cap'])
        if desired['cap']<1 or desired['budget']<desired['cap']:p.error('budget must be >= cap >=1')
        if len(set(desired['seeds']))!=len(desired['seeds']):p.error('Duplicate evaluation seeds')
        if desired!=protocol:
            if not a.replace_evaluation:p.error('Changed protocol requires --replace-evaluation; use a copied run directory if retaining old evaluation')
            if a.tasks:p.error('When changing protocol, evaluate every available task to avoid mixed protocols')
            import shutil
            from fame_server.io_utils import json_write
            if (root/'COMPLETE.json').exists():(root/'COMPLETE.json').unlink()
            shutil.rmtree(root/'evaluation');(root/'evaluation').mkdir()
            cfg['evaluation']=desired;json_write(root/'config.json',cfg)
        tasks=a.tasks if a.tasks is not None else [int(x.stem.split('_')[1]) for x in sorted((root/'checkpoints').glob('task_*_post.pt'))]
        if not tasks:p.error('No completed-task checkpoints found')
        for task in tasks:
            if task not in range(7):p.error('Tasks use zero-based indices 0 through 6')
            evaluate_task(root,task,desired['seeds'],desired['budget'],desired['cap'],a.device)
        plot_run(root)
        if (root/'TRAINING_COMPLETE.json').exists() and all((root/f'evaluation/task_{t:02d}/{s}.json').exists() for t in range(7) for s in ['fast_end','meta_before','meta_after']):
            from fame_server.io_utils import json_write
            json_write(root/'COMPLETE.json',dict(state='complete',tasks=7,evaluation_recovered=True))
            json_write(root/'status.json',dict(state='complete'))
        aggregate(root.parent)
        print(f'Evaluation written to {root / "evaluation"}')
if __name__=='__main__':main()
