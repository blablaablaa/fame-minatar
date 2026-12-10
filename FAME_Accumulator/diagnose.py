#!/usr/bin/env python3
"""Read diagnostics and list evidence; does not assign an unproven failure cause."""
import argparse,json
from pathlib import Path
import pandas as pd
from fame_server.plots import plot_run
from fame_server.report import aggregate
from fame_server.envs import GAMES

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-dir',required=True);a=p.parse_args();root=Path(a.run_dir).resolve()
    if not (root/'evaluation/evaluation_summary.csv').exists():p.error('No evaluation saved yet; run evaluate.py first')
    plot_run(root);ev=pd.read_csv(root/'evaluation/evaluation_summary.csv')
    rows=[]
    for game in GAMES:
        x=ev[ev.game==game].pivot(index='task',columns='stage',values='mean_return')
        for task,r in x.iterrows():
            rows.append(dict(game=game,completed_task=int(task)+1,fast_end=r.get('fast_end'),
                meta_before=r.get('meta_before'),meta_after=r.get('meta_after'),
                distillation_change=r.get('meta_after')-r.get('meta_before'),
                meta_minus_fast=r.get('meta_after')-r.get('fast_end')))
    report=pd.DataFrame(rows);report.to_csv(root/'evaluation/diagnosis.csv',index=False)
    print(report.to_string(index=False));print('\nTask 1 has no meta update by the inherited training logic.')
    print('A weak fast_end score indicates an acquisition/policy issue at that point; a later meta drop locates retention/distillation loss. These comparisons do not establish a causal explanation by themselves.')
    aggregate(root.parent)
if __name__=='__main__':main()
