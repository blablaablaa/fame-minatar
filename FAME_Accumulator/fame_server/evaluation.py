"""Evaluation only: all policies are greedy, with native rewards and no scaler updates."""
from pathlib import Path
import json, math
import numpy as np
import torch
from .models import CNN
from .value_learning import model_from_bundle
from .envs import make_env,GAMES,REFERENCES
from .io_utils import csv_append, json_write,preserve_rng

def load_checkpoint(path):
    # Own local package checkpoints contain plain metadata and state_dict tensors.
    try:return torch.load(path,map_location='cpu',weights_only=True)
    except TypeError:return torch.load(path,map_location='cpu')

def evaluate_model(model,seq,game_id,seed,budget,cap,device,trace_path=None):
    env=make_env(seq,game_id,seed,evaluation=True)
    obs=env.reset();ret=0.;length=0;returns=[];lengths=[];terminals=0;caps=0
    counts=np.zeros(getattr(model,"num_actions",model.output.out_features),dtype=np.int64)
    qsum=0.;gap_sum=0.;reward_total=0.;nonzero=0;repeat=0;previous=None
    trace=[]
    model.eval()
    with torch.inference_mode():
        for step in range(budget):
            x=torch.tensor(np.moveaxis(obs,2,0),dtype=torch.float32,device=device).unsqueeze(0)
            q=model(x)[0];a=int(q.argmax());counts[a]+=1
            top=q.topk(min(2,q.numel())).values
            gap=float(top[0]-top[-1]);qsum+=float(q.abs().mean());gap_sum+=gap
            repeat+=int(previous==a);previous=a
            obs,r,done,_=env.step(a);r=float(r)
            ret+=r;length+=1;reward_total+=r;nonzero+=int(r!=0)
            if trace_path is not None:
                trace.append((step,a,r,int(done),gap,float(q[a])))
            if done or length>=cap:
                returns.append(ret);lengths.append(length);terminals+=int(done);caps+=int(not done)
                obs=env.reset();ret=0.;length=0
    env.close()
    if trace_path is not None:
        Path(trace_path).parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(trace_path,trace=np.array(trace,dtype=np.float64),
                            columns=np.array(['step','action','reward','done','q_gap','selected_q']))
    probs=counts/max(1,counts.sum());nz=probs[probs>0]
    mean=float(np.mean(returns)) if returns else None
    return dict(output_semantics=getattr(model,'output_semantics','raw_q'),game=GAMES[game_id],eval_seed=int(seed),budget=int(budget),cap=int(cap),
        mean_return=mean,normalized_percent=None if mean is None else 100*mean/REFERENCES[GAMES[game_id]],
        dqn_reference=REFERENCES[GAMES[game_id]],episodes=len(returns),terminal_episodes=terminals,
        capped_segments=caps,episode_returns=returns,episode_lengths=lengths,
        partial_tail_return=ret,total_reward=reward_total,reward_per_step=reward_total/budget,
        nonzero_fraction=nonzero/budget,action_counts=counts.tolist(),
        action_entropy=float(-(nz*np.log(nz)).sum()),repeat_fraction=repeat/max(1,budget-1),
        mean_abs_q=qsum/budget,mean_action_gap=gap_sum/budget)

def evaluate_task(run_dir,task,seeds,budget,cap,device):
    run_dir=Path(run_dir)
    pre=load_checkpoint(run_dir/f'checkpoints/task_{task:02d}_pre.pt')
    post=load_checkpoint(run_dir/f'checkpoints/task_{task:02d}_post.pt')
    outdir=run_dir/f'evaluation/task_{task:02d}';outdir.mkdir(parents=True,exist_ok=True)
    for stage,bundle,key in [('fast_end',post,'fast'),('meta_before',pre,'meta'),('meta_after',post,'meta')]:
        # Re-evaluation overwrites stage JSON, and summary is rebuilt rather than appended twice.
        model=model_from_bundle(bundle,key,device);records=[]
        print(f'[Evaluation task {task+1}/7] {stage}, seeds={seeds}',flush=True)
        for game_id in range(3):
            for seed in seeds:
                row=evaluate_model(model,bundle['seq'],game_id,seed,budget,cap,device,
                    outdir/f'{stage}_{GAMES[game_id]}_seed{seed}_trace.npz')
                row.update(seq=bundle['seq'],train_seed=bundle['seed'],task=task,
                           trained_game=bundle['game'],stage=stage,step=bundle['step'])
                records.append(row)
                print(f'  {GAMES[game_id]} seed={seed}: {row["mean_return"]}',flush=True)
        json_write(outdir/f'{stage}.json',records)
        del model
    summarize_run(run_dir)

def summarize_run(run_dir):
    import pandas as pd
    root=Path(run_dir);rows=[]
    for p in sorted(root.glob('evaluation/task_*/*.json')):
        rows.extend(json.loads(p.read_text()))
    if not rows:return
    detail=pd.DataFrame(rows)
    # Keep raw episode arrays in JSON; tabular summary uses numeric fields.
    simple=detail.drop(columns=['episode_returns','episode_lengths','action_counts'])
    simple.to_csv(root/'evaluation/evaluation_by_seed.csv',index=False)
    grouped=simple.groupby(['seq','train_seed','task','trained_game','stage','game'],as_index=False).agg(
        mean_return=('mean_return','mean'),eval_seed_std=('mean_return','std'),
        normalized_percent=('normalized_percent','mean'),action_entropy=('action_entropy','mean'),
        repeat_fraction=('repeat_fraction','mean'),mean_action_gap=('mean_action_gap','mean'))
    grouped.to_csv(root/'evaluation/evaluation_summary.csv',index=False)
    last=int(simple.task.max())
    final=grouped[(grouped.task==last)&(grouped.stage=='meta_after')]
    final.to_csv(root/'evaluation/latest_scores.csv',index=False)
    # Compatibility: original notebook used evaluation seed 42 only.
    seed42=simple[(simple.task==last)&(simple.stage=='meta_after')&(simple.eval_seed==42)]
    seed42.to_csv(root/'evaluation/latest_seed42.csv',index=False)
    overall=dict(task=last,
        mean_raw_return=float(final.mean_return.mean()),
        mean_dqn_reference_percent=float(final.normalized_percent.mean()),
        seed42_mean_raw=None if seed42.empty else float(seed42.mean_return.mean()),
        seed42_mean_reference_percent=None if seed42.empty else float(seed42.normalized_percent.mean()),
        note='Evaluation-seed variability is not uncertainty over independent training runs.')
    json_write(root/'evaluation/latest_overall.json',overall)
    if last==6 and all((root/f'evaluation/task_06/{s}.json').exists() for s in ['fast_end','meta_before','meta_after']):
        final.to_csv(root/'evaluation/final_scores.csv',index=False)
        seed42.to_csv(root/'evaluation/final_seed42.csv',index=False)
        json_write(root/'evaluation/final_overall.json',overall)
