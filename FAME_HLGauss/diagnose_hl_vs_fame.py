#!/usr/bin/env python3
"""Read-only, matched FAME/HL-Gauss diagnostics. Place beside FAME_HLGauss/run.py.

report: existing task evaluations and training logs (standard library only).
checkpoints: common-state action agreement and cloned-state greedy-policy returns.
all: both. No training and no writes to the supplied run directories.
"""
import argparse
import copy
import csv
import itertools
import json
import math
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path

GAMES = ['breakout', 'space_invaders', 'freeway']
REF = dict(zip(GAMES, [12.7, 30.9, 3.04]))
TRAIN_KEYS = ['seq','seed','t_steps','switch','warmstep','detection_step',
              'size_fast2meta','size_meta','epoch_meta','batch_size','lr1','lr2',
              'lambda_reg','use_ttest','reset','gamma','epsilon','seed_action_space']


def read_csv(path):
    with Path(path).open(newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def finite(value):
    try:
        x = float(value)
        return x if math.isfinite(x) else None
    except (ValueError, TypeError):
        return None


def mean(xs):
    xs = [x for x in xs if x is not None]
    return statistics.mean(xs) if xs else None


def discover(root, requested):
    root = Path(root).expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f'Run root does not exist: {root}')
    out = {}
    for path in sorted(root.rglob('config.json')):
        cfg = json.loads(path.read_text())
        tr = cfg.get('training', {})
        if 'seq' not in tr or 'seed' not in tr:
            continue
        pair = (int(tr['seq']), int(tr['seed']))
        if pair not in requested:
            continue
        if pair in out:
            raise ValueError(f'Multiple runs for {pair} under {root}; use a narrower root')
        if not (path.parent / 'COMPLETE.json').is_file():
            raise ValueError(f'Run is not COMPLETE: {path.parent}')
        out[pair] = (path.parent, cfg)
    missing = requested - out.keys()
    if missing:
        raise ValueError(f'Missing requested sequence/seed pairs {sorted(missing)} under {root}')
    return out


def validate_pair(base, hl):
    b, h = base[1], hl[1]
    differences = [k for k in TRAIN_KEYS
                   if b['training'].get(k) != h['training'].get(k)]
    if b.get('evaluation') != h.get('evaluation'):
        differences.append('evaluation protocol')
    if differences:
        raise ValueError('Unmatched comparison: ' + ', '.join(differences))
    for label, cfg in [('baseline', b), ('HL-Gauss', h)]:
        if cfg.get('scale', {}).get('mode') != 'none':
            raise ValueError(f'{label} is scaled; expected unscaled original versus HL-Gauss')
    if b['training'].get('value_config', {}).get('loss', 'mse') != 'mse':
        raise ValueError('Baseline must use scalar MSE for this comparison')
    if h['training'].get('value_config', {}).get('loss') != 'hl_gauss':
        raise ValueError('HL root does not contain HL-Gauss runs')


def boundary_report(runs, out):
    boundaries, curves, logs, finals = [], [], [], []
    for pair, methods in runs.items():
        for method, (root, cfg) in methods.items():
            table = read_csv(root / 'evaluation/evaluation_summary.csv')
            lookup = {(int(r['task']), r['game'], r['stage']): r for r in table}
            task_games = {int(r['task']): r['trained_game'] for r in table}
            for task, trained in sorted(task_games.items()):
                for game in GAMES:
                    def score(stage):
                        return finite(lookup[(task, game, stage)]['mean_return'])
                    fast, before, after = map(score, ['fast_end','meta_before','meta_after'])
                    row = dict(seq=pair[0], seed=pair[1], method=method, task=task,
                               task_number=task+1, trained_game=trained, game=game,
                               is_current_game=int(trained == game), meta_fitted=int(task > 0),
                               fast_end=fast, meta_before=before, meta_after=after,
                               integration_change=None if task == 0 else after-before,
                               meta_minus_fast=after-fast,
                               later_meta_change=None if task == 0 else before-finite(
                                   lookup[(task-1,game,'meta_after')]['mean_return']))
                    boundaries.append(row)
                    for stage in ['fast_end','meta_before','meta_after']:
                        curves.append(dict(seq=pair[0], seed=pair[1], method=method,
                            task=task, game=game, stage=stage, raw_return=score(stage),
                            normalized_percent=100*score(stage)/REF[game]))
            final_task = max(task_games)
            for game in GAMES:
                value = finite(lookup[(final_task,game,'meta_after')]['mean_return'])
                finals.append(dict(seq=pair[0],seed=pair[1],method=method,game=game,
                                   raw_return=value,normalized_percent=100*value/REF[game]))
            td_path = root/'logs/td.csv'
            if td_path.exists():
                td = read_csv(td_path)
                fields = ['loss_raw','td_rms','value_grad_norm','bc_grad_norm',
                          'gradient_cosine','adam_update_norm','scale','label_entropy',
                          'value_kl','target_clip_fraction',
                          'cumulative_target_clip_fraction','encoding_abs_bias']
                for game in GAMES:
                    rows = [r for r in td if r.get('game') == game]
                    for field in fields:
                        values = [finite(r.get(field)) for r in rows]
                        values = [v for v in values if v is not None]
                        if values:
                            logs.append(dict(seq=pair[0],seed=pair[1],method=method,game=game,
                                metric=field,sampled_updates=len(values),mean=mean(values),
                                median=statistics.median(values),maximum=max(values)))
    paired = []
    for row in boundaries:
        if row['method'] != 'hl_gauss':
            continue
        b = next(x for x in boundaries if x['method']=='baseline' and all(
            x[k]==row[k] for k in ['seq','seed','task','game']))
        paired.append(dict(seq=row['seq'],seed=row['seed'],task=row['task'],
            trained_game=row['trained_game'],game=row['game'],
            is_current_game=row['is_current_game'],
            fast_gain=row['fast_end']-b['fast_end'],
            meta_before_gain=row['meta_before']-b['meta_before'],
            meta_after_gain=row['meta_after']-b['meta_after'],
            integration_gain_difference=None if row['task']==0 else
                row['integration_change']-b['integration_change']))
    summaries = []
    for game in GAMES:
        b = [r for r in finals if r['method']=='baseline' and r['game']==game]
        h = [r for r in finals if r['method']=='hl_gauss' and r['game']==game]
        summaries.append(dict(game=game,n_training_pairs=len(b),
            baseline_raw=mean([r['raw_return'] for r in b]),
            hl_raw=mean([r['raw_return'] for r in h]),
            baseline_normalized=mean([r['normalized_percent'] for r in b]),
            hl_normalized=mean([r['normalized_percent'] for r in h])))
    for r in summaries:
        r['gain_pp'] = r['hl_normalized']-r['baseline_normalized']
    for name, rows in [('boundary_scores',boundaries),('paired_boundary_gains',paired),
                       ('evaluation_curves',curves),('training_log_summary',logs),
                       ('final_scores',finals),('final_summary',summaries)]:
        write_csv(out/f'{name}.csv',rows)
    lines = ['# HL-Gauss versus reproduced FAME', '',
        '| Game | Baseline raw | HL raw | Normalized gain (pp) |',
        '|---|---:|---:|---:|']
    lines += [f"| {r['game']} | {r['baseline_raw']:.4f} | {r['hl_raw']:.4f} | {r['gain_pp']:+.2f} |" for r in summaries]
    lines += ['',f"Mean normalized baseline: {mean([r['baseline_normalized'] for r in summaries]):.2f}%.",
              f"Mean normalized HL-Gauss: {mean([r['hl_normalized'] for r in summaries]):.2f}%.",
              '', '## Last acquisition and consolidation on each game', '',
              '| Seq/seed | Game | Task | Fast gain | Meta gain |',
              '|---|---|---:|---:|---:|']
    for pair in runs:
        for game in GAMES:
            candidates=[r for r in paired if (r['seq'],r['seed'])==pair
                        and r['trained_game']==game and r['game']==game]
            if not candidates:
                continue
            r=max(candidates,key=lambda x:x['task'])
            lines.append(f"| {pair[0]}/{pair[1]} | {game} | {r['task']+1} | {r['fast_gain']:+.3f} | {r['meta_after_gain']:+.3f} |")
    lines += ['', '## Reading the outputs', '',
        '- fast_gain compares fast policies BEFORE meta integration.',
        '- meta_after_gain compares post-integration meta policies.',
        '- integration_change = meta_after minus meta_before; meta_minus_fast is a different comparison.',
        '- later_meta_change compares pre-integration meta with the preceding post-integration meta.',
        '  The meta policy is normally frozen during fast training, so this is a consistency check, not a direct forgetting metric.',
        '- First-task meta fitting is skipped in the inherited code; its integration_change is intentionally blank.',
        '- evaluation_curves.csv includes all games at all boundaries: track meta_after across later tasks for retention.',
        '- Log statistics summarize SAMPLED updates. Missing fields remain absent; zeros are not invented.',
        '- CE loss magnitudes and MSE loss magnitudes are not directly comparable.',
        '- Different sequence/seed pairs are paired replications, not fixed-sequence seed replication.',
        '- These results locate improvements; they do not prove reward scale is the cause.', '']
    (out/'REPORT.md').write_text('\n'.join(lines))
    print('\n'.join(lines[:11]),flush=True)


def choose_tasks(root, tokens):
    rows = read_csv(root/'evaluation/evaluation_summary.csv')
    mapping = {int(r['task']): r['trained_game'] for r in rows}
    if tokens == ['last-per-game']:
        return sorted({max(t for t,g in mapping.items() if g==game)
                       for game in GAMES if game in mapping.values()})
    if tokens == ['last-freeway']:
        return [max(t for t,g in mapping.items() if g=='freeway')]
    if tokens == ['all']:
        return sorted(mapping)
    try:
        tasks = sorted({int(t) for t in tokens})
    except ValueError:
        raise ValueError('--tasks: use last-per-game, last-freeway, all, or zero-based task numbers')
    if not tasks or any(t not in mapping for t in tasks):
        raise ValueError('Requested task is absent from saved evaluations')
    return tasks


def checkpoint_diagnostics(runs, args, out):
    import numpy as np
    import torch
    package = Path(args.package_root).expanduser().resolve()
    if not (package/'fame_server/value_learning.py').is_file():
        raise ValueError('--package-root must point to the FAME_HLGauss package')
    sys.path.insert(0,str(package))
    from fame_server.envs import make_env
    from fame_server.evaluation import load_checkpoint
    from fame_server.value_learning import model_from_bundle
    torch.set_num_threads(args.threads)
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        raise ValueError('CUDA unavailable; use an allocated GPU or --device cpu')
    agreements, calibration = [], []
    state_metadata = []

    def tensor(obs):
        return torch.as_tensor(np.stack([np.moveaxis(x,2,0) for x in obs]),
                               dtype=torch.float32,device=args.device)

    def predict(model, observations):
        with torch.inference_mode():
            return model(tensor(observations).contiguous()).cpu().numpy()

    def branch_return(model, snapshots, gamma, branch_seed):
        # Clone complete environments, including hidden game timers and sticky-action state.
        branches=[]
        for anchor, snap in enumerate(snapshots):
            for rep in range(args.repeats):
                e=copy.deepcopy(snap)
                if e.game.random is not e.game.env.random:
                    raise RuntimeError('Unexpected MinAtar RNG alias; cannot safely reseed cloned states')
                # Same future RNG seeds for both methods; independent replicates at a fixed state.
                e.game.random.seed((branch_seed+anchor*1009+rep*9176) % (2**32))
                branches.append(e)
        total=np.zeros(len(branches));discount=np.ones(len(branches))
        active=np.ones(len(branches),dtype=bool);length=np.zeros(len(branches),dtype=int)
        for _ in range(args.horizon):
            ids=np.flatnonzero(active)
            if not len(ids):
                break
            observations=[branches[i].game.state().copy() for i in ids]
            actions=predict(model,observations).argmax(1)
            for idx,action in zip(ids,actions):
                _,reward,done,_=branches[idx].step(int(action))
                if args.reward_bound is not None and abs(float(reward))>args.reward_bound+1e-9:
                    raise ValueError('Observed reward exceeds supplied --reward-bound')
                total[idx]+=discount[idx]*float(reward)
                discount[idx]*=gamma;length[idx]+=1
                active[idx]=not done
        for e in branches:
            e.close()
        return (total.reshape(-1,args.repeats),active.reshape(-1,args.repeats),
                discount.reshape(-1,args.repeats),length.reshape(-1,args.repeats))

    for pair, methods in runs.items():
        tasks=choose_tasks(methods['baseline'][0],args.tasks)
        for task in tasks:
            print(f'Loading seq{pair[0]} seed{pair[1]} task{task+1} checkpoints',flush=True)
            models={};bundles={}
            for method,(root,cfg) in methods.items():
                pre=load_checkpoint(root/f'checkpoints/task_{task:02d}_pre.pt')
                post=load_checkpoint(root/f'checkpoints/task_{task:02d}_post.pt')
                for bundle in [pre,post]:
                    if (bundle['seq'],bundle['seed'],bundle['task']) != (*pair,task):
                        raise ValueError('Checkpoint metadata does not match its run/task')
                if pre['game']!=post['game']:
                    raise ValueError('Pre/post checkpoints disagree about the trained game')
                bundles[method]=post
                for stage,bundle,key in [('fast',post,'fast'),('meta_before',pre,'meta'),('meta_after',post,'meta')]:
                    models[f'{method}/{stage}']=model_from_bundle(bundle,key,args.device).eval()
            if bundles['baseline']['game']!=bundles['hl_gauss']['game']:
                raise ValueError('Methods trained different games at the selected boundary')
            gamma=methods['baseline'][1]['training']['gamma']
            trained=bundles['baseline']['game']
            for game_id,game in enumerate(GAMES):
                print(f'  Collecting shared state pool: {game}',flush=True)
                # Balanced pool: identical observations supplied to all six policies.
                obs_pool=[];snapshots=[];sources=[]
                collectors=['baseline/fast','hl_gauss/fast','baseline/meta_after','hl_gauss/meta_after']
                for source in collectors:
                    env=make_env(pair[0],game_id,args.state_seed,evaluation=True)
                    obs=env.reset();age=0
                    for step in range(args.pool_steps):
                        obs_pool.append(obs.copy());sources.append(source)
                        if game==trained:
                            snapshots.append(copy.deepcopy(env))
                        action=int(predict(models[source],[obs])[0].argmax())
                        obs,_,done,_=env.step(action);age+=1
                        if done or age>=300:
                            obs=env.reset();age=0
                    env.close()
                predictions={}
                for name,model in models.items():
                    chunks=[predict(model,obs_pool[i:i+256])
                            for i in range(0,len(obs_pool),256)]
                    predictions[name]=np.concatenate(chunks).argmax(1)
                for source in ['pooled']+collectors:
                    mask=np.ones(len(obs_pool),dtype=bool) if source=='pooled' else np.array(sources)==source
                    for left,right in itertools.combinations(models,2):
                        agreements.append(dict(seq=pair[0],seed=pair[1],task=task,game=game,
                            trained_game=trained,pool_source=source,n_states=int(mask.sum()),
                            model_a=left,model_b=right,
                            agreement=float(np.mean(predictions[left][mask]==predictions[right][mask]))))
                state_metadata.append(dict(seq=pair[0],seed=pair[1],task=task,game=game,
                                           states=len(obs_pool),collectors=collectors))
                if game != trained:
                    continue
                # Stratify anchors over each collection policy, without selecting by outcomes.
                rng=np.random.default_rng(args.state_seed+pair[0]*100+task)
                per_source=args.anchors//len(collectors)
                indices=[]
                for source in collectors:
                    candidates=np.flatnonzero(np.array(sources)==source)
                    indices.extend(rng.choice(candidates,size=per_source,replace=False).tolist())
                chosen=[snapshots[i] for i in indices]
                observations=[obs_pool[i] for i in indices]
                for method in methods:
                    model=models[f'{method}/fast']
                    qs=predict(model,observations)
                    actions=qs.argmax(1);selected=qs[np.arange(len(qs)),actions]
                    returns,truncated,discount,length=branch_return(
                        model,chosen,gamma,args.state_seed+task*100003+pair[0]*7919)
                    for j,idx in enumerate(indices):
                        mc=float(returns[j].mean())
                        tail=None if args.reward_bound is None else float(np.mean(
                            truncated[j]*discount[j]*args.reward_bound/(1-gamma)))
                        calibration.append(dict(seq=pair[0],seed=pair[1],task=task,game=game,
                            method=method,anchor=j,pool_source=sources[idx],action=int(actions[j]),
                            selected_q=float(selected[j]),mc_truncated_return=mc,
                            q_minus_mc=float(selected[j])-mc,
                            mc_standard_error=float(returns[j].std(ddof=1)/math.sqrt(args.repeats)),
                            repeats=args.repeats,horizon=args.horizon,
                            truncation_fraction=float(truncated[j].mean()),
                            mean_rollout_length=float(length[j].mean()),
                            absolute_tail_bound=tail,
                            semantics='greedy-policy finite-horizon discounted return; not optimal Q'))
                    print(f'Calibration seq{pair[0]} seed{pair[1]} task{task+1} {game} {method}: '
                          f'Q={selected.mean():.3f}, MC={returns.mean():.3f}, '
                          f'truncated={truncated.mean():.1%}',flush=True)
                del snapshots
            del models,bundles
            # Save after each boundary so a long diagnostic has useful checkpoints.
            write_csv(out/'action_agreement.csv',agreements)
            write_csv(out/'value_calibration.csv',calibration)
            (out/'state_pools.json').write_text(json.dumps(state_metadata,indent=2))
    summary=[]
    for method in ['baseline','hl_gauss']:
        for game in GAMES:
            rows=[r for r in calibration if r['method']==method and r['game']==game]
            if rows:
                residual=[r['q_minus_mc'] for r in rows]
                summary.append(dict(method=method,game=game,anchors=len(rows),
                    mean_q=mean([r['selected_q'] for r in rows]),
                    mean_mc=mean([r['mc_truncated_return'] for r in rows]),
                    bias=mean(residual),mae=mean([abs(x) for x in residual]),
                    rmse=math.sqrt(mean([x*x for x in residual])),
                    truncation_fraction=mean([r['truncation_fraction'] for r in rows])))
    write_csv(out/'calibration_summary.csv',summary)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--baseline-root',required=True)
    ap.add_argument('--hl-root',required=True)
    ap.add_argument('--out',required=True,help='Fresh output directory; never a training-run directory')
    ap.add_argument('--mode',choices=['report','checkpoints','all'],default='all')
    ap.add_argument('--runs',nargs='+',default=['0:1','2:2','4:3'])
    ap.add_argument('--package-root',default=str(Path(__file__).resolve().parent))
    ap.add_argument('--device',default='cpu')
    ap.add_argument('--threads',type=int,default=1)
    ap.add_argument('--tasks',nargs='+',default=['last-per-game'])
    ap.add_argument('--pool-steps',type=int,default=128,help='States collected per policy per game')
    ap.add_argument('--anchors',type=int,default=8,help='Multiple of 4; balanced across four source policies')
    ap.add_argument('--repeats',type=int,default=4)
    ap.add_argument('--horizon',type=int,default=1024)
    ap.add_argument('--state-seed',type=int,default=20261210)
    ap.add_argument('--reward-bound',type=float,default=None,
                    help='Optional VERIFIED upper bound on absolute one-step reward for a tail-error bound')
    args=ap.parse_args()
    try:
        pairs={tuple(map(int,s.split(':'))) for s in args.runs}
        if any(len(p)!=2 or not 0<=p[0]<30 or p[1]<0 for p in pairs):
            raise ValueError('Invalid --runs; expected sequence:seed pairs')
        if args.threads<1 or args.pool_steps<1 or args.repeats<2 or args.horizon<1:
            raise ValueError('Invalid diagnostic budget')
        if args.anchors<4 or args.anchors%4 or args.anchors//4>args.pool_steps:
            raise ValueError('--anchors must be a multiple of 4, between 4 and 4*pool-steps')
        if not 0<=args.state_seed<2**32:
            raise ValueError('state-seed must fit a uint32')
        if args.reward_bound is not None and (not math.isfinite(args.reward_bound) or args.reward_bound<=0):
            raise ValueError('reward-bound must be finite and positive')
        b=discover(args.baseline_root,pairs);h=discover(args.hl_root,pairs)
        runs={p:dict(baseline=b[p],hl_gauss=h[p]) for p in sorted(pairs)}
        for p,methods in runs.items():
            validate_pair(methods['baseline'],methods['hl_gauss'])
            gamma=methods['baseline'][1]['training']['gamma']
            if not 0<=gamma<1:
                raise ValueError('Expected 0<=gamma<1')
            if args.mode!='report':
                for root,cfg in methods.values():
                    for task in choose_tasks(root,args.tasks):
                        for stage in ['pre','post']:
                            path=root/f'checkpoints/task_{task:02d}_{stage}.pt'
                            if not path.is_file():
                                raise ValueError(f'Missing checkpoint: {path}. Use original server runs, '
                                                 'not results-only ZIPs; --mode report needs no checkpoints.')
        out=Path(args.out).expanduser().resolve()
        if out.exists() and any(out.iterdir()):
            raise ValueError('Output directory is nonempty; choose a fresh --out')
        for methods in runs.values():
            for root,cfg in methods.values():
                if out==root or root in out.parents:
                    raise ValueError('Output must be outside input training runs')
        if args.mode!='report':
            # Fail before creating any output when runtime dependencies are unavailable.
            import torch
            import numpy
        out.mkdir(parents=True,exist_ok=True)
        manifest=dict(created_utc=datetime.now(timezone.utc).isoformat(),arguments=vars(args),
            inputs=[dict(seq=p[0],seed=p[1],method=m,path=str(v[0]))
                    for p,methods in runs.items() for m,v in methods.items()],
            limitations=['No causal reward-scale claim.',
                'Scalar MSE versus HL changes both head and loss; head-matched MSE is a separate training control.',
                'Meta logits are not Q-values; only fast networks receive value calibration.',
                'MC uses each frozen fast greedy policy, whereas training uses epsilon-greedy behavior.',
                'Finite-horizon MC without a supplied verified reward bound has unquantified truncation bias.',
                'MC replicates quantify rollout variation, not independent training variation.',
                'Shared observations can alias different hidden states; rollouts clone full underlying state.'])
        (out/'diagnostic_config.json').write_text(json.dumps(manifest,indent=2))
        if args.mode in ['report','all']:
            boundary_report(runs,out)
        if args.mode in ['checkpoints','all']:
            checkpoint_diagnostics(runs,args,out)
        (out/'COMPLETE.json').write_text(json.dumps({'status':'complete','mode':args.mode}))
        print(f'\nFinished. Outputs: {out}',flush=True)
    except (ValueError,FileNotFoundError,ImportError) as exc:
        ap.exit(2,f'ERROR: {exc}\n')


if __name__=='__main__':
    main()
