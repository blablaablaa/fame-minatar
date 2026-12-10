#!/usr/bin/env python3
"""Sequential, independent FAME experiments with checkpoint diagnostics."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse, contextlib, datetime, fcntl, json, platform, subprocess, sys, traceback
from pathlib import Path
import torch
from fame_server.envs import sequence_games
from fame_server.scaling import ScaleConfig
from fame_server.value_learning import ValueConfig
from fame_server.monitor import Monitor
from fame_server.trainer import run_fame_td
from fame_server.io_utils import json_write,working_dir,Tee
from fame_server.evaluation import evaluate_task
from fame_server.plots import plot_run
from fame_server.report import aggregate
import dataclasses

DEFAULT_LOSS='mse'
DEFAULT_ESTIMATOR='forward_accumulator'
DEFAULT_OUTPUT='runs_accumulator_floor01'

FULL=dict(t_steps=3500000,switch=500000,warmstep=50000,detection_step=600,
    size_fast2meta=12000,size_meta=100000,epoch_meta=200,batch_size=64,
    lr1=1e-3,lr2=1e-5,lambda_reg=1.,use_ttest=0,reset=1,gamma=.99,epsilon=.1,
    save_model=True,save=True,verbose=True,scaling_objective='td_only',log_every=1000,
    seed_action_space=True)
SMOKE=dict(t_steps=2100,switch=300,warmstep=60,detection_step=20,size_fast2meta=60,
    size_meta=500,epoch_meta=2,batch_size=16,log_every=40)

def configure(device,threads):
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    if device.startswith('cuda'):
        if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable. Check GPU allocation and the installed PyTorch wheel. Use --device cpu only if intended.')
        torch.cuda.set_device(torch.device(device))
    if device!='cpu' and not device.startswith('cuda'):raise ValueError('Use cpu or cuda:N')

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output-root',default=DEFAULT_OUTPUT);ap.add_argument('--device',default='cuda:0')
    ap.add_argument('--runs',nargs='+',default=None,help='sequence:seed pairs, independent training')
    ap.add_argument('--threads',type=int,default=1);ap.add_argument('--floor',type=float,default=.1)
    ap.add_argument('--eval-seeds',nargs='+',type=int,default=None);ap.add_argument('--eval-budget',type=int,default=None)
    ap.add_argument('--eval-cap',type=int,default=300);ap.add_argument('--snapshot-every',type=int,default=None)
    ap.add_argument('--no-buffer-snapshots',action='store_true');ap.add_argument('--smoke',action='store_true')
    ap.add_argument('--value-loss',choices=['mse','mse_categorical','hl_gauss'],default=DEFAULT_LOSS)
    ap.add_argument('--estimator',choices=['none','return_based','forward_accumulator'],default=DEFAULT_ESTIMATOR)
    ap.add_argument('--accumulator-bound',type=float,default=10.)
    ap.add_argument('--num-bins',type=int,default=301);ap.add_argument('--v-min',type=float,default=-120.)
    ap.add_argument('--v-max',type=float,default=120.);ap.add_argument('--sigma-ratio',type=float,default=.75)
    ap.add_argument('--fast-lr',type=float,default=1e-5)
    ap.add_argument('--bc-weight',type=float,default=1.)
    args=ap.parse_args()
    if args.runs is None:args.runs=['0:1'] if args.smoke else ['0:1','2:2','4:3']
    if args.eval_seeds is None:args.eval_seeds=[42] if args.smoke else [42,43,44]
    if args.eval_budget is None:args.eval_budget=300 if args.smoke else 6000
    if args.snapshot_every is None:args.snapshot_every=1000 if args.smoke else 100000
    if args.fast_lr<=0 or args.bc_weight<0 or args.accumulator_bound<=0:ap.error('Invalid learning rate, BC weight or accumulator guard')
    if args.snapshot_every<0:ap.error('Snapshot interval must be >=0')
    value_cfg=ValueConfig(loss=args.value_loss,num_bins=args.num_bins,v_min=args.v_min,v_max=args.v_max,sigma_ratio=args.sigma_ratio)
    try:value_cfg.validate()
    except ValueError as e:ap.error(str(e))
    if args.threads<1 or not 0<args.floor<=1 or args.eval_budget<args.eval_cap or args.eval_cap<1:
        ap.error('Require threads>=1, 0<floor<=1, eval_budget>=eval_cap>=1')
    if len(set(args.eval_seeds))!=len(args.eval_seeds):ap.error('Evaluation seeds must be distinct')
    pairs=[]
    for r in args.runs:
        try:seq,seed=map(int,r.split(':'));assert 0<=seq<30 and seed>=0
        except Exception:ap.error(f'Invalid pair {r}; expected seq:seed, seq in [0,29] and seed>=0')
        pairs.append((seq,seed))
    if len(pairs)!=len(set(pairs)):ap.error('Repeated training pairs')
    configure(args.device,args.threads)
    root=Path(args.output_root).expanduser().resolve();root.mkdir(parents=True,exist_ok=True)
    failures=[]
    for seq,seed in pairs:
        train=dict(FULL,seq=seq,seed=seed,device=args.device)
        if args.smoke:train.update(SMOKE)
        budget=args.eval_budget
        train.update(lr2=args.fast_lr,lambda_reg=args.bc_weight,value_config=dataclasses.asdict(value_cfg))
        scale=ScaleConfig(min_scale=args.floor,mode='none' if args.estimator=='none' else 'task',
            estimator='return_based' if args.estimator=='none' else args.estimator,accumulator_bound=args.accumulator_bound)
        config=dict(method_label=f'{args.value_loss} / {args.estimator}',training=train,scale=dataclasses.asdict(scale),evaluation=dict(seeds=args.eval_seeds,budget=budget,cap=args.eval_cap),
            save_buffers=not args.no_buffer_snapshots,snapshot_every=args.snapshot_every,smoke=args.smoke)
        label=f'seq{seq}_seed{seed}_{args.value_loss}_{args.estimator}'
        if args.estimator!='none':label+=f'_floor{args.floor:g}'
        run=root/label
        run.mkdir(exist_ok=True)
        lock=(run/'.run.lock').open('a')
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            lock.close();raise RuntimeError(f'Another process is using {run}')
        try:
            cfg=run/'config.json'
            if cfg.exists():
                previous=json.loads(cfg.read_text())
                if previous!=config:raise RuntimeError(f'Existing config differs: {run}. Choose a fresh --output-root.')
                if (run/'COMPLETE.json').exists():print(f'Skipping completed run: {run}',flush=True);continue
                raise RuntimeError(f'Incomplete existing run: {run}. It is protected against overwrite. Use evaluate.py for saved checkpoints; use a new output root to restart training.')
            json_write(cfg,config)
            for name in ['logs','models','checkpoints','evaluation','plots','results']:(run/name).mkdir(exist_ok=True)
            freeze=subprocess.run([sys.executable,'-m','pip','freeze'],capture_output=True,text=True)
            (run/'pip_freeze.txt').write_text(freeze.stdout)
            json_write(run/'system.json',dict(time_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                python=sys.version,platform=platform.platform(),torch=str(torch.__version__),cuda_runtime=torch.version.cuda,
                cudnn=torch.backends.cudnn.version(),device=args.device,
                gpu=torch.cuda.get_device_name() if args.device.startswith('cuda') else None,
                torch_num_threads=torch.get_num_threads(),torch_num_interop_threads=torch.get_num_interop_threads(),
                cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
                cudnn_deterministic=torch.backends.cudnn.deterministic,cudnn_benchmark=torch.backends.cudnn.benchmark,
                tf32_matmul=torch.backends.cuda.matmul.allow_tf32,
                command=sys.argv,vendor_commit='d16f006102d2783b483aac6a350835eb4bd051b9',sequence=sequence_games(seq)))
            with (run/'console.log').open('a',buffering=1) as log,contextlib.redirect_stdout(Tee(sys.stdout,log)),contextlib.redirect_stderr(Tee(sys.stderr,log)):
                print(f'\nRUN {run}\nSequence: {sequence_games(seq)}\nFloor: {args.floor}, objective: td_only; value_loss={args.value_loss}; estimator={args.estimator}',flush=True)
                json_write(run/'status.json',dict(state='training'))
                monitor=Monitor(run,train,args.eval_seeds,budget,args.eval_cap,args.device,
                    save_buffers=not args.no_buffer_snapshots,snapshot_every=args.snapshot_every)
                with working_dir(run):
                    result=run_fame_td(**train,scale_config=scale,monitor=monitor)
                del result
                json_write(run/'TRAINING_COMPLETE.json',dict(steps=train['t_steps']))
                # Retry a diagnostic evaluation if its earlier attempt failed. Never silently mark missing evaluations complete.
                for task in range(7):
                    if any(not (run/f'evaluation/task_{task:02d}/{stage}.json').exists() for stage in ['fast_end','meta_before','meta_after']):
                        evaluate_task(run,task,args.eval_seeds,budget,args.eval_cap,args.device)
                plot_run(run)
                monitor.phase='complete';monitor.heartbeat(True)
                json_write(run/'COMPLETE.json',dict(state='complete',steps=train['t_steps'],tasks=7))
                json_write(run/'status.json',dict(state='complete'))
                print((run/'evaluation/final_overall.json').read_text(),flush=True)
        except Exception as e:
            failures.append(dict(seq=seq,seed=seed,error=str(e)))
            # Do not replace a completed run's status if a mismatched invocation was rejected.
            if not (run/'COMPLETE.json').exists():json_write(run/'status.json',dict(state='failed',error=str(e),traceback=traceback.format_exc()))
            traceback.print_exc()
        finally:
            fcntl.flock(lock,fcntl.LOCK_UN);lock.close()
            if args.device.startswith('cuda'):torch.cuda.empty_cache()
        aggregate(root)
    aggregate(root)
    if failures:json_write(root/'failures.json',failures);raise SystemExit(1)
    if (root/'failures.json').exists():(root/'failures.json').unlink()
    print(f'All requested runs complete. Results: {root}',flush=True)

if __name__=='__main__':main()
