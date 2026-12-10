import time, json
from pathlib import Path
import numpy as np
from .value_learning import model_spec
from .io_utils import csv_append,json_write,torch_write,state_cpu,preserve_rng

class Monitor:
    def __init__(self, root, config, eval_seeds, eval_budget, eval_cap, device,
                 save_buffers=True, snapshot_every=100000):
        self.root=Path(root);self.config=config;self.eval_seeds=eval_seeds
        self.eval_budget=eval_budget;self.eval_cap=eval_cap;self.device=device
        self.save_buffers=save_buffers;self.snapshot_every=snapshot_every
        self.total=0;self.task=-1;self.game='';self.phase='init';self.chosen='Initial'
        self.ep_ret=0.;self.ep_len=0;self.task_steps=0;self.positives=0;self.nonzero=0;self.reward_sum=0.
        self.start_time=time.time();self.last_beat=0.;self.scale=None;self.epoch=-1
        self.actions=np.zeros(6,dtype=np.int64)
        self.in_channels=7;self.num_actions=6
    def event(self,name,**data):
        with (self.root/'events.jsonl').open('a') as f:
            f.write(json.dumps(dict(time=time.time(),event=name,step=self.total,
                                    task=self.task,game=self.game,**data))+'\n')
    def heartbeat(self,force=False,**extra):
        now=time.time()
        if force or now-self.last_beat>=30:
            json_write(self.root/'heartbeat.json',dict(timestamp=now,elapsed_seconds=now-self.start_time,
                step=self.total,task=self.task,game=self.game,phase=self.phase,meta_epoch=self.epoch,
                selected=self.chosen,scale=None if self.scale is None else self.scale.snapshot(),**extra))
            self.last_beat=now
    def start_task(self,task,game):
        self.task=task;self.game=game;self.chosen='Initial';self.phase='task_start'
        self.task_steps=0;self.positives=0;self.nonzero=0;self.reward_sum=0.;self.actions[:]=0
        self.event('task_start');self.heartbeat(True)
    def set_phase(self,phase):self.phase=phase
    def observe(self,r,done,action):
        self.total+=1;self.task_steps+=1;self.reward_sum+=float(r)
        self.nonzero+=int(r!=0);self.positives+=int(r>0);self.actions[action]+=1
        self.ep_ret+=float(r);self.ep_len+=1
        if done:self.end_trace('terminal',True)
        self.heartbeat()
    def end_trace(self,reason,terminal=False):
        if self.ep_len:
            csv_append(self.root/'logs/episodes.csv',dict(step=self.total,task=self.task,game=self.game,
                phase=self.phase,return_raw=self.ep_ret,length=self.ep_len,terminal=int(terminal),reason=reason))
        self.ep_ret=0.;self.ep_len=0
    def selection(self,chosen,meta_score,fast_score,random_proxy,meta_samples,fast_samples):
        self.chosen=chosen
        self.event('warmup_selection',chosen=chosen,meta_score=float(meta_score),fast_score=float(fast_score),
            random_q_proxy=float(random_proxy),meta_episodes=len(meta_samples),fast_episodes=len(fast_samples))
    def log_update(self,row):
        row.update(game=self.game,bc_active=int(row.pop('_bc_active')),selected=self.chosen,
            scaled_td_rms=row['td_rms']/row['scale'],td_loss_multiplier=1/row['scale']**2,
            nonzero_reward_fraction=self.nonzero/max(1,self.task_steps),
            positive_rewards=self.positives,total_reward=self.reward_sum)
        if row.get('target_clip_fraction',0)>0:
            self.event('value_target_clipped',batch_fraction=row['target_clip_fraction'],cumulative_fraction=row.get('cumulative_target_clip_fraction',0))
        csv_append(self.root/'logs/td.csv',row)
        self.heartbeat()
    def save_checkpoint(self,path,fast,meta,target,scaler,step,stage,fast_opt=None):
        data=dict(format='fame_server_diagnostic_v1',seq=self.config['seq'],seed=self.config['seed'],
            task=self.task,game=self.game,step=int(step),stage=stage,config=self.config,
            in_channels=self.in_channels,num_actions=self.num_actions,
            fast=state_cpu(fast),meta=state_cpu(meta),target=state_cpu(target),scaler=scaler.state_dict(),
            warmup_selection=self.chosen)
        data['model_specs']={k:model_spec(m) for k,m in [('fast',fast),('meta',meta),('target',target)]}
        counts=getattr(self,'support_counts',None)
        data['value_support_counts']=counts.tolist() if counts is not None else [0,0,0]
        if fast_opt is not None:data['fast_optimizer']=fast_opt.state_dict()
        torch_write(path,data)
    def checkpoint_before(self,fast,meta,target,scaler,step,old_buffer,new_buffer):
        self.phase='checkpoint_pre_distillation'
        path=self.root/f'checkpoints/task_{self.task:02d}_pre.pt'
        self.save_checkpoint(path,fast,meta,target,scaler,step,'pre_distillation')
        if self.save_buffers:
            # CPU uint8 states are losslessly compressed versions of binary observations.
            def pack(buffer):
                items=list(buffer.memory)
                if not items:return dict(states=np.empty((0,self.in_channels,10,10),dtype=np.uint8),actions=np.empty(0,dtype=np.int64))
                return dict(states=np.stack([a.numpy().astype(np.uint8) for a,b in items]),
                            actions=np.array([b.item() for a,b in items],dtype=np.int64))
            old,new=pack(old_buffer),pack(new_buffer)
            np.savez_compressed(self.root/f'checkpoints/task_{self.task:02d}_distillation_data.npz',
                past_states=old['states'],past_actions=old['actions'],
                current_states=new['states'],current_actions=new['actions'])
        self.event('checkpoint_pre_saved',file=str(path.name))
    def meta_epoch(self,epoch,epochs,loss_old,loss_new,new_updates,seconds):
        self.epoch=epoch
        csv_append(self.root/'logs/distillation.csv',dict(task=self.task,game=self.game,epoch=epoch,
            epochs=epochs,loss_past=loss_old,loss_current=loss_new,current_batches=new_updates,seconds=seconds))
        if epoch==1 or epoch==epochs or epoch%10==0:
            print(f'[Distillation task {self.task+1}/7] epoch {epoch}/{epochs}; '
                  f'past_loss={loss_old:.6f}, current_loss={loss_new:.6f}; {seconds:.1f}s',flush=True)
        self.heartbeat(True)
    def after_task(self,fast,meta,target,scaler,step,opt,returns):
        self.phase='checkpoint_post_distillation'
        path=self.root/f'checkpoints/task_{self.task:02d}_post.pt'
        self.save_checkpoint(path,fast,meta,target,scaler,step,'post_distillation',opt)
        torch_write(self.root/f'models/FAME_seq_{self.config["seq"]}_Meta{self.task}.pt',state_cpu(meta))
        torch_write(self.root/f'models/FAME_seq_{self.config["seq"]}_Fast{self.task}.pt',state_cpu(fast))
        json_write(self.root/'models/model_specs.json',dict(fast=model_spec(fast),meta=model_spec(meta)))
        np.save(self.root/'logs/training_returns.npy',returns[:step])
        self.end_trace('task_boundary',False)
        csv_append(self.root/'logs/task_rewards.csv',dict(task=self.task,game=self.game,steps=self.task_steps,
            reward_sum=self.reward_sum,nonzero_rewards=self.nonzero,positive_rewards=self.positives,
            nonzero_fraction=self.nonzero/max(1,self.task_steps),selection=self.chosen,
            action_counts=json.dumps(self.actions.tolist())))
        counts=getattr(self,'support_counts',None)
        if counts is not None:
            c=counts.tolist()
            json_write(self.root/'logs/value_summary.json',dict(training_labels=c[0],outside_support=c[1],near_support_edges=c[2],clip_fraction=c[1]/max(1,c[0])))
        self.event('checkpoint_post_saved',file=path.name)
        if self.eval_budget>0:
            self.phase='evaluation';self.heartbeat(True)
            from .evaluation import evaluate_task
            with preserve_rng():
                try:
                    evaluate_task(self.root,self.task,self.eval_seeds,self.eval_budget,self.eval_cap,self.device)
                except Exception as exc:
                    self.event('evaluation_failed',error=str(exc))
                    print(f'[Diagnostic evaluation failed; training continues] {exc}',flush=True)
        from .plots import plot_run
        self.phase='plotting';self.heartbeat(True)
        try:plot_run(self.root)
        except Exception as exc:
            self.event('plot_failed',error=str(exc))
            print(f'[Plot failed; training continues] {exc}',flush=True)
        self.event('task_complete');self.phase='training';self.epoch=-1;self.heartbeat(True)
    def periodic(self,fast,meta,target,scaler,step,returns):
        if self.snapshot_every and step%self.snapshot_every==0:
            self.phase='periodic_snapshot'
            self.save_checkpoint(self.root/f'checkpoints/step_{step:07d}.pt',fast,meta,target,scaler,step,'periodic')
            np.save(self.root/'logs/training_returns.npy',returns[:step])
            self.phase='training'

class ObservedEnv:
    def __init__(self,env,scaler,monitor):self.env=env;self.scaler=scaler;self.monitor=monitor
    def __getattr__(self,name):return getattr(self.env,name)
    def reset(self,*args,**kwargs):
        self.monitor.end_trace('reset_or_detection_cap',False)
        self.scaler.reset_trace()
        return self.env.reset(*args,**kwargs)
    def step(self,action):
        obs,r,done,info=self.env.step(action)
        self.scaler.observe(r,done)
        self.monitor.observe(r,done,action)
        return obs,r,done,info
