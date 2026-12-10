import os, math, random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import json, csv
from .models import CNN, expReplay, expReplay_Meta
from .scaling import ReturnScale, ScaleConfig, make_scaler
from .value_learning import ValueConfig,build_fast,hl_gauss_loss
from .envs import make_env as make_base_env
from .monitor import ObservedEnv
from .io_utils import preserve_rng
# Step 5: Core FAME Algorithm Implementation
# Adapted from MinAtar/FAME.py with fixes for CPU/GPU portability and edge-cases

import time
import copy
import pickle
from scipy import stats
import torch.optim as optim
from torch.optim.lr_scheduler import ExponentialLR
from tqdm.auto import tqdm

def run_fame_td(
    seq=0,
    seed=1,
    t_steps=7000,
    switch=1000,
    warmstep=200,
    detection_step=50,
    size_fast2meta=500,
    size_meta=5000,
    epoch_meta=5,
    batch_size=32,
    lr1=1e-3,
    lr2=1e-5,
    lambda_reg=1.0,
    use_ttest=0,
    reset=1,
    gamma=0.99,
    epsilon=0.1,
    save_model=True,
    save=True,
    device="cpu",
    verbose=True,
    scale_config=None,
    scaling_objective='td_only',
    log_every=1000,
    monitor=None,
    seed_action_space=True,
    value_config=None
):
    """
    Executes a complete FAME continual reinforcement learning run across the 7 tasks.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    if log_every < 1: raise ValueError('log_every must be positive')
    if t_steps % switch: raise ValueError('t_steps must be divisible by switch')
    if 2*detection_step >= switch: raise ValueError('Detection must fit in each task')
    if scaling_objective not in ('td_only', 'whole_objective'): raise ValueError(scaling_objective)
    scaler = make_scaler(gamma, scale_config or ScaleConfig())
    value_cfg=ValueConfig(**value_config) if isinstance(value_config,dict) else (value_config or ValueConfig())
    value_cfg.validate()
    monitor.support_counts=torch.zeros(3,dtype=torch.int64,device=device) if monitor is not None else None
    def new_fast():return build_fast(in_channels,num_actions,value_cfg).to(device)
    diagnostics = []
    update_count = 0
    last_diag = {}
    if monitor is None: raise ValueError('Server runner requires a Monitor')
    scaler.start_task(0)
    monitor.scale=scaler
    def make_env(**kw):
        raw=make_base_env(**kw,seed_action_space=seed_action_space)
        monitor.start_task(kw['game_id'],raw.game_name)
        return ObservedEnv(raw, scaler, monitor)
    num_envs = int(t_steps / switch)
    games = []
    gameid = 0
    env = make_env(seq=seq, game_id=gameid, seed=seed)
    games.append(env.game_name)
    in_channels = env.observation_space.shape[2]
    num_actions = env.action_space.n
    monitor.in_channels=in_channels;monitor.num_actions=num_actions

    # Initialize Fast, Random, Target, and Meta Learners
    Fast_Learner = new_fast()
    Fast_opt = optim.Adam(Fast_Learner.parameters(), lr=lr2)
    Fast_criterion = nn.MSELoss()

    Random_Learner = CNN(in_channels, num_actions).to(device)
    Meta_Learner = CNN(in_channels, num_actions).to(device)
    Meta_criterion2 = nn.NLLLoss()

    Target_net = new_fast()
    Target_net.load_state_dict(Fast_Learner.state_dict())

    # Replay Buffers
    exp_replay_fast = expReplay(batch_size=batch_size, device=device)
    exp_replay_fast2meta = expReplay_Meta(max_size=size_fast2meta, batch_size=batch_size, device=device)
    exp_replay_meta = expReplay_Meta(max_size=size_meta, batch_size=batch_size, device=device)

    returns_array = np.zeros(t_steps)
    avg_return = 0.0
    epi_return = 0.0
    cs = env.reset()

    # Intervals where Fast experiences are collected for Meta distillation
    interval = [(i * switch - size_fast2meta - 1, i * switch - 1) for i in range(1, num_envs + 1)]
    def in_intervals(x):
        return any(start <= x <= end for start, end in interval)

    def train_faster(reg=None):
        nonlocal update_count,last_diag
        states,actions,next_states,rewards,done=exp_replay_fast.sample()
        with torch.no_grad():
            targets=rewards+(1-done)*gamma*Target_net(next_states).max(1)[0].reshape(-1,1)
        if value_cfg.loss=='hl_gauss':
            logits=Fast_Learner.logits(states)
            fast_all=Fast_Learner.expected(logits)
            selected_logits=logits[torch.arange(len(states),device=device),actions.flatten()]
            value_loss,labels=hl_gauss_loss(selected_logits,targets,Fast_Learner)
        else:
            fast_all=Fast_Learner(states);labels=None
        fast_pred=fast_all.gather(1,actions)
        loss_raw=F.mse_loss(fast_pred,targets)  # Raw-unit MSE is diagnostic only for HL-Gauss.
        if value_cfg.loss!='hl_gauss':value_loss=loss_raw
        if value_cfg.loss!='mse':
            with torch.no_grad():
                clipped=(targets<value_cfg.v_min)|(targets>value_cfg.v_max)
                edge=(targets<value_cfg.v_min+3*value_cfg.sigma)|(targets>value_cfg.v_max-3*value_cfg.sigma)
                monitor.support_counts.add_(torch.stack((torch.full_like(clipped.sum(),targets.numel()),clipped.sum(),edge.sum())))
        scale=scaler.effective(rewards)
        loss_td=value_loss if scaler.config.mode=='none' else value_loss/(scale*scale)
        loss_reg=torch.zeros((),device=device);reg_weight=lambda_reg
        if scaling_objective=='whole_objective' and scaler.config.mode!='none':reg_weight/=(scale*scale)
        if reg is not None and lambda_reg>0:
            with torch.no_grad():soft_target=F.softmax(reg(states),dim=-1)
            # Action probabilities from SIX raw expected Q-values, not from value-bin logits.
            loss_reg=F.kl_div(F.log_softmax(Fast_Learner(states),dim=-1),soft_target,reduction='batchmean')
        loss=loss_td+reg_weight*loss_reg
        logged=update_count%log_every==0
        params=[p for p in Fast_Learner.parameters() if p.requires_grad]
        def norm(grads):
            vals=[g.detach().square().sum() for g in grads if g is not None]
            return float(torch.stack(vals).sum().sqrt()) if vals else 0.0
        if logged:
            td_grad=torch.autograd.grad(loss_td,params,retain_graph=True,allow_unused=True)
            bc_grad=torch.autograd.grad(reg_weight*loss_reg,params,retain_graph=True,allow_unused=True) if loss_reg.requires_grad else [None]*len(params)
            td_norm=norm(td_grad);bc_norm=norm(bc_grad)
            dots=[(a.detach()*b.detach()).sum() for a,b in zip(td_grad,bc_grad) if a is not None and b is not None]
            cosine=float(torch.stack(dots).sum())/(td_norm*bc_norm) if dots and td_norm*bc_norm>0 else 0.0
            before=[p.detach().clone() for p in params]
        Fast_opt.zero_grad()
        if not torch.isfinite(loss):raise FloatingPointError('Nonfinite value/BC loss')
        loss.backward()
        if logged:
            grad_norm=norm([p.grad for p in params])
            if not math.isfinite(grad_norm):raise FloatingPointError('Nonfinite gradient')
        Fast_opt.step()
        if logged:
            update_norm=norm([p.detach()-old for p,old in zip(params,before)])
            last_diag=dict(step=step,task=gameid,update=update_count,scale=scale,
                loss_raw=float(loss_raw.detach()),loss_td=float(loss_td.detach()),
                loss_bc=float(loss_reg.detach()),loss_total=float(loss.detach()),
                td_rms=math.sqrt(float(loss_raw.detach())),
                batch_reward_std=float(rewards.detach().std(unbiased=False)),
                bc_weighted=float((reg_weight*loss_reg).detach()),grad_norm=grad_norm,
                loss_value_unscaled=float(value_loss.detach()),value_loss_name=value_cfg.loss,
                value_grad_norm=td_norm,bc_grad_norm=bc_norm,gradient_cosine=cosine,
                adam_update_norm=update_norm,parameter_norm=norm([p.detach() for p in params]),
                target_min=float(targets.min()),target_max=float(targets.max()),target_mean=float(targets.mean()),
                predicted_q_mean=float(fast_pred.detach().mean()),
                **{k:v for k,v in scaler.snapshot().items() if k!='task'})
            if value_cfg.loss!='mse':
                counts=monitor.support_counts.tolist()
                last_diag.update(target_clip_fraction=float(clipped.float().mean()),
                    target_edge_fraction=float(edge.float().mean()),cumulative_target_clip_fraction=counts[1]/max(1,counts[0]))
            if labels is not None:
                entropy=-(labels*labels.clamp_min(1e-30).log()).sum(-1).mean()
                bias=(labels@Fast_Learner.centers-targets.flatten().clamp(value_cfg.v_min,value_cfg.v_max)).abs().mean()
                last_diag.update(label_entropy=float(entropy),value_kl=max(0.,float(value_loss.detach()-entropy)),
                    encoding_abs_bias=float(bias),value_bin_entropy=float(-(selected_logits.detach().softmax(-1)*selected_logits.detach().log_softmax(-1)).sum(-1).mean()))
            with preserve_rng():monitor.log_update(dict(last_diag,_bc_active=reg is not None and lambda_reg>0))
            diagnostics.append(last_diag)
        update_count+=1
        return loss.item()

    def train_meta():
        u_steps = max(1, (exp_replay_meta.size() // batch_size) - 1)
        Meta_opt = optim.Adam(Meta_Learner.parameters(), lr=lr1)
        Meta_scheduler = ExponentialLR(Meta_opt, gamma=0.95)

        monitor.phase='distillation'
        for epoch in range(epoch_meta):
            epoch_start=time.time();old_sum=0.;new_sum=0.;new_count=0
            for i in range(u_steps):
                monitor.heartbeat()
                states_meta, actions_meta = exp_replay_meta.sample()
                logits = Meta_Learner(states_meta)
                loss1 = Meta_criterion2(F.log_softmax(logits, dim=-1), actions_meta.view(-1))

                if exp_replay_fast2meta.size() > 0 and (i % max(1, gameid) == 0):
                    states_fast, actions_fast = exp_replay_fast2meta.sample()
                    logits_f = Meta_Learner(states_fast)
                    loss2 = Meta_criterion2(F.log_softmax(logits_f, dim=-1), actions_fast.view(-1))
                    loss = loss1 + loss2
                else:
                    loss = loss1

                old_sum += float(loss1.detach())
                if exp_replay_fast2meta.size()>0 and i % max(1,gameid)==0:
                    new_sum += float(loss2.detach());new_count+=1
                Meta_opt.zero_grad()
                loss.backward()
                Meta_opt.step()

            monitor.meta_epoch(epoch+1,epoch_meta,old_sum/u_steps,new_sum/max(1,new_count),
                               new_count,time.time()-epoch_start)
            if (epoch + 1) % 2 == 0:
                Meta_scheduler.step()

    def get_action_detection(c_obs, testQ):
        obs_t = torch.tensor(np.moveaxis(c_obs, 2, 0), dtype=torch.float).to(device)
        with torch.no_grad():
            curr_Q_vals = testQ(obs_t.unsqueeze(0))
        act = curr_Q_vals.max(1)[1].item()
        return act, curr_Q_vals[0][act]

    def get_action(c_obs, learner):
        obs_t = torch.tensor(np.moveaxis(c_obs, 2, 0), dtype=torch.float).to(device)
        with torch.no_grad():
            curr_Q_vals = learner(obs_t.unsqueeze(0))
        if np.random.random() <= epsilon:
            return env.action_space.sample()
        return curr_Q_vals.max(1)[1].item()

    if verbose:
        print(f"============================================================")
        print(f"Task 1/{num_envs}: Starting {env.game_name.upper()}")
        print(f"============================================================")

    pbar = tqdm(total=t_steps, desc="FAME Training Progress")
    step = 0
    Flag_Reg = []
    META_WARMUP = 0
    MAX_STEP = 300

    while step < t_steps:
        # Task switch boundary
        if step % switch == 0 and step > 0:
            if reset == 1:
                avg_return = 0.0
            META_WARMUP = 0
            gameid += 1
            env.close()
            scaler.start_task(gameid)
            env = make_env(seq=seq, game_id=gameid, seed=seed)
            games.append(env.game_name)
            if verbose:
                print(f"\n============================================================")
                print(f"Task {gameid+1}/{num_envs}: Transition to {env.game_name.upper()} at Step {step}")
                print(f"============================================================")

            cs = env.reset()
            cs_initial = cs

            FLAG_ENV2 = True if step != switch else False
            Num_detection_meta = detection_step * FLAG_ENV2
            Num_detection_fast = detection_step

            monitor.set_phase('detection_fast')
            # Evaluate Fast Learner on new task
            avereward_fast = []
            epi_return_fast = 0
            m_step = 0
            for _ in range(Num_detection_fast):
                c_action, _ = get_action_detection(cs, Fast_Learner)
                ns, rew, done, _ = env.step(c_action)
                exp_replay_fast.store(cs, c_action, ns, rew, done)
                epi_return_fast += rew
                cs = ns
                step += 1
                m_step += 1
                if done or m_step > MAX_STEP:
                    cs = env.reset()
                    avg_return = 0.99 * avg_return + 0.01 * epi_return_fast
                    avereward_fast.append(epi_return_fast)
                    epi_return_fast = 0
                    m_step = 0
                if step < t_steps:
                    returns_array[step] = avg_return
                pbar.update(1)

            monitor.set_phase('detection_meta')
            # Evaluate Meta Learner on new task
            avereward_meta = []
            epi_return_meta = 0
            m_step = 0
            if Num_detection_meta > 0:
                cs = env.reset()
                for _ in range(Num_detection_meta):
                    c_action, _ = get_action_detection(cs, Meta_Learner)
                    ns, rew, done, _ = env.step(c_action)
                    exp_replay_fast.store(cs, c_action, ns, rew, done)
                    epi_return_meta += rew
                    cs = ns
                    step += 1
                    m_step += 1
                    if done or m_step > MAX_STEP:
                        cs = env.reset()
                        avg_return = 0.99 * avg_return + 0.01 * epi_return_meta
                        avereward_meta.append(epi_return_meta)
                        epi_return_meta = 0
                        m_step = 0
                    if step < t_steps:
                        returns_array[step] = avg_return
                    pbar.update(1)

            Avereward_meta = -1000.0 if len(avereward_meta) == 0 else np.mean(avereward_meta)
            Avereward_fast = -1000.0 if len(avereward_fast) == 0 else np.mean(avereward_fast)
            _, value_rand = get_action_detection(cs_initial, Random_Learner)
            Avereward_rand = float(value_rand.cpu().item())

            def hypothesis_test(r1, r2, m1, m2):
                if len(r1) < 2 or len(r2) < 2:
                    return m1 > m2
                _, p = stats.ttest_ind(r1, r2, alternative='greater', equal_var=False)
                return p < 0.05

            Meta_Fast = hypothesis_test(avereward_meta, avereward_fast, Avereward_meta, Avereward_fast) if use_ttest else (Avereward_meta > Avereward_fast)
            Fast_Meta = hypothesis_test(avereward_fast, avereward_meta, Avereward_fast, Avereward_meta) if use_ttest else (Avereward_fast > Avereward_meta)

            if Meta_Fast and Avereward_meta > Avereward_rand:
                if verbose: print("-> Selection: Meta Warm-Up (Regularize towards Meta Learner)")
                META_WARMUP = 1
                Flag_Reg.append('Meta')
            elif Fast_Meta and Avereward_fast > Avereward_rand:
                if verbose: print("-> Selection: Fast Learner Finetune")
                Flag_Reg.append('Fast')
            else:
                if reset == 1:
                    Fast_Learner = new_fast()
                    Fast_opt = optim.Adam(Fast_Learner.parameters(), lr=lr2)
                    Flag_Reg.append('Random')
                    if verbose: print("-> Selection: Random Reset")
                else:
                    Flag_Reg.append('Fast')
                    if verbose: print("-> Selection: Fast Learner Finetune")

            monitor.selection(Flag_Reg[-1],Avereward_meta,Avereward_fast,Avereward_rand,
                              avereward_meta,avereward_fast)
            monitor.set_phase('training')
            Target_net.load_state_dict(Fast_Learner.state_dict())
            cs = env.reset()

        if step >= t_steps:
            break

        monitor.set_phase('training')
        # Action execution
        c_action = get_action(cs, Fast_Learner)
        ns, rew, done, _ = env.step(c_action)
        epi_return += rew
        exp_replay_fast.store(cs, c_action, ns, rew, done)

        if in_intervals(step):
            exp_replay_fast2meta.store(cs, c_action)

        if step % 1000 == 0 and step > 0:
            Target_net.load_state_dict(Fast_Learner.state_dict())

        # Fast Learner Update
        if exp_replay_fast.size() >= batch_size:
            if META_WARMUP == 1 and lambda_reg > 0 and (step % switch < warmstep):
                loss = train_faster(reg=Meta_Learner)
            else:
                loss = train_faster(reg=None)

        cs = ns
        if done:
            cs = env.reset()
            avg_return = 0.99 * avg_return + 0.01 * epi_return
            epi_return = 0.0

        returns_array[step] = avg_return

        # End of current task: Knowledge Distillation
        if (step + 1) % switch == 0:
            with preserve_rng():
                monitor.checkpoint_before(Fast_Learner,Meta_Learner,Target_net,scaler,step+1,
                                          exp_replay_meta,exp_replay_fast2meta)
            if step + 1 == switch:
                if verbose: print("End of Task 1: No prior Meta Learner to update.")
            else:
                if verbose: print(f"Distilling knowledge into Meta Learner (Epochs: {epoch_meta})...")
                train_meta()

            exp_replay_fast2meta.copy_to(exp_replay_meta)
            exp_replay_fast2meta.delete()
            exp_replay_fast.delete()

            with preserve_rng():
                monitor.after_task(Fast_Learner,Meta_Learner,Target_net,scaler,step+1,
                                   Fast_opt,returns_array)

        step += 1
        pbar.update(1)
        if step % switch != 0:
            with preserve_rng():
                monitor.periodic(Fast_Learner,Meta_Learner,Target_net,scaler,step,returns_array)

    pbar.close()
    env.close()
    os.makedirs('results', exist_ok=True)
    with open('results/scale_diagnostics.json', 'w') as f: json.dump(diagnostics, f, indent=2)
    with open('results/scale_summary.json', 'w') as f: json.dump(scaler.history + [scaler.snapshot()], f, indent=2)
    if diagnostics:
        with open('results/scale_diagnostics.csv','w',newline='') as f:
            writer=csv.DictWriter(f, fieldnames=list(diagnostics[0])); writer.writeheader(); writer.writerows(diagnostics)

    # Save final results
    filename = f"FAME_seq_{seq}_steps_{t_steps}_seed_{seed}"
    if save:
        os.makedirs("results", exist_ok=True)
        with open(f"results/{filename}_returns.pkl", "wb") as f:
            pickle.dump(returns_array, f)
        if verbose: print(f"Saved returns history to results/{filename}_returns.pkl")

    return {
        "returns": returns_array,
        "games": games,
        "filename": filename,
        "switch": switch,
        "meta_model": Meta_Learner,
        "fast_model": Fast_Learner
    }

