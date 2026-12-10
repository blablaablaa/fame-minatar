"""Headless figures regenerated from saved CSVs, never from training RNG."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .envs import GAMES

def read(path):
    return pd.read_csv(path) if path.exists() and path.stat().st_size else pd.DataFrame()

def plot_run(root):
    root=Path(root);out=root/'plots';out.mkdir(exist_ok=True)
    def save(fig,name):
        fig.tight_layout();fig.savefig(out/name,dpi=160);plt.close(fig)
    td=read(root/'logs/td.csv')
    config=__import__('json').loads((root/'config.json').read_text())
    switch=config['training']['switch'];floor=config['scale']['min_scale']
    def boundaries(ax):
        for t in range(1,7):ax.axvline(t*switch,color='grey',alpha=.2,lw=.8)
        ax.set_xlabel('Training environment steps')
    if not td.empty:
        fig,axes=plt.subplots(3,2,figsize=(13,11))
        if config['scale']['mode']=='none':fig.suptitle('TD scaling disabled: optimized value loss is categorical CE' if 'hl_gauss' in config.get('method_label','') else 'Value scaling disabled')
        specs=[(['scale','raw_scale','smooth_scale'],'Scale (effective / estimate / smoothed)'),
               (['td_rms','scaled_td_rms'],'TD RMS (raw / divided by scale)'),
               (['loss_raw','loss_td','loss_bc'],'Loss components'),
               (['grad_norm'],'Total gradient norm before Adam'),
               (['nonzero_reward_fraction'],'Nonzero training reward fraction within task'),
               (['bc_active'],'BC active (1=yes, 0=no)')]
        for ax,(cols,title) in zip(axes.flat,specs):
            for c in cols:ax.plot(td.step,td[c],label=c,lw=.9)
            if title.startswith('Scale'):ax.axhline(floor,color='red',ls='--',label='floor')
            if cols[0] not in ('nonzero_reward_fraction','bc_active'):ax.set_yscale('symlog',linthresh=1e-5)
            ax.set_title(title);ax.legend(fontsize=8);boundaries(ax)
        save(fig,'td_diagnostics.png')
        fig,axes=plt.subplots(2,2,figsize=(12,8))
        for ax,cols,title in zip(axes.flat,
            [['reward_var','discount_var','return_second'],['n_rewards','n_returns','pending'],
             ['td_loss_multiplier'],['bc_weighted','loss_td']],
            ['Scale estimator terms','Estimator observations / pending trace','Value loss multiplier = 1 / scale²','Weighted BC and scaled TD loss']):
            for c in cols:ax.plot(td.step,td[c],label=c,lw=.9)
            ax.set_yscale('symlog',linthresh=1e-6);ax.set_title(title);ax.legend(fontsize=8);boundaries(ax)
        save(fig,'scale_estimator.png')
    ep=read(root/'logs/episodes.csv')
    if not ep.empty:
        fig,axes=plt.subplots(3,1,figsize=(12,9),sharex=True)
        for ax,game in zip(axes,GAMES):
            a=ep[(ep.game==game)&(ep.terminal==1)]
            ax.scatter(a.step,a.return_raw,s=4,alpha=.3,label='Terminal episode return')
            if len(a):ax.plot(a.step,a.return_raw.rolling(20,min_periods=1).mean(),label='20-episode running mean')
            ax.set_title(game);ax.set_ylabel('Raw return');boundaries(ax);ax.legend(fontsize=8)
        save(fig,'training_episode_returns.png')
    dist=read(root/'logs/distillation.csv')
    if not dist.empty:
        fig,axes=plt.subplots(2,3,figsize=(14,8))
        for ax,task in zip(axes.flat,range(1,7)):
            a=dist[dist.task==task]
            for c in ['loss_past','loss_current']:ax.plot(a.epoch,a[c],label=c)
            ax.set_title(f'Task {task+1}');ax.set_xlabel('Distillation epoch');ax.legend(fontsize=8)
        save(fig,'distillation_losses.png')
    ev=read(root/'evaluation/evaluation_summary.csv')
    if not ev.empty:
        fig,axes=plt.subplots(2,3,figsize=(15,8))
        for i,game in enumerate(GAMES):
            for stage in ['fast_end','meta_before','meta_after']:
                a=ev[(ev.game==game)&(ev.stage==stage)].sort_values('task')
                for row,col in enumerate(['mean_return','normalized_percent']):
                    axes[row,i].plot(a.task+1,a[col],marker='o',label=stage)
            for row in range(2):
                axes[row,i].set_title(game);axes[row,i].set_xlabel('Completed task (1–7)');axes[row,i].legend(fontsize=8)
            axes[0,i].set_ylabel('Raw evaluation return');axes[1,i].set_ylabel('DQN-reference score (%)')
        save(fig,'checkpoint_evaluation.png')
        fig,axes=plt.subplots(1,3,figsize=(15,4))
        for ax,game in zip(axes,GAMES):
            a=ev[ev.game==game].pivot(index='task',columns='stage',values='normalized_percent')
            if all(c in a for c in ['meta_after','meta_before','fast_end']):
                ax.plot(a.index+1,a.meta_after-a.meta_before,marker='o',label='Meta after − meta before')
                ax.plot(a.index+1,a.meta_after-a.fast_end,marker='o',label='Meta after − fast end')
            ax.axhline(0,color='grey',lw=.8);ax.set_title(game);ax.set_xlabel('Completed task');ax.set_ylabel('Percentage points');ax.legend(fontsize=7)
        save(fig,'distillation_score_changes.png')
        a=ev[ev.stage=='meta_after'].pivot(index='game',columns='task',values='normalized_percent').reindex(GAMES)
        fig,ax=plt.subplots(figsize=(10,4));im=ax.imshow(a.values,aspect='auto',cmap='viridis',vmin=0)
        ax.set_xticks(range(len(a.columns)),[str(int(t)+1) for t in a.columns]);ax.set_yticks(range(3),GAMES)
        ax.set_xlabel('Completed task');ax.set_title('Meta learner DQN-reference score (%)')
        for i in range(3):
            for j in range(len(a.columns)):
                if np.isfinite(a.iloc[i,j]):ax.text(j,i,f'{a.iloc[i,j]:.1f}',ha='center',va='center',color='white',fontsize=9)
        fig.colorbar(im,ax=ax);save(fig,'meta_retention_matrix.png')
        fig,axes=plt.subplots(1,3,figsize=(14,4))
        for ax,game in zip(axes,GAMES):
            for stage in ['fast_end','meta_after']:
                a=ev[(ev.game==game)&(ev.stage==stage)]
                ax.plot(a.task+1,a.action_entropy,marker='o',label=stage)
            ax.set_title(game);ax.set_xlabel('Completed task');ax.set_ylabel('Action entropy (nats)');ax.legend(fontsize=8)
        save(fig,'evaluation_action_entropy.png')

    if not td.empty and 'adam_update_norm' in td:
        fig,axes=plt.subplots(2,2,figsize=(12,8))
        for ax,cols,title in zip(axes.flat,
            [['value_grad_norm','bc_grad_norm'],['adam_update_norm'],['gradient_cosine'],['target_min','target_max','predicted_q_mean']],
            ['Value / BC gradient norms','Actual Adam parameter-update norm','Value vs BC gradient cosine (0 if BC off)','Raw-unit targets and predictions']):
            for c in cols:ax.plot(td.step,td[c],label=c,lw=.8)
            if cols[0] in ['value_grad_norm','adam_update_norm']:ax.set_yscale('symlog',linthresh=1e-7)
            ax.set_title(title);ax.legend(fontsize=8);boundaries(ax)
        save(fig,'optimization_diagnostics.png')
    if not td.empty and 'accumulator_std' in td:
        fig,axes=plt.subplots(1,2,figsize=(12,4))
        for c in ['accumulator_std','bound_guard','raw_scale','scale']:axes[0].plot(td.step,td[c],label=c)
        for c in ['accumulator_count','accumulator_max_abs']:axes[1].plot(td.step,td[c],label=c)
        for ax in axes:ax.set_yscale('symlog',linthresh=1e-5);ax.legend(fontsize=8);boundaries(ax)
        axes[0].set_title('Accumulator estimator terms');axes[1].set_title('Accumulator observations and maximum')
        save(fig,'accumulator_diagnostics.png')
    if not td.empty and 'value_kl' in td:
        fig,axes=plt.subplots(2,2,figsize=(12,8))
        for ax,cols,title in zip(axes.flat,
            [['loss_value_unscaled','label_entropy','value_kl'],['target_clip_fraction','cumulative_target_clip_fraction'],
             ['encoding_abs_bias'],['value_bin_entropy']],
            ['HL-Gauss CE / target entropy / KL','Target means outside support','Encoded mean bias vs clipped target','Value-bin entropy (not action entropy)']):
            for c in cols:ax.plot(td.step,td[c],label=c,lw=.9)
            ax.set_title(title);ax.legend(fontsize=8);boundaries(ax)
        save(fig,'hl_gauss_diagnostics.png')
