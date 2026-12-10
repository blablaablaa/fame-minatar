import math
import numpy as np
from dataclasses import dataclass
class Moments:
    """Float64 Welford population moments. Updated only from actual observations."""
    def __init__(self): self.n, self.mean, self.m2 = 0, 0.0, 0.0
    def update(self, x):
        x = float(x)
        if not math.isfinite(x): raise ValueError('Nonfinite scale observation')
        self.n += 1
        delta = x - self.mean
        self.mean += delta / self.n
        self.m2 += delta * (x - self.mean)
    @property
    def var(self): return max(0.0, self.m2 / self.n) if self.n else 0.0
    @property
    def second(self): return self.var + self.mean**2

@dataclass
class ScaleConfig:
    mode: str = 'task'
    min_rewards: int = 256
    min_returns: int = 32
    min_scale: float = 0.1
    initial_scale: float = 1.0
    smoothing: float = 0.01
    batch_guard: bool = True
    estimator: str = 'return_based'
    accumulator_bound: float = 10.0
    variance_epsilon: float = 1e-8

class ReturnScale:
    def __init__(self, gamma, config):
        self.gamma, self.config = float(gamma), config
        assert config.mode in ('none','task','global')
        assert 0 < config.min_scale <= config.initial_scale
        assert 0 < config.smoothing <= 1
        self.task = -1
        self.history = []
        self.discarded_transitions = 0
        self.reset_stats()
        self.pending = []
    def reset_stats(self):
        self.r, self.c, self.g = Moments(), Moments(), Moments()
        self.log_scale = math.log(self.config.initial_scale)
        self.episodes = 0
    def reset_trace(self):
        # Resetting/censoring is NOT a terminal transition. Never invent a zero tail.
        self.discarded_transitions += len(self.pending)
        self.pending = []
    def start_task(self, task):
        if self.task >= 0: self.history.append(self.snapshot())
        self.reset_trace()
        if self.config.mode == 'task': self.reset_stats()
        self.task = int(task)
    def observe(self, reward, done):
        reward = float(reward)
        self.r.update(reward)
        self.c.update(self.gamma * (1.0 - float(done)))
        self.pending.append(reward)
        if done:
            ret = 0.0
            for r in reversed(self.pending):
                ret = r + self.gamma * ret
                self.g.update(ret)
            self.pending = []
            self.episodes += 1
        if self.ready:
            desired = math.log(max(self.config.min_scale, self.raw_scale))
            self.log_scale += self.config.smoothing * (desired - self.log_scale)
    @property
    def ready(self):
        return self.r.n >= self.config.min_rewards and self.g.n >= self.config.min_returns
    @property
    def raw_scale(self):
        return math.sqrt(max(0.0, self.r.var + self.c.var * self.g.second))
    def effective(self, rewards=None):
        if self.config.mode == 'none': return 1.0
        s = max(self.config.min_scale, math.exp(self.log_scale))
        if self.config.batch_guard and rewards is not None:
            # Scalar guard uses current raw replay batch; never updates running counts.
            if hasattr(rewards, 'detach'): rewards = rewards.detach().cpu().numpy()
            s = max(s, float(np.std(np.asarray(rewards, dtype=np.float64))))
        return s
    def snapshot(self):
        return dict(task=self.task, n_rewards=self.r.n, n_returns=self.g.n,
                    reward_var=self.r.var, discount_var=self.c.var,
                    return_second=self.g.second, raw_scale=self.raw_scale,
                    smooth_scale=math.exp(self.log_scale), ready=self.ready,
                    episodes=self.episodes, pending=len(self.pending),
                    discarded_transitions=self.discarded_transitions)
    def state_dict(self):
        # Plain metadata avoids pickling notebook-defined Python classes.
        import dataclasses, copy
        return dict(gamma=self.gamma, config=dataclasses.asdict(self.config),
                    task=self.task, history=copy.deepcopy(self.history),
                    discarded_transitions=self.discarded_transitions,
                    log_scale=self.log_scale, episodes=self.episodes,
                    pending=list(self.pending),
                    r=dict(vars(self.r)), c=dict(vars(self.c)), g=dict(vars(self.g)))


class AccumulatorScale(ReturnScale):
    """SimbaV2-inspired statistic, applied to TD loss rather than reward targets.

    A is a discounted PAST-reward accumulator, not a Monte Carlo return-to-go.
    All-time moments and maximum reset per task occurrence in mode='task'.
    """
    def reset_stats(self):
        super().reset_stats()
        self.a=Moments();self.accumulator=0.0;self.accumulator_max_abs=0.0
    def reset_trace(self):
        super().reset_trace()
        self.accumulator=0.0
    def observe(self,reward,done):
        self.accumulator=self.gamma*self.accumulator+float(reward)
        self.a.update(self.accumulator)
        self.accumulator_max_abs=max(self.accumulator_max_abs,abs(self.accumulator))
        super().observe(reward,done)  # Retain legacy moments for diagnostics.
        if done:self.accumulator=0.0
    @property
    def ready(self):return self.a.n>=self.config.min_rewards
    @property
    def raw_scale(self):
        return max(math.sqrt(self.a.var+self.config.variance_epsilon),
                   self.accumulator_max_abs/self.config.accumulator_bound)
    def snapshot(self):
        return dict(super().snapshot(),accumulator_count=self.a.n,accumulator=self.accumulator,
            accumulator_var=self.a.var,accumulator_std=math.sqrt(self.a.var),
            accumulator_max_abs=self.accumulator_max_abs,
            bound_guard=self.accumulator_max_abs/self.config.accumulator_bound)
    def state_dict(self):
        return dict(super().state_dict(),estimator='forward_accumulator',a=dict(vars(self.a)),
            accumulator=self.accumulator,accumulator_max_abs=self.accumulator_max_abs)

def make_scaler(gamma,config):
    if config.estimator not in ('return_based','forward_accumulator'):raise ValueError('Unknown scale estimator')
    if config.accumulator_bound<=0 or config.variance_epsilon<=0:raise ValueError('Scale guard and epsilon must be positive')
    if config.min_rewards<1 or config.min_returns<1:raise ValueError('Observation thresholds must be positive')
    return (AccumulatorScale if config.estimator=='forward_accumulator' else ReturnScale)(gamma,config)
