"""Raw-unit value heads and HL-Gauss scalar-target encoding (not a C51 backup)."""
from dataclasses import dataclass,asdict
import math
import torch
from torch import nn
from torch.nn import functional as F
from .models import CNN

@dataclass
class ValueConfig:
    loss: str = 'mse'
    num_bins: int = 301
    v_min: float = -120.0
    v_max: float = 120.0
    sigma_ratio: float = 0.75
    head_init_std: float = 1e-3
    def validate(self):
        if self.loss not in ('mse','mse_categorical','hl_gauss'):raise ValueError('Unknown value loss')
        if self.num_bins<3 or not self.v_min<self.v_max:raise ValueError('Invalid categorical support')
        if self.sigma_ratio<=0 or self.head_init_std<=0:raise ValueError('Smoothing and initialization must be positive')
        for v in [self.v_min,self.v_max,self.sigma_ratio,self.head_init_std]:
            if not math.isfinite(v):raise ValueError('Nonfinite value configuration')
    @property
    def width(self):return (self.v_max-self.v_min)/(self.num_bins-1)
    @property
    def sigma(self):return self.width*self.sigma_ratio

class CategoricalCNN(CNN):
    """forward() returns SIX expected Q-values; logits() returns [B,6,K]."""
    def __init__(self,in_channels,num_actions,config):
        super().__init__(in_channels,num_actions)
        self.num_actions=num_actions;self.value_config=config
        self.output=nn.Linear(256,num_actions*config.num_bins)
        # Symmetric default support + near-uniform initial probabilities => Q near zero.
        nn.init.normal_(self.output.weight,std=config.head_init_std);nn.init.zeros_(self.output.bias)
        self.register_buffer('centers',torch.linspace(config.v_min,config.v_max,config.num_bins))
        self.register_buffer('edges',torch.linspace(config.v_min-config.width/2,
                             config.v_max+config.width/2,config.num_bins+1))
    def logits(self,x):
        h=F.relu(self.conv(x));h=F.relu(self.fc_hidden(h.flatten(1)))
        return self.output(h).reshape(-1,self.num_actions,self.value_config.num_bins)
    def expected(self,logits):return (logits.softmax(-1)*self.centers).sum(-1)
    def forward(self,x):return self.expected(self.logits(x))

@torch.no_grad()
def gaussian_targets(target,edges,sigma):
    """Integrate a Gaussian into bins and normalize its finite-interval mass.

    Clamp target means to first/last centers, never rewards. erfc branches avoid
    subtracting two CDFs close to one in positive tails. Targets are detached.
    """
    centers=(edges[:-1]+edges[1:])/2
    y=target.detach().reshape(-1).clamp(centers[0],centers[-1])
    a=(edges[:-1][None,:]-y[:,None])/(sigma*math.sqrt(2))
    b=(edges[1:][None,:]-y[:,None])/(sigma*math.sqrt(2))
    negative=.5*(torch.erfc(-b)-torch.erfc(-a))
    positive=.5*(torch.erfc(a)-torch.erfc(b))
    masses=torch.where(a>=0,positive,negative).clamp_min(0)
    return masses/masses.sum(-1,keepdim=True).clamp_min(torch.finfo(masses.dtype).tiny)

def hl_gauss_loss(selected_logits,targets,model):
    q=gaussian_targets(targets,model.edges,model.value_config.sigma)
    logp=F.log_softmax(selected_logits,dim=-1)
    return -(q*logp).sum(-1).mean(),q

def build_fast(in_channels,num_actions,config=None):
    if config is None:config=ValueConfig()
    if isinstance(config,dict):config=ValueConfig(**config)
    config.validate()
    m=CategoricalCNN(in_channels,num_actions,config) if config.loss!='mse' else CNN(in_channels,num_actions)
    m.num_actions=num_actions
    return m

def model_spec(model):
    if isinstance(model,CategoricalCNN):return dict(kind='categorical',value_config=asdict(model.value_config))
    return dict(kind='scalar')

def model_from_bundle(bundle,key,device):
    spec=bundle.get('model_specs',{}).get(key,dict(kind='scalar'))
    if spec['kind']=='categorical':
        m=build_fast(bundle['in_channels'],bundle['num_actions'],spec['value_config'])
    elif spec['kind']=='scalar':
        m=CNN(bundle['in_channels'],bundle['num_actions']);m.num_actions=bundle['num_actions']
    else:raise ValueError('Unknown model specification')
    m.load_state_dict(bundle[key]);m.output_semantics='action_logits' if key=='meta' else 'raw_q'
    return m.to(device)
