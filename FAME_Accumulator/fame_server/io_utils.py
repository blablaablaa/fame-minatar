from pathlib import Path
import json, os, csv, time, contextlib, random
import numpy as np
import torch

def safe(v):
    if isinstance(v, (Path,torch.device)): return str(v)
    if isinstance(v,np.generic): return v.item()
    if isinstance(v,np.ndarray): return v.tolist()
    if isinstance(v,dict): return {str(k):safe(x) for k,x in v.items()}
    if isinstance(v,(list,tuple)): return [safe(x) for x in v]
    return v

def json_write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.tmp')
    temp.write_text(json.dumps(safe(value),indent=2,allow_nan=False))
    os.replace(temp,path)

def torch_write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.tmp');torch.save(value,temp);os.replace(temp,path)

def csv_append(path,row):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    exists=path.exists() and path.stat().st_size>0
    with path.open('a',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(row));
        if not exists: writer.writeheader()
        writer.writerow(safe(row));f.flush()

def state_cpu(model): return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}

@contextlib.contextmanager
def preserve_rng():
    py=random.getstate();nr=np.random.get_state();tr=torch.get_rng_state()
    cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try: yield
    finally:
        random.setstate(py);np.random.set_state(nr);torch.set_rng_state(tr)
        if cuda is not None: torch.cuda.set_rng_state_all(cuda)

@contextlib.contextmanager
def working_dir(path):
    before=Path.cwd();os.chdir(path)
    try: yield
    finally: os.chdir(before)

class Tee:
    def __init__(self,*streams): self.streams=streams
    def write(self,s):
        for f in self.streams:f.write(s);f.flush()
        return len(s)
    def flush(self):
        for f in self.streams:f.flush()
    def isatty(self):return False
