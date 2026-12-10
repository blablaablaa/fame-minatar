#!/usr/bin/env python3
import importlib,sys
from importlib.metadata import version
required={'numpy':'1.26.4','scipy':'1.13.1','matplotlib':'3.9.2','pandas':'2.2.3','gym':'0.26.2','tqdm':'4.67.1','cloudpickle':'3.1.1'}
failed=False
for name,want in required.items():
    try:
        importlib.import_module(name);got=version(name)
        print(f'{name}: {got} (pinned {want})')
        if got!=want:print('  Version differs; record and resolve before a controlled comparison.')
    except Exception as e:print(f'{name}: FAILED {e}');failed=True
try:
    import torch
    print('Python:',sys.version.split()[0]);print('PyTorch:',torch.__version__,'CUDA wheel:',torch.version.cuda)
    print('CUDA available on this node:',torch.cuda.is_available())
    if not str(torch.__version__).startswith('2.6.0'):print('PyTorch differs from the pinned version.')
except Exception as e:print('PyTorch FAILED:',e);failed=True
raise SystemExit(1 if failed else 0)
