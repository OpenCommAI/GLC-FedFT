'''Shared training and evaluation utilities for Figure 4.'''
import contextlib, hashlib, json, os, random, time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

def now(): return datetime.now(timezone.utc).isoformat()
def atomic_json(path,value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name('.'+path.name+'.tmp')
    with temporary.open('w',encoding='utf-8') as handle:
        json.dump(value,handle,indent=2,allow_nan=False); handle.flush(); os.fsync(handle.fileno())
    temporary.replace(path)
def atomic_save(path,value):
    path=Path(path); temporary=path.with_name('.'+path.name+'.tmp')
    with temporary.open('wb') as handle:
        torch.save(value,handle); handle.flush(); os.fsync(handle.fileno())
    temporary.replace(path)
def cpu_state(module): return {k:v.detach().cpu().clone() for k,v in module.state_dict().items()}
def seed_for(*parts): return int.from_bytes(hashlib.sha256('|'.join(map(str,parts)).encode()).digest()[:4],'little')
def rng_state():
    return {'python':random.getstate(),'numpy':np.random.get_state(),'torch':torch.get_rng_state(),
            'cuda':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}
def restore_rng(state):
    random.setstate(state['python']); np.random.set_state(state['numpy']); torch.set_rng_state(state['torch'])
    if state['cuda'] is not None: torch.cuda.set_rng_state_all(state['cuda'])
@contextlib.contextmanager
def isolated_seed(seed):
    previous=rng_state(); random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    try: yield
    finally: restore_rng(previous)
def autocast(device): return contextlib.nullcontext()
def sync(device):
    if str(device).startswith('cuda'): torch.cuda.synchronize(device)
def loader(ds,batch,shuffle=False,seed=0,num_workers=0,pin_memory=False):
    workers=max(0,int(num_workers))
    return DataLoader(ds,batch_size=batch,shuffle=shuffle,num_workers=workers,
                      pin_memory=bool(pin_memory),persistent_workers=workers>0,
                      prefetch_factor=2 if workers>0 else None,
                      generator=torch.Generator().manual_seed(int(seed)))
def batches(iterator,limit=0):
    for index,value in enumerate(iterator):
        if limit and index>=limit: break
        yield index,value
class Heartbeat:
    def __init__(self,path,profile): self.path=path; self.profile=profile; self.last=0
    def update(self,phase,force=True,**fields):
        if not force and time.monotonic()-self.last<10: return
        value={'profile':self.profile,'pid':os.getpid(),'phase':phase,'updated_at':now(),**fields}
        atomic_json(self.path,value); print(json.dumps(value),flush=True); self.last=time.monotonic()
def tensor_state_sha256(*states,extra=''):
    """Content digest for immutable feature-cache inputs; paths are excluded."""
    digest=hashlib.sha256(str(extra).encode())
    for state in states:
        for name,value in sorted(state.items()):
            tensor=value.detach().cpu().contiguous()
            digest.update(name.encode());digest.update(str(tensor.dtype).encode())
            digest.update(json.dumps(list(tensor.shape)).encode())
            digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()
def peaks(device):
    if not str(device).startswith('cuda'): return {}
    return {'peak_allocated_bytes':torch.cuda.max_memory_allocated(device),'peak_reserved_bytes':torch.cuda.max_memory_reserved(device)}

@torch.no_grad()
def evaluate(module,ds,batch,args,heartbeat,phase,rnd,cid=-1,is_fm=False):
    module.eval(); total=correct=0; loss=0.
    for index,(images,labels) in batches(loader(ds,batch),args.smoke_max_batches):
        images=images.to(args.device); labels=labels.to(args.device)
        with autocast(args.device) if is_fm else contextlib.nullcontext(): logits=module(images).float()
        value=F.cross_entropy(logits,labels,reduction='sum')
        if not torch.isfinite(value): raise RuntimeError('Non-finite evaluation')
        total+=labels.numel(); correct+=(logits.argmax(1)==labels).sum().item(); loss+=value.item()
        heartbeat.update(phase,False,round=rnd,client=cid,batch=index)
    if total<1:raise RuntimeError('Empty evaluation dataset')
    return {'loss':loss/total,'accuracy':correct/total,'samples':total}
