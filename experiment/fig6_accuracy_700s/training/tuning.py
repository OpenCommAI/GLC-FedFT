"""Shared training settings. No conditioning on method, test results or solver speed."""
import torch
from protocol import TUNING
from torch.nn import functional as F

SETTINGS = dict(
    protocol=TUNING["protocol"], global_batch_size=128, global_drop_last=False,
    global_batching="shuffle each epoch; fixed batches of 128 with final partial batch",
    global_initial_lr=0.0005,
    global_bn="server statistics through inception4d; adaptive LoRA blocks and auxiliary heads use batch statistics",
    local_initial_lr=0.001, local_batch_size=128,
    local_dropout_conv=0.10, local_dropout_fc=TUNING["local_dropout_fc"], local_enhanced_weight=TUNING["local_enhanced_weight"],
    local_crop_padding=0, local_hflip_probability=TUNING["local_hflip_probability"], augmentation_seed=42,
    augmentation_scope=TUNING["augmentation_scope"],
    global_target_percent=80, global_secondary_target_percent=82, local_target_percent=60,
    measured_local="max over rounds of the unweighted 20-client mean, plus full trailing-five peak",
    model_rng="per round for global updates; per round and client for small models",
)

def global_loader(data, generator):
    return torch.utils.data.DataLoader(
        data, batch_size=SETTINGS["global_batch_size"], shuffle=True,
        generator=generator, num_workers=0, pin_memory=torch.cuda.is_available(),
        drop_last=SETTINGS["global_drop_last"])

def global_batch_count(n):
    b = SETTINGS["global_batch_size"]
    return (n + b - 1) // b

def views(x, gen):
    """Crop with reflection padding and flip. Never modify the archived tensor."""
    pad = SETTINGS["local_crop_padding"]
    if pad == 0 and SETTINGS["local_hflip_probability"] == 0:
        return x
    n, c, h, w = x.shape
    if pad == 0:
        flip = torch.rand((n,1,1,1),generator=gen,device=x.device)<SETTINGS["local_hflip_probability"]
        return torch.where(flip, x.flip(-1), x)
    a = torch.arange(h,device=x.device)[None,:]
    b = torch.arange(w,device=x.device)[None,:]
    top, left = torch.randint(2*pad+1,(2,n,1), device=x.device,generator=gen)
    flip = torch.rand((n,1),generator=gen,device=x.device)<SETTINGS["local_hflip_probability"]
    r, col = a+top, torch.where(flip,w-1-b,b)+left
    offsets = (r[...,None]*(w+2*pad)+col[:,None,:]).reshape(n,1,h*w)
    packed = F.pad(x,(pad,pad,pad,pad),mode="reflect").flatten(2)
    return packed.gather(2,offsets.expand(-1,c,-1)).reshape_as(x)

def local_mix(raw_loss, enhanced_loss):
    mu=SETTINGS["local_enhanced_weight"]
    return (1-mu)*raw_loss+mu*enhanced_loss

def set_training_rng(round_id, client=None):
    # Dropout streams are independent of the other clients' batch counts.
    seed=SETTINGS["augmentation_seed"]+round_id*1000000+(0 if client is None else (client+1)*1000)
    torch.manual_seed(seed)
    return seed

@torch.no_grad()
def paired_views(dataset, cid, device, seed):
    x,y=dataset.get_dataset(cid,"train_personal").tensors
    gen=torch.Generator(device=device).manual_seed(seed+71)
    dataset.enhancer.eval()
    # Only one client is staged at a time. Bound device usage for large clients.
    cache_on_gpu = (device.type=="cuda" and x.shape[0] <= 17000)
    dst=device if cache_on_gpu else torch.device("cpu")
    first=torch.empty_like(x,device=dst)
    second=torch.empty_like(x,device=dst)
    for start in range(0,len(y),dataset.feature_batch_size):
        sl=slice(start,start+dataset.feature_batch_size)
        raw=views(x[sl].to(device),gen)
        with torch.autocast(device_type=device.type,enabled=device.type=="cuda"):
            enhanced=dataset.enhancer(raw)
        first[sl].copy_(raw)
        second[sl].copy_(enhanced.float())
    return first,second,y.to(dst)

def train_personal(trainer, cid, shuffle):
    model=trainer.get_or_create_local_model(cid)
    model.train()
    device=next(model.parameters()).device
    seed=set_training_rng(trainer.current_round,cid)
    if not trainer.use_enhanced_local:
        raise RuntimeError("Expected raw + enhanced local training")
    old=[p.detach().clone() for p in model.parameters()]
    opt=torch.optim.Adam(model.parameters(),lr=trainer.local_lr,weight_decay=1.e-4)
    decay=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=200)
    x,e,y=paired_views(trainer.dataset,cid,device,seed)
    b=trainer.local_batch_size
    for _ in range(trainer.local_epochs):
        order=torch.randperm(len(y),generator=shuffle).to(y.device)
        for ids in order.split(b):
            # Both branches use the same permutation and the exact same labels.
            raw=x.index_select(0,ids).to(device)
            enhanced=e.index_select(0,ids).to(device)
            target=y.index_select(0,ids).to(device)
            opt.zero_grad(set_to_none=True)
            a,f=model(torch.cat((raw,enhanced))).chunk(2)
            loss=local_mix(trainer.local_criterion(a,target),trainer.local_criterion(f,target))
            loss.backward()
            opt.step()
        decay.step()
    with torch.no_grad():
        return float(sum((p-v).square().sum() for p,v in zip(model.parameters(),old,strict=True)))
