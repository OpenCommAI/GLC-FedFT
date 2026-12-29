"""Same training stream, Eq. 13, independent tuning set. Test after configuration selection."""
import math, copy, argparse, csv, hashlib, json, time, sys, random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from run_rank_unfolded import sample_channels, channel_bytes, TRAIN_SEED
from rank_fig5_model import HERE, HeldOutRound, STEPS, TEST_SEED
sys.path.insert(0,str(HERE/'legacy_src'))
from dotdic import DotDic
from unfolding_allnetwork import DeepUnfoldedPDD, DU_COMPUTE_TEMPERATURE
from unfolding_allnetwork_meta import DeepUnfoldedPDDMeta

BATCH=128
L=50
K=20
VAL_SEED=127033
MIN_SELECTED=5
# The same grid is used for both methods. No test trajectory enters selection.
TRIALS=[(rate,log) for log in (False,True) for rate in (.0025,.005,.01)]
HORIZONS=[300 for _ in TRIALS]
HASH_FILES=['train_stable.py','test128.npy','config/config_1.json','config/config_2.json','test_channel.json',
            'rank_fig5_model.py','run_rank_unfolded.py','legacy_src/unfolding_allnetwork.py',
            'legacy_src/unfolding_allnetwork_meta.py','legacy_src/dotdic.py']
def digest(f):
    return hashlib.sha256((HERE/f).read_bytes()).hexdigest()
def train_stream(cfg):
    train_generator=torch.Generator(device='cpu').manual_seed(TRAIN_SEED)
    sets=[sample_channels(BATCH,K,500,train_generator) for _ in range(STEPS)]
    val=sample_channels(BATCH,K,500,torch.Generator(device='cpu').manual_seed(VAL_SEED))
    tests=torch.from_numpy(np.load(HERE/'test128.npy',allow_pickle=False))
    reserved=torch.cat([val,tests])
    assert len({channel_bytes(r) for r in reserved})==2*BATCH
    prior=json.loads((HERE/'test_channel.json').read_text())
    assert hashlib.sha256(b''.join(map(channel_bytes,sets))).hexdigest()==prior['training_sequence_sha256']
    for batch in sets:
        assert not torch.isclose(batch[:,None,:],reserved[None,:,:],rtol=1e-6,atol=1e-9).all(-1).any()
    return sets,val,tests

def stack_clients(models):
    # Share parameters between layers, never between clients or training trials.
    def stack(name,attr):
        return torch.stack([getattr(getattr(u,name),attr) for m in models for u in m.user_nets])
    blocks=[]
    for n in ('1','2','3'):
        blocks.append((stack('fc'+n,'weight').transpose(1,2),stack('fc'+n,'bias')[:,None],
                       stack('ln'+n,'weight')[:,None],stack('ln'+n,'bias')[:,None]))
    heads=('z_head','bw_weight_head','compute_ratio_head')
    head_w=torch.cat([stack(name,'weight') for name in heads],dim=1).transpose(1,2)
    head_b=torch.cat([stack(name,'bias') for name in heads],dim=1)[:,None]
    return blocks,head_w,head_b

def activate_heads(raw,temperature):
    # Only the compute ratio is temperature-scaled. The two other logits pass unchanged.
    if temperature==1.0:
        return torch.sigmoid(raw)
    return torch.sigmoid(torch.cat((raw[...,:2],raw[...,2:]/temperature),dim=-1))

def clients(x,params,temperature):
    # [config, batch, user, features] -> [config * user, batch, features]
    n,b,k,d=x.shape
    v=x.transpose(1,2).reshape(n*k,b,d)
    blocks,hw,hb=params
    for j,(w,bias,gamma,beta) in enumerate(blocks):
        v=F.relu(F.layer_norm(torch.bmm(v,w)+bias,(32,))*gamma+beta)
        if j==0:skip=v
    y=activate_heads(torch.bmm(v+skip,hw)+hb,temperature)
    return y.reshape(n,k,b,3).transpose(1,2).unbind(-1)

def channel_features(h,log):
    # Scale the network input only. Keep the physical channel untouched for rates.
    return torch.where(log,torch.log10(h.clamp_min(.001)/.001)/3.,h)

def server_violation(num,inner):
    # Exact legacy DU constants for N=2, eta_max=.01, global_loss_norm=0.
    a=55./20+1.e-6+0.004/(1. if inner else 12.)-16.e-6/19.
    return torch.relu(a+16.e-6/19./num.clamp_min(1.)-.01)

def forward(models,h,log,meta,cap,budget,training):
    n=len(models)
    state=channel_features(h.unsqueeze(0).expand(n,-1,-1),log)
    weights=stack_clients(models)
    if meta:
        rho=torch.stack([m.meta(state[j]) for j,m in enumerate(models)],dim=0)
    else:
        rho=torch.stack([m.rou for m in models],dim=0)
    z=torch.zeros_like(state)
    share=torch.zeros_like(z)
    l1=torch.full_like(z[:,:,:1],.1)
    l2=torch.full_like(l1,.1)
    for j in range(L):
        used=share.sum(-1,keepdim=True)
        count=z.sum(-1,keepdim=True)
        if meta:
            r1=rho[:,:,j,:]
            features=[used,1-used,count/K,l1,state,r1]
        else:
            r1=rho[:,j,0,None,None]
            r2=rho[:,j,1,None,None]
            # Normalize other-client bandwidth, count, and dual input features.
            features=[used-share,(count-z)/K,used,1-used,l1/(1+l1),l2/(1+l2),state]
        x=torch.stack([f.expand_as(state) for f in features],dim=-1)
        p,w,q=clients(x,weights,1.0 if meta else DU_COMPUTE_TEMPERATURE)
        # Train both policies with soft scores outside the guaranteed top five.
        # Validation and testing keep each method's original hard threshold.
        top = p.topk(MIN_SELECTED, dim=-1).indices
        if training:
            z=p.scatter(-1,top,1.)
            empty=torch.zeros_like(used,dtype=torch.bool)
        else:
            hard=(p>(.6 if meta else .5)).to(p.dtype)
            empty=hard.sum(-1,keepdim=True)<MIN_SELECTED
            z=hard.scatter(-1,top,1.)
        active=(w+.1)*z
        share=active/active.sum(-1,keepdim=True).clamp_min(1.e-8)
        # active already includes z. A second mask would square fractional scores.
        relative_error=share.sum(-1,keepdim=True)-1.
        if meta:
            l1=(.99*l1+.01*torch.relu(l1+r1*relative_error)).clamp(0.,10.)
        else:
            l1=torch.relu(l1+r1*relative_error.abs())
            l2=torch.relu(l2+r2*server_violation(z.sum(-1,keepdim=True),True))
    floor=.055  # Both policies reserve 5.5% for each task on selected clients.
    remain=cap*(1.-2*floor*z)
    fp=floor*z*cap+remain*q*z+cap*(1.-z)
    fg=floor*z*cap+remain*(1.-q)*z
    return (z,share*budget,fp,fg), (l1,r1,None if meta else l2,None if meta else r2),empty[...,0]

def objective(alloc,dual,h,cap,bits,meta,budget):
    z,b,fp,fg=alloc
    h2=1.2*h.square()
    def rate(width):return width*torch.log2(1.+h2/(1e-21*width+1e-12))
    dt=bits/(rate(budget/K)+1e-12)
    # Inactive users transmit nothing.
    live=z>0
    ut=torch.where(live,z*bits/(rate(torch.where(live,b,torch.ones_like(b)))+1e-12),0.)
    gt=torch.where(live,z*.8/torch.where(live,fg,torch.ones_like(fg)).clamp_min(1e-21),0.)
    mean=(dt+torch.maximum(gt,.60/fp.clamp_min(1e-21))+ut).max(-1).values.mean(-1)
    l1,r1,l2,r2=dual
    if meta:
        v=F.softplus((z*b).sum(-1,keepdim=True)-budget)+1.e-6
        penalty=(l1*v+.5*r1*v.square()).mean((1,2))+F.softplus(mean-6.)+1.e-6
    else:
        v=torch.relu((z*b).sum(-1,keepdim=True)/budget-1.)
        g=server_violation(z.sum(-1,keepdim=True),False)
        penalty=(l1*v+.5*r1*v.square()+l2*g+.5*r2*g.square()).mean((1,2))+torch.relu(mean-6.)
    return mean,mean+penalty

def save_csv(file,rows):
    with (HERE/file).open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def cpu_state(m):
    return {k:v.detach().cpu().clone() for k,v in m.state_dict().items()}

def run(method,device,on_validation=None):
    start=time.monotonic()
    slug=method.lower().replace('-','_')
    meta=method=='MDU-PDD'
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(42)
    random.seed(42)
    np.random.seed(42)
    problem=HeldOutRound()
    sce=DotDic(problem.scenario)
    par=DotDic(problem.training)
    assert (par.N,par.M,par.iterations,sce.clients,sce.max_bandwidth,sce.D_max)==(2,3,L,K,15e6,6)
    assert problem.personal_work==600000000 and problem.global_work==800000000
    batches,val,test=train_stream(par)
    print('Disjoint tuning, training and test sets verified',flush=True)
    if meta:
        orig=DeepUnfoldedPDDMeta(sce,par,problem.fmax,L,sce.max_bandwidth,hidden_dim=32)
    else:
        orig=DeepUnfoldedPDD(sce,par,problem.fmax,0.,torch.zeros(K),L,sce.max_bandwidth,hidden_dim=32)
    models=[copy.deepcopy(orig).to(device) for _ in TRIALS]
    cap=torch.tensor(problem.fmax,dtype=torch.float32,device=device)
    bits=torch.tensor(problem.upload_bits,dtype=torch.float32,device=device)
    logs=torch.tensor([trial[1] for trial in TRIALS],device=device).view(-1,1,1)
    val=val.to(device)
    # Regression check the batched, per-client MLP against each original user module.
    with torch.no_grad():
        q=6 if meta else 7
        sample=val.unsqueeze(-1).expand(-1,-1,q)
        check=clients(sample[None],stack_clients(models[:1]),1.0 if meta else DU_COMPUTE_TEMPERATURE)
        if not meta:
            plain=clients(sample[None],stack_clients(models[:1]),1.0)
            assert torch.equal(check[0],plain[0]) and torch.equal(check[1],plain[1])
            assert not torch.equal(check[2],plain[2])
        for i,u in enumerate(models[0].user_nets):
            z,w,r=u(sample[:,i])
            torch.testing.assert_close(check[1][0,:,i]+.1,w[:,0],rtol=1.e-4,atol=2.e-5)
            torch.testing.assert_close(check[2][0,:,i],r[:,0],rtol=1.e-4,atol=2.e-5)
            if meta:torch.testing.assert_close(check[0][0,:,i],z[:,0],rtol=1.e-4,atol=2.e-5)
            else:assert torch.equal((check[0][0,:,i]>.5).float(),z[:,0])
    groups=[dict(params=m.parameters(),lr=trial[0]) for m,trial in zip(models,TRIALS)]
    opt=torch.optim.AdamW(groups,betas=(.9,.999))
    second=TRIALS[0][0]
    sched=torch.optim.lr_scheduler.LambdaLR(opt,lr_lambda=lambda t: (0.005 if t < 9 else (0.00003+(second-0.00003)*.5*(1.+math.cos(math.pi*(t-9)/80)) if t < 89 else 1.e-6+(0.00003-1.e-6)*.5*(1.+math.cos(math.pi*(t-89)/211)))) / second) if on_validation else torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=STEPS,eta_min=1e-6)
    train_log=[]
    validation=[]
    # Keep 300 checkpoints on CPU in RAM. Only the validation winner sees the test set.
    weights=[]
    for j,h in enumerate(batches,1):
        lrs=[g["lr"] for g in opt.param_groups]
        h=h.to(device)
        opt.zero_grad(set_to_none=True)
        a,d,e=forward(models,h,logs,meta,cap,sce.max_bandwidth,True)
        with torch.no_grad():
            z_train,b_train=a[:2]
            assert (z_train.eq(1).sum(-1)>=MIN_SELECTED).all()
            soft_counts=((z_train>0)&(z_train<1)).sum((-1,-2)).tolist()
            maximum_bw_error=(b_train.sum(-1)-sce.max_bandwidth).abs().amax(-1).tolist()
        lat,loss=objective(a,d,h,cap,bits,meta,sce.max_bandwidth)
        loss.sum().backward()
        for m in models:nn.utils.clip_grad_norm_(m.parameters(),.5,error_if_nonfinite=True)
        opt.step()
        sched.step()
        if not torch.isfinite(loss).all():raise FloatingPointError(j)
        weights.append([cpu_state(m) for m in models])
        with torch.no_grad():
            a,d,e=forward(models,val,logs,meta,cap,sce.max_bandwidth,False)
            valid=objective(a,d,val,cap,bits,meta,sce.max_bandwidth)[0].cpu().numpy()
            validation.append(valid)
            assert np.isfinite(valid).all()
            counts=a[0].sum(-1).mean(-1).tolist()
            empty=e.sum(-1).tolist()
        key=hashlib.sha256(channel_bytes(h)).hexdigest()
        for i,(learning_rate,lg) in enumerate(TRIALS):
            train_log.append(dict(iteration=j,trial=i,cosine_steps=HORIZONS[i],actual_lr=lrs[i],lr=learning_rate,log_channel=int(lg),
                train_fractional_scores=soft_counts[i],train_max_abs_bw_error_hz=maximum_bw_error[i],
                training_batch_sha256_float32_le=key,train_latency_s=float(lat[i]),loss=float(loss[i]),
                validation_s=float(valid[i]),validation_count=counts[i],validation_min5_projected=empty[i]))
        if j==1 or j%25==0:print(method,TRIALS[0][0],'validation',j,np.round(valid,4),'elapsed',round(time.monotonic()-start,1),flush=True)
    if on_validation is not None:
        if not on_validation(train_log):
            return
    save_csv(slug+'_validation.csv',train_log)
    tail=np.array(validation,dtype=float)[-30:]
    # Independent validation only. Reward low terminal and trajectory delays and stable last 100 steps.
    val_all=np.array(validation,dtype=float)
    score=tail.mean(0)+val_all[-100:].std(0)+.2*val_all.mean(0)
    winner=int(np.argmin(score))
    del opt,sched
    model=models[winner].eval()
    print('Validation selection',winner,TRIALS[winner],'scores',np.round(score,4),flush=True)
    report=dict(method=method,selection='min validation last30 mean + last100 population SD + .2 * mean(all)', horizons=HORIZONS,cosine_steps=HORIZONS[winner],
                validation_seed=VAL_SEED,validation_hash=hashlib.sha256(channel_bytes(val)).hexdigest(),
                test_seed=TEST_SEED,test_hash=hashlib.sha256(channel_bytes(test)).hexdigest(),
                train_seed=TRAIN_SEED,score=score.tolist(),minimum_selected=MIN_SELECTED,winner=winner,trials=TRIALS,gradient_clip=0.5,
                torch_version=torch.__version__,source_hashes={f:digest(f) for f in HASH_FILES})
    (HERE/(slug+'_protocol.json')).write_text(json.dumps(report,indent=2))
    test=test.to(device)
    array={key:[] for key in ['mask','b_hz','fp_ghz','fg_ghz']}
    outcomes=[]
    with torch.no_grad():
        for j,state in enumerate(weights,1):
            model.load_state_dict(state[winner])
            a,d,e=forward([model],test,logs[winner:winner+1],meta,cap,sce.max_bandwidth,False)
            test_latency=objective(a,d,test,cap,bits,meta,sce.max_bandwidth)[0].item()
            solo=tuple(v[:,:1] for v in a)
            solo_d=tuple(v[:,:1] if v is not None and v.shape[1]>1 else v for v in d)
            first=objective(solo,solo_d,test[:1],cap,bits,meta,sce.max_bandwidth)[0].item()
            for name,tensor in zip(array,a):array[name].append(tensor[0].cpu().numpy())
            outcomes.append(dict(iteration=j,mean_test_s=test_latency,round51_s=first,round51_count=int(a[0][0,0].sum().item()),round51_min5_projected=int(e[0,0].item()),mean_count=a[0].sum(-1).mean().item(),
                                 final_layer_min5_projected=int(e.sum())))
            if j%50==0:print(method,'test',j,round(test_latency,6),'round51',round(first,6),flush=True)
    np.savez_compressed(HERE/(slug+'_alloc.npz'),**{k:np.stack(v) for k,v in array.items()})
    save_csv(slug+'_test.csv',outcomes)
    torch.save(weights[-1][winner],HERE/(slug+'_final.pt'))
    print('Completed',method,'elapsed',round(time.monotonic()-start,1),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('method',choices=['DU-PDD','MDU-PDD'])
    parser.add_argument('--device',default='cuda:0')
    args=parser.parse_args()
    run(args.method,torch.device(args.device))
