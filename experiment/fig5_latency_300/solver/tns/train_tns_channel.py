"""Fig. 5: two-scale resource updates adapted from Yang et al. (2025), Case 2.
No queueing-model or numerical replication is claimed. Training is label-free.
The random-CSI policy sees an iid bootstrap from the training pool. A separate
current-CSI control uses the real channel. Only the scorer uses per-device F,S.
"""
import argparse, csv, hashlib, json, math, time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from rank_fig5_model import HERE,HeldOutRound,STEPS

K, MIN, OUTER, INNER, BATCH = 20, 5, 10, 10, 128
TRAIN_SEED, VAL_SEED, TEST_SEED, OFFSET = 42, 127033, 93, 1000000
ARMS=['tns_channel','tns_csi']
GRID=[(lr,1.) for lr in (.01,.03,.06)]
CPU_MIN, THRESH = .055,.6
DTYPE=torch.float64
FILES=['train_tns_channel.py','rank_fig5_model.py','config/config_1.json','config/config_2.json','test128.npy','test_channel.json']

def sample(gen):
    d=torch.rand((BATCH,K),generator=gen)*490+10
    pl=128.1+37.6*torch.log10(d/1000.)
    beta=1./(10**(pl/10.))
    r=torch.sqrt(-2*torch.log(torch.rand((BATCH,K),generator=gen)+1.e-8))
    return (torch.sqrt(beta)*r*1.e3).clamp_min(1.e-3)

def raw(h):return h.contiguous().numpy().astype('<f4',copy=False).tobytes()
def digest(value):return hashlib.sha256(value).hexdigest()
def save(name,records):
    with (HERE/name).open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)


def rate(h,width):
    # amplitude and MHz -> Mbit/s
    return width*torch.log2(1.+1.2*h.square()/(1.e-15*width+1.e-12))+1.e-18

def mapped(s):
    ps,bw,cpu=s.unbind(-2)
    return torch.sigmoid(ps),torch.softmax(bw,-1),CPU_MIN+(1.-2.*CPU_MIN)*torch.sigmoid(cpu)

def hard_mask(p):
    hard=(p>THRESH).to(p.dtype)
    short=hard.sum(-1)<MIN
    hard=hard.scatter(-1,p.topk(MIN,dim=-1).indices,1.)
    return hard,short

def resources(s):
    # Projection onto the true constraints is applied at the output.
    p,w,q=mapped(s)
    hard,short=hard_mask(p)
    z=hard+(p-p.detach())
    x=15.*w/((z*w).sum(-1,keepdim=True))
    return z,x,q,p,short

class Scorer:
    def __init__(self,case,device):
        assert (case.count,case.budget,case.global_work,case.personal_work,case.deadline)==(20,15e6,800000000,600000000,6.)
        assert case.scenario['N_up']==case.scenario['N_dp']==1.e-21
        assert case.scenario['P_up']==case.scenario['P_dp']==1.2
        assert np.array_equal(case.upload_bits,case.download_bits)
        self.cap=torch.as_tensor(case.fmax,dtype=DTYPE,device=device)
        self.bits=torch.as_tensor(case.upload_bits,dtype=DTYPE,device=device)/1.e6

    def __call__(self,s,h):
        # Score the fixed decisions using per-client hardware and REAL link rates.
        z,x,q,p,short=resources(s)
        down=self.bits/rate(h,.75)
        upload=self.bits/rate(h,x)
        trained=torch.maximum(.8/(q*self.cap),.60/((1.-q)*self.cap))
        delay=(down+z*(trained+upload)+(1-z)*.60/self.cap).amax(-1)
        fg=z*q*self.cap
        return delay,(z,z*x*1.e6,self.cap-fg,fg,p),short

class TwoScale(nn.Module):
    # Initialization and domain constraints follow the existing TNS adaptation.
    # There is no per-device learnable weight or learned channel-rate vector.
    def __init__(self,bias,device):
        super().__init__()
        self.alpha=nn.Parameter(torch.full((OUTER,),math.log(math.expm1(.5)),device=device,dtype=DTYPE))
        self.beta=nn.Parameter(torch.full((INNER,),math.log(3.),device=device,dtype=DTYPE))
        self.gamma=nn.Parameter(torch.full((OUTER,),math.log(math.expm1(3.)),device=device,dtype=DTYPE))
        self.bias=bias

def barrier(paths,gamma,beta,previous):
    # Inner loop replaces the queue root in Eq. 28 by the stationarity
    # equation of t - sum_i log(t-d_i) / (K gamma) for the FL makespan.
    mu=1./(K*gamma)
    floor=paths.amax(-1,keepdim=True)+mu
    t=floor if previous is None else torch.maximum(previous,floor)
    for j in range(INNER):
        inv=(t-paths).reciprocal()
        grad=1-mu*inv.sum(-1,keepdim=True)
        hess=mu*inv.square().sum(-1,keepdim=True)
        t=torch.maximum(floor,t-beta[:,j,None,None]*grad/hess)
    return t,mu/(t-paths)

def policy(models,observed,nominal,training):
    # observed shape [trials,batch,users]. No physical evaluation data here.
    # All clients share the same nominal GHz and Mbit throughout all layers.
    cap,bits=nominal
    assert isinstance(cap,float) and isinstance(bits,float)
    hits=[]
    alpha=F.softplus(torch.stack([m.alpha for m in models]))
    beta=torch.sigmoid(torch.stack([m.beta for m in models]))
    gamma=1.+F.softplus(torch.stack([m.gamma for m in models]))
    with torch.enable_grad():
        s=observed.new_zeros((*observed.shape[:-1],3,K))
        s[...,0,:]=observed.new_tensor([m.bias for m in models])[:,None,None]
        s[...,2,:]=math.log((.2-CPU_MIN)/(1.-CPU_MIN-.2))
        s.requires_grad_(True)
        down=bits/rate(observed,.75)
        t=None
        for layer in range(OUTER):
            p,w,q=mapped(s)
            # Continuous relaxation. Conditional bandwidth if i uploads,
            # with all other users contributing probability-weighted demand.
            x=15.*w/((p*w).sum(-1,keepdim=True)+(1.-p)*w)
            tpair=torch.maximum(.8/(cap*q),.60/(cap*(1.-q)))
            d=down+(1.-p)*(.60/cap)+p*(tpair+bits/rate(observed,x))
            t,weights=barrier(d,gamma[:,layer,None,None],beta,t)
            direction,=torch.autograd.grad(d,s,grad_outputs=weights,create_graph=training)
            unbounded=s-alpha[:,layer,None,None,None]*direction
            if training:
                hits.append((unbounded.detach().abs()>6.).flatten(1).sum(-1))
            s=unbounded.clamp(-6.,6.)
            if not training:
                s=s.detach().requires_grad_(True)
                t=t.detach()
    if training:
        for m,n_hits in zip(models,torch.stack(hits).sum(0).tolist()):
            m.projected=n_hits
    return s if training else s.detach()

def draw_proxy(pool,seed,batches=1):
    g=torch.Generator().manual_seed(seed+OFFSET)
    return pool[torch.randint(pool.numel(),(batches,BATCH,K),generator=g)]

def run(device):
    start=time.monotonic()
    torch.set_num_threads(1)
    torch.manual_seed(TRAIN_SEED)
    case=HeldOutRound()
    score=Scorer(case,device)
    nominal=(float(np.mean(case.fmax)),float(np.mean(case.upload_bits)/1.e6))
    rng=torch.Generator().manual_seed(TRAIN_SEED)
    train=torch.stack([sample(rng) for _ in range(STEPS)])
    val=sample(torch.Generator().manual_seed(VAL_SEED))
    test=torch.from_numpy(np.load(HERE/'test128.npy',allow_pickle=False))
    assert torch.equal(test[0],torch.tensor(case.h,dtype=torch.float32))
    seq=digest(raw(train))
    assert seq==json.loads((HERE/'test_channel.json').read_text())['training_sequence_sha256']
    pool=train.flatten()
    trp=draw_proxy(pool,TRAIN_SEED,STEPS)
    vap=draw_proxy(pool,VAL_SEED)[0]
    tep=draw_proxy(pool,TEST_SEED)[0]
    reserved=torch.cat([val,test])
    assert len(set(map(raw,reserved)))==2*BATCH
    reserved_rows=set(map(raw,reserved))
    for c in (train,trp,vap,tep):
        assert not any(raw(x) in reserved_rows for x in c.reshape(-1,K))
    assert len(set(map(raw,tep)))==BATCH
    np.savez_compressed(HERE/'proxy_inputs.npz',training=trp.numpy(),validation=vap.numpy(),test=tep.numpy())
    def move(h):return h.to(device=device,dtype=DTYPE)
    val,vap=move(val),move(vap)
    # Batch independent models for efficiency. No trainable parameter sharing across trials.
    n=len(GRID)
    models=[TwoScale(bias,device) for _ in ARMS for lr,bias in GRID]
    opt=torch.optim.AdamW([dict(params=m.parameters(),lr=lr) for m,(lr,_) in zip(models,GRID*2)])
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=STEPS,eta_min=1.e-6)
    def paired(h,proxy,k=n):
        return torch.cat([proxy[None].expand(k,-1,-1),h[None].expand(k,-1,-1)],0)
    def decision(h,proxy,training):
        return policy(models,paired(h,proxy),nominal,training)
    # Test permutation equivariance and the barrier derivative using validation inputs.
    with torch.no_grad():
        observed=paired(val,vap)
        unchanged=decision(val,vap,False)
        flipped=decision(val.flip(-1),vap,False)
        torch.testing.assert_close(unchanged[:n],flipped[:n])
        torch.testing.assert_close(unchanged[n:].flip(-1),flipped[n:])
    dummy=torch.linspace(.2,1.4,20,device=device,dtype=DTYPE).reshape(1,1,K).requires_grad_()
    level,w=barrier(dummy,4.,dummy.new_full((1,INNER),.75),None)
    manual=torch.autograd.grad((level.detach()-torch.log(level.detach()-dummy).mean(-1)/4.).sum(),dummy)[0]
    torch.testing.assert_close(w,manual)
    print('Channel isolation and Newton barrier checks passed. Nominal GHz/Mbit',nominal,flush=True)
    logs,vals,states=[],[],[]
    for step,(real,aux) in enumerate(zip(train,trp),1):
        h,proxy=move(real),move(aux)
        lrs=[group['lr'] for group in opt.param_groups]
        opt.zero_grad(set_to_none=True)
        s=decision(h,proxy,True)
        delay,_,_=score(s,h)
        mean=delay.mean(-1)
        # Bandwidth is enforced by projection. Use the MDU batch deadline loss.
        loss=mean+F.softplus(mean-6.)
        assert torch.isfinite(loss).all()
        loss.sum().backward()
        norms=[torch.nn.utils.clip_grad_norm_(m.parameters(),.5,error_if_nonfinite=True).item() for m in models]
        opt.step()
        scheduler.step()
        if step==1:
            assert all((getattr(m,a).grad.abs().max().item()>0) for m in models for a in ('alpha','beta','gamma'))
        states.append([{k:v.detach().cpu().clone() for k,v in m.state_dict().items()} for m in models])
        with torch.no_grad():
            vd,alloc,short=score(decision(val,vap,False),val)
            valid=vd.mean(-1).cpu().numpy()
            vals.append(valid)
            counts=alloc[0].sum(-1).mean(-1).tolist()
            filled=short.sum(-1).tolist()
        for i,(lr,bias) in enumerate(GRID*2):
            logs.append(dict(arm=ARMS[i//n],iteration=step,trial=i%n,lr=lr,bias=bias,actual_lr=lrs[i],
                    q0=.2,projection_hits=models[i].projected,gradient_norm=norms[i],training_batch_sha256_float32_le=digest(raw(real)),
                    decision_batch_sha256=digest(raw(aux if i<n else real)),
                    validation_s=valid[i],validation_count=counts[i],validation_fills=filled[i],
                    mean_train_s=mean[i].item(),objective=loss[i].item()))
        if step==1 or step%50==0:print('Validation',step,np.round(valid,4).tolist(),round(time.monotonic()-start,1),flush=True)
    save('tns_validation.csv',logs)
    vals=np.stack(vals)
    criteria=(vals[-30:].mean(0)+vals[-100:].std(0)+.2*vals.mean(0)).reshape(2,n)
    winners=criteria.argmin(-1)
    indices=[idx*n+int(w) for idx,w in enumerate(winners)]
    print('Validation picks',indices,winners,flush=True)
    desc=dict(arms=ARMS,reference='10.1109/TCOMM.2025.3615742',adaptation='TNS-Channel, two-scale FL latency barrier, no labels',
        outer=OUTER,inner=INNER,trainable_parameters=sum(p.numel() for p in models[0].parameters()),updates=STEPS,
        train_seed=TRAIN_SEED,validation_seed=VAL_SEED,test_seed=TEST_SEED,
        proxy_seed_offset=OFFSET,nominal_GHz=nominal[0],nominal_Mbit=nominal[1],
        validation_hash=digest(raw(val.cpu())),test_hash=digest(raw(test)),training_hash=seq,
        train_proxy_hash=digest(raw(trp)),test_proxy_hash=digest(raw(tep)),val_proxy_hash=digest(raw(vap.cpu())),
        min_uploaders=MIN,threshold=THRESH,clip=.5,cpu_min=CPU_MIN,
        q0=.2,logit_limit=6.,trials=GRID,score=criteria.tolist(),winners=winners.tolist(),torch_version=torch.__version__,device=str(device),
        selection='per arm min mean(validation last 30) + sd(validation last 100) + 0.2*mean(all validation)',
        source_hashes={n:digest((HERE/n).read_bytes()) for n in FILES})
    (HERE/'tns_protocol.json').write_text(json.dumps(desc,indent=2))
    test,tep=move(test),move(tep)
    # Actual channel is used as decision input in the control arm only.
    chosen=[models[i] for i in indices]
    stream=[[row[i] for i in indices] for row in states]
    traces=[]
    arr={key:[] for key in ['mask','b_hz','fp_ghz','fg_ghz','p']}
    with torch.no_grad():
        for j,row in enumerate(stream,1):
            for m,state in zip(chosen,row):
                m.load_state_dict(state)
                m.eval()
            obs=paired(test,tep,1)
            s=policy(chosen,obs,nominal,False)
            delays,alloc,short=score(s,test)
            # Same 128 independent decision proxies applied to the *same* first test row.
            sweep=score(s[:1],test[:1])[0][0]
            torch.testing.assert_close(sweep[0],delays[0,0])
            z,b,fp,fg,p=alloc
            assert torch.isfinite(delays).all() and torch.all(z.sum(-1)>=MIN)
            torch.testing.assert_close(b.sum(-1),b.new_full((2,BATCH),15.e6))
            torch.testing.assert_close((fp+fg),score.cap.expand_as(fp))
            for key,a in zip(arr,alloc):arr[key].append(a.cpu().numpy())
            for i,arm in enumerate(ARMS):
                traces.append(dict(arm=arm,iteration=j,round51_s=delays[i,0].item(),mean_test_s=delays[i].mean().item(),
                    round51_count=int(z[i,0].sum()),mean_count=z[i].sum(-1).mean().item(),
                    round51_filled=int(short[i,0]),filled=int(short[i].sum()),
                    max_score=p[i,0].max().item(),above_threshold=int((p[i,0]>THRESH).sum()),
                    round51_128_proxy_mean_s=sweep.mean().item() if i==0 else ''))
            if j==1 or j%100==0:print('Test',j,delays[:,0].tolist(),delays.mean(-1).tolist(),flush=True)
    np.savez_compressed(HERE/'tns_alloc.npz',**{k:np.stack(v) for k,v in arr.items()})
    save('tns_test.csv',traces)
    torch.save(stream,HERE/'tns_states.pt')
    print('Done',round(time.monotonic()-start,1),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('method',choices=['TNS'])
    parser.add_argument('--device',default='cuda:0')
    run(torch.device(parser.parse_args().device))
