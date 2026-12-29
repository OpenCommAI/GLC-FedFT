from __future__ import annotations
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset,Subset,TensorDataset
import train as reference
EXTRA_STEPS=2
EXTRA_BATCH=24

def require(condition,message):
    if not condition:raise ValueError(message)

def round_learning_rate(rnd,rounds=200,maximum=.001,minimum=.00001):
    if rounds==200 and 201<=rnd<=300:return minimum
    require(rounds>=2 and 1<=rnd<=rounds and 0<minimum<=maximum,'Invalid cross-round cosine schedule')
    return minimum+.5*(maximum-minimum)*(1+math.cos(math.pi*(rnd-1)/(rounds-1)))

def labels_of(dataset):
    if isinstance(dataset,Subset):return labels_of(dataset.dataset)[torch.as_tensor(dataset.indices,dtype=torch.long)]
    if isinstance(dataset,TensorDataset):return dataset.tensors[1].detach().cpu().long()
    if hasattr(dataset,'labels'):return torch.as_tensor(dataset.labels,dtype=torch.long)
    return torch.tensor([int(dataset[i][1]) for i in range(len(dataset))],dtype=torch.long)

class PairedDataset(Dataset):
    def __init__(self,raw,enhanced=None):
        self.raw=raw;self.enhanced=enhanced
        if enhanced is not None:
            require(len(raw)==len(enhanced) and torch.equal(labels_of(raw),labels_of(enhanced)),
                    'Raw/enhanced identities or label order differ')
    def __len__(self):return len(self.raw)
    def __getitem__(self,index):
        raw,label=self.raw[index]
        if self.enhanced is None:return raw,label
        image,other=self.enhanced[index];require(int(label)==int(other),'Paired label differs')
        return raw,image,label

def objective(student,images,labels,enhanced=None):
    logits=student(images);raw_ce=F.cross_entropy(logits,labels)
    if enhanced is None:return raw_ce
    other=student(enhanced)
    consistency=.5*(F.kl_div(F.log_softmax(logits,1),F.softmax(other.detach(),1),reduction='batchmean')+
        F.kl_div(F.log_softmax(other,1),F.softmax(logits.detach(),1),reduction='batchmean'))
    return .5*raw_ce+.5*F.cross_entropy(other,labels)+.08*consistency

def train_student(student,raw,enhanced,args,heartbeat,rnd,cid,*,extra=False):
    """Train only supplied train records; use the local training split."""
    require(not extra or len(raw)==EXTRA_BATCH*EXTRA_STEPS,'Extra training must use exactly48 train records')
    student.train();anchor=reference.cpu_state(student);lr=round_learning_rate(rnd)
    optimizer=torch.optim.Adam(student.parameters(),lr=lr,weight_decay=2e-4)
    batch=EXTRA_BATCH if extra else args.batch_size;epochs=1 if extra else args.student_epochs
    iterator=reference.loader(PairedDataset(raw,enhanced),batch,not extra,rnd*1_000_000+cid+123)
    samples=0;loss_sum=0.;steps=0
    for epoch in range(epochs):
        for index,values in enumerate(iterator):
            if enhanced is None:images,labels=values;other=None
            else:images,other,labels=values;other=other.to(args.device)
            optimizer.zero_grad(set_to_none=True)
            loss=objective(student,images.to(args.device),labels.to(args.device),other)
            require(bool(torch.isfinite(loss)),'Non-finite Student training objective');loss.backward()
            require(all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in student.parameters()),'Non-finite Student gradient')
            optimizer.step();n=labels.numel();samples+=n;loss_sum+=loss.item()*n;steps+=1
            heartbeat.update('extra_student_training' if extra else 'student_training',False,
                round=rnd,client=cid,epoch=epoch,batch=index,samples=samples,student_lr=lr)
    expected=len(raw)*epochs
    require(samples==expected and (not extra or steps==EXTRA_STEPS),'Student sample/update budget differs')
    with torch.no_grad():
        for name,parameter in student.named_parameters():
            previous=anchor[name].to(parameter.device);parameter.copy_(previous+.85*(parameter-previous))
    return reference.cpu_state(student),{'samples':samples,'loss':loss_sum/samples,'optimizer_steps':steps,'lr':lr}

def extra_indices(raw,seed,rnd,cid):
    require(len(raw)>=48,'Insufficient train records for matched extra steps')
    generator=torch.Generator().manual_seed(reference.seed_for(seed,'extra_subset',rnd,cid))
    return torch.randperm(len(raw),generator=generator)[:48].tolist()
