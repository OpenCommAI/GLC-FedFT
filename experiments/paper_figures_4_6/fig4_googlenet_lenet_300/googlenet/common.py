"""Original full-data/random-student protocol; only foundation is GoogLeNet."""
from __future__ import annotations
import copy,hashlib,json,math
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import train as reference
from legacy_data import LegacyCache
from models import LeNet5

ROOT=Path(__file__).resolve().parent
EXPECTED_ROOT=Path('/data/hackx/wax/final_optimized_1103/experiments/googlenet_lenet/fig4_continue_300_20261214/g')
PROTOCOL='googlenet_original_three_extend300_v1'
CLIENTS=list(range(20));ROUNDS=300
ORIGINAL_RANDOM_SHA='d965c64746dd69542935da4c806b6d55344e7b19a0e7e96f993ba8597479135e'
ORIGINAL_CACHE_SHA='d1f242ac6466fc2dffb89b2994d4b651a56d27c11df346ae63b6d2f54c73efd8'
def require(value,message):
    if not value:raise ValueError(message)
def read_json(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()
def file_hash(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda:f.read(8*1024*1024),b''):h.update(part)
    return h.hexdigest()
def immutable_json(path,value):
    if Path(path).exists():require(read_json(path)==value,'Immutable input changed: '+str(path))
    else:reference.atomic_json(path,value)
def source_hashes():return {p.name:file_hash(p) for p in sorted(ROOT.glob('*.py')) if not p.name.startswith('test_')}
def schedule(seed=0):
    rng=np.random.RandomState(seed)
    return [sorted(rng.choice(20,10,replace=False,p=np.ones(20)/20).tolist()) for _ in range(300)]
def learning_rate(rnd):return 1e-5+.5*(.001-1e-5)*(1+math.cos(math.pi*(min(rnd,200)-1)/199))

class FullNativeCache:
    """Retain every original record; adapt only the foundation's input view."""
    def __init__(self,base):
        self.base=base;self.num_clients=base.num_clients;self.cache_root=base.cache_root
        self.legacy_project_root=base.legacy_project_root
        self._manifest=copy.deepcopy(base.manifest())
        self._manifest['source_cache_content_sha256']=self._manifest['sha256']
        self._manifest['fm_image_policy']='Native original CIFAR-normalized FP32 [3,32,32] for GoogLeNet'
        self._manifest['sample_policy']='Full original records/order/multiplicity; no validation holdout, caps, repartition or filtering'
    def get(self,cid,split):
        require(split in ('train_personal','train_global','test'),'This protocol has no validation split')
        return self.base.get(cid,split)
    def global_test(self):return self.base.global_test()
    def fm_view(self,dataset):return dataset
    def manifest(self):return copy.deepcopy(self._manifest)

def settings(device):
    require(ROOT==EXPECTED_ROOT and ROOT.resolve()==ROOT,'Wrong isolated original-protocol root')
    paths=read_json(ROOT/'inputs/paths.json');ref=read_json(ROOT/'inputs/reference_config.json')
    base=LegacyCache(paths['cache_root'],20,legacy_project_root=paths['legacy_project_root'])
    original=base.manifest();require(original['sha256']==ORIGINAL_CACHE_SHA,'Original dataset content changed')
    require(original['totals']['train_global']['samples']==50000 and original['totals']['train_personal']['samples']==253880
        and original['totals']['test']['samples']==10000,'Original full-data counts changed')
    args=SimpleNamespace(**ref);args.cache=FullNativeCache(base);args.device=device;args.seed=0
    args.cache_root=paths['cache_root'];args.model_dir=str(Path(paths['googlenet_checkpoint']).parent)
    args.legacy_project_root=paths['legacy_project_root'];args.smoke_max_batches=0;args.smoke_clients=0
    args.num_workers=0;args.pin_memory=False;args.batch_size=200;args.student_epochs=3
    args.eval_batch_size=256;args.feature_batch_size=256;args.fm_microbatch=200;args.fm_epochs=2
    args.cache_content_sha256=ORIGINAL_CACHE_SHA;args.cache_manifest_sha256=digest(args.cache.manifest())
    args.data_protocol_sha256=file_hash(ROOT/'inputs/data_protocol.json')
    # Compatibility name for the feature-bank identity; this is not a holdout.
    args.split_manifest_sha256=args.data_protocol_sha256
    args.schedule=schedule(0);args.schedule_sha256=digest(args.schedule)
    args.common_initialization_sha256=file_hash(ROOT/'inputs/random_student.pt')
    return args,paths,base,original

def random_student(device='cpu'):
    with reference.isolated_seed(0):student=LeNet5(num_classes=10).to(device)
    initial=reference.cpu_state(student)
    require(reference.tensor_state_sha256(initial)==ORIGINAL_RANDOM_SHA,'Random LeNet differs from original initial weights')
    return student,initial

def foundation_and_projector(args,paths,heartbeat):
    from googlenet_models import make_googlenet
    path=Path(paths['googlenet_checkpoint']).resolve();require(path.is_file(),'Missing original GoogLeNet checkpoint')
    info=path.stat();sha=file_hash(path)
    heartbeat.update('verifying_googlenet_checkpoint',False,path=str(path))
    model,projector=make_googlenet(path,device=args.device,projection_seed=reference.seed_for(0,'projector'),
        model_seed=reference.seed_for(0,'pretrained_model'),freeze_bn=False)
    manifest={'architecture':'GoogLeNet CIFAR32','checkpoint':str(path),'files':[{'name':path.name,'path':str(path),
        'bytes':info.st_size,'mtime_ns':info.st_mtime_ns,'sha256':sha}],
        'initial_model':model.metadata(),'projector_initial_sha256':reference.tensor_state_sha256(reference.cpu_state(projector)),
        'projection_seed':reference.seed_for(0,'projector'),'precision':'FP32','input':'Original CIFAR-normalized native32',
        'fm_training_bn':'Persistent serial trainer statistics; saved in progress',
        'feature_bn':'Frozen pretrained server statistics','student_initialization':'Original random seed0, no shared warmup'}
    return model,projector,manifest

def models_and_features(args,paths,base,base_manifest,heartbeat,profile):
    from prepare_googlenet_inputs import GoogLeNetInitialFeatures
    from googlenet_models import FrozenGoogLeNetProjector
    student,initial=random_student(args.device)
    metadata_only=profile=='local'
    if metadata_only:
        with reference.isolated_seed(reference.seed_for(0,'projector')):projector=FrozenGoogLeNetProjector().to(args.device)
        manifest=read_json(Path(paths['fixed_features'])/'model_manifest.json')
    else:_,projector,manifest=foundation_and_projector(args,paths,heartbeat)
    projection=reference.cpu_state(projector);args.model_manifest_sha256=digest(manifest)
    args.initial_features=GoogLeNetInitialFeatures(paths['fixed_features'],args.cache,args.cache_manifest_sha256,
        reference.tensor_state_sha256(projection),initial_hash=ORIGINAL_RANDOM_SHA,
        heartbeat=heartbeat,metadata_only=metadata_only)
    require(args.initial_features.cfg['model_manifest_sha256']==args.model_manifest_sha256,'Wrong GoogLeNet full-data feature bank')
    return student,projector,initial,projection,manifest

def aggregate(results):
    require(set(results)==set(map(str,CLIENTS)),'Must evaluate all20 clients')
    values=list(results.values());total=sum(v['samples'] for v in values)
    require(total>0 and all(v['samples']>0 and math.isfinite(v['loss']) for v in values),'Invalid evaluation')
    return {'clients':results,'client_macro':{'clients':20,'samples':total,
        'loss':sum(v['loss'] for v in values)/20,'accuracy':sum(v['accuracy'] for v in values)/20,
        'sample_weighted_loss':sum(v['loss']*v['samples'] for v in values)/total,
        'sample_weighted_accuracy':sum(v['accuracy']*v['samples'] for v in values)/total}}
@torch.no_grad()
def evaluate_states(module,states,args,heartbeat,rnd,split):
    results={}
    for cid in CLIENTS:
        module.load_state_dict(states[cid])
        results[str(cid)]=reference.evaluate(module,args.cache.get(cid,split),args.eval_batch_size,args,heartbeat,'raw_'+split,rnd,cid)
    return aggregate(results)
