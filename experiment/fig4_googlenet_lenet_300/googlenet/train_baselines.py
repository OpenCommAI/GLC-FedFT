'''Continue the Local FT and fixed GoogLeNet baselines from round 200.'''
from __future__ import annotations
import argparse,copy,json,math,os,random,sys,time,traceback
try:import fcntl
except ImportError:fcntl=None
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Subset
import train as reference
import student_helpers as helpers
from common import (ROOT, EXPECTED_ROOT, PROTOCOL, CLIENTS, require, digest,
                    immutable_json, settings, models_and_features, evaluate_states, source_hashes)

FULL_PERSONAL_RECORDS=253880
MAIN_STUDENT_PRESENTATIONS=761640
ADOPTED_STUDENT_PRESENTATIONS=762600

def bound_config(cli,heartbeat):
    args,paths,base,base_manifest=settings(cli.device);args.profile=cli.profile
    student,projector,initial,projection,weights=models_and_features(args,paths,base,base_manifest,heartbeat,cli.profile)
    require(args.seed==0 and args.batch_size==200 and args.student_epochs==3,'Original student settings changed')
    require(sum(len(args.cache.get(cid,'train_personal')) for cid in CLIENTS)==FULL_PERSONAL_RECORDS,
            'Original full personal training set changed')
    require(len(args.schedule)==300 and all(len(row)==10 and len(set(row))==10 for row in args.schedule),
            'Original20choose10 foundation schedule changed')
    initial_hash=reference.tensor_state_sha256(initial)
    config={'protocol_id':PROTOCOL,'profile':cli.profile,'rounds':300,'seed':args.seed,
        'total_clients':20,'student_clients_per_round':20,
        'schedule_sha256':args.schedule_sha256,'cache_content_sha256':base_manifest['sha256'],
        'cache_manifest_sha256':args.cache_manifest_sha256,'model_manifest_sha256':args.model_manifest_sha256,
        'initial_student_state_sha256':initial_hash,'initial_student_sha256':initial_hash,
        'projector_initial_sha256':reference.tensor_state_sha256(projection),
        'initialization':'LeNet5 random initialization, seed0; no pretraining',
        'source_sha256':source_hashes(),'reference_config_hash':args.config_hash,
        'fresh_run':False,'historical_training_state_used':True,
        'data_policy':'Full original LegacyCache; unchanged client ownership and records, no validation holdout',
        'personal_train_records':FULL_PERSONAL_RECORDS,'global_train_records':50000,'test_records':10000,
        'common_student_budget':'Per client3epochs(batch200)+2steps(batch24), all20clients, original full personal records',
        'student_optimizer':'Adam reset perclient-round andextra; wd2e-4; inclusive200roundcosine .001->1e-5 then hold 1e-5 through 300; retain .85 increment',
        'student_lr_max':.001,'student_lr_min':1e-5,'weight_decay':2e-4,'parameter_increment_retained':.85,
        'extra_train_steps':2,'extra_train_batch_size':24,
        'batch_size':200,'student_epochs':3,'extra_steps':2,'extra_batch_size':24,
        'test_plot':'Raw test CE and accuracy, equal20-client macro average',
        'initial_features':args.initial_features.identity if getattr(args,'initial_features',None) is not None else None,
        'lenet_total_parameters':sum(p.numel() for p in student.parameters()),
        'memory_measurement':'Per-round PyTorch CUDA peak allocated/reserved',
        'accounting_scope':'Committed work counters and phase seconds; replay after interruption is not double counted; wall time includes interruptions',
        'logical_communication':'Serialized tensor payload only in this single-GPU simulation; not measured network traffic'}
    config['continuation']=json.loads((ROOT.parent/'parents.json').read_text())[cli.profile]
    require(digest(args.schedule[:200])=='37d1649f9db8bf43c14c482ff95f01538f87dfb11f8862fff1ab22e840660a7a','Original sampling changed')
    config['config_hash']=digest(config)
    return args,student,projector,initial,projection,weights,config


def run(cli):
    require(cli.profile in {'local','fixed'},'Unknown method')
    require(fcntl is not None,'Linux file locks required for production')
    output=Path(cli.output_dir).resolve()
    require(ROOT==EXPECTED_ROOT and output==ROOT/'runs'/cli.profile,'Wrong isolated output directory')
    require(cli.rounds==300 and cli.device=='cuda:0','Production requires300rounds on assignedlogicalCUDA0')
    output.mkdir(parents=True,exist_ok=True)
    lock=(output/'.training.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    cli.owns_output=True
    checkpoint=output/'progress.pt'
    require(cli.resume==checkpoint.exists(),'Existing checkpoint requires --resume; missing checkpoint requires fresh start')
    if not checkpoint.exists():require(not any((output/n).exists() for n in ('metrics.json','last.pt','report.json')),'Existing training artifacts without progress')
    heartbeat=reference.Heartbeat(output/'heartbeat.json',cli.profile);heartbeat.update('preflight')
    random.seed(0);np.random.seed(0);torch.manual_seed(0);torch.cuda.manual_seed_all(0)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    args,student,projector,initial,projection,weights,config=bound_config(cli,heartbeat)
    immutable_json(output/'config.json',config);immutable_json(output/'cache_manifest.json',args.cache.manifest())
    immutable_json(output/'model_manifest.json',weights)
    if cli.check_only:print(json.dumps({'status':'preflight_passed','config':config}));return
    resources=torch.randint(1,6,(20,),generator=torch.Generator().manual_seed(2025)).tolist();lo,hi=min(resources),max(resources)
    ranks={cid:round(6+(resources[cid]-lo)/(hi-lo)*6) for cid in CLIENTS}
    if not checkpoint.exists():
        from hashlib import sha256
        meta=config['continuation']
        parent=ROOT.parent/'parents'/cli.profile
        history=parent/'metrics.json'
        require(sha256(history.read_bytes()).hexdigest()==meta['history_sha256'],'History changed')
        previous=json.loads(history.read_text())
        if cli.profile=='local':
            path=ROOT.parent/'local_students_200.npz'
            require(sha256(path.read_bytes()).hexdigest()==meta['weights_sha256'],'Local weights changed')
            with np.load(path,allow_pickle=False) as a:
                restored={cid:{k:torch.from_numpy(a[f'{cid}.{k}'].copy()) for k in initial} for cid in CLIENTS}
            state={'profile':cli.profile,'config_hash':config['config_hash'],'completed_rounds':200,
                   'rows':previous,'students':restored,'round_context':None,'projector_state':projection,
                   'schedule':args.schedule,'ranks':ranks,'first_started_at':time.time(),
                   'training_invocation_seconds':0.}
        else:
            path=parent/'progress.pt'
            require(sha256(path.read_bytes()).hexdigest()==meta['weights_sha256'],'Parent checkpoint changed')
            state=torch.load(path,map_location='cpu',weights_only=False)
            require(state['config_hash']==meta['parent_config_hash'] and state['rows']==previous,'Parent state changed')
            require(state['schedule']==args.schedule[:200] and state['ranks']==ranks,'Parent schedule/ranks changed')
            state.update(config_hash=config['config_hash'],schedule=args.schedule,first_started_at=time.time(),training_invocation_seconds=0.)
            projector.load_state_dict(state['projector_state'])
        require(state['completed_rounds']==200 and state['round_context'] is None,'Wrong starting round')
        measured=evaluate_states(student,state['students'],args,heartbeat,200,'test')['client_macro']
        reference.atomic_json(output/'continuity.json',dict(round=200,actual=measured,expected_ce=meta['round200_ce'],expected_accuracy=meta['round200_accuracy']))
        require(abs(measured['loss']-meta['round200_ce'])<2e-5 and abs(measured['accuracy']-meta['round200_accuracy'])<1e-5,'Discontinuous endpoint')
        if 'rng' in state:reference.restore_rng(state['rng'])
    if checkpoint.exists():
        state=torch.load(checkpoint,map_location='cpu',weights_only=False)
        require(state['config_hash']==config['config_hash'] and state['profile']==cli.profile,'Resume identity changed')
        require(state['schedule']==args.schedule and state['ranks']==ranks,'Resume schedule/ranks changed')
        require([r['round'] for r in state['rows']]==list(range(1,state['completed_rounds']+1)),'Invalid completed history')
        projector.load_state_dict(state['projector_state']);reference.restore_rng(state['rng'])
    def save():
        ctx=state.get('round_context')
        if ctx is not None:
            for key,value in reference.peaks(args.device).items():ctx[key]=max(ctx.get(key,0),value)
        state['rng']=reference.rng_state();reference.atomic_save(checkpoint,state)
    args.save=save;save();reference.atomic_json(output/'metrics.json',state['rows']);archive=output/'round_checkpoints';archive.mkdir(exist_ok=True)
    if (output/'failure.json').exists():(output/'failure.json').replace(output/f'failure_before_resume_{time.time_ns()}.json')
    reference.atomic_json(output/'runtime.json',{'torch':torch.__version__,'cuda':torch.version.cuda,'python':sys.version,
        'visible_gpu':os.environ.get('CUDA_VISIBLE_DEVICES'),'at':reference.now()})
    for rnd in range(state['completed_rounds']+1,301):
        invocation_begin=time.monotonic();torch.cuda.reset_peak_memory_stats(args.device)
        active=CLIENTS
        if state['round_context'] is None:
            state['round_context']={'round':rnd,'started_at':time.time(),'active':active,
                'student_done':0,'student_stats':[],'extra_done':0,'extra_stats':[],
                'test':None,'raw_train':None,'feature_seconds':0.,'student_seconds':0.,
                'extra_seconds':0.,'evaluation_seconds':0.}
        ctx=state['round_context'];require(ctx['round']==rnd and ctx['active']==active,'Partial round schedule differs')
        for position in range(ctx['student_done'],len(active)):
            cid=active[position];raw=args.cache.get(cid,'train_personal');enhanced=None
            if cli.profile!='local':
                start=time.monotonic();enhanced=args.initial_features.get(cid,raw)
                reference.sync(args.device);ctx['feature_seconds']+=time.monotonic()-start
            student.load_state_dict(state['students'][cid]);start=time.monotonic()
            with reference.isolated_seed(reference.seed_for(args.seed,'student_training',rnd,cid)):
                updated,stats=helpers.train_student(student,raw,enhanced,args,heartbeat,rnd,cid)
            reference.sync(args.device);ctx['student_seconds']+=time.monotonic()-start
            state['students'][cid]=updated;ctx['student_stats'].append(stats);ctx['student_done']=position+1;save()
            del raw,enhanced
        for position in range(ctx['extra_done'],len(active)):
            cid=active[position];full=args.cache.get(cid,'train_personal');indices=helpers.extra_indices(full,args.seed,rnd,cid)
            raw=Subset(full,indices);enhanced=None;start=time.monotonic()
            if cli.profile=='fixed':
                bank=args.initial_features.get(cid,full)
                enhanced=torch.utils.data.TensorDataset(bank.tensors[0][indices],bank.tensors[1][indices])
            student.load_state_dict(state['students'][cid])
            with reference.isolated_seed(reference.seed_for(args.seed,'extra_training',rnd,cid)):
                updated,stats=helpers.train_student(student,raw,enhanced,args,heartbeat,rnd,cid,extra=True)
            reference.sync(args.device);ctx['extra_seconds']+=time.monotonic()-start
            state['students'][cid]=updated;ctx['extra_stats'].append(stats);ctx['extra_done']=position+1;save()
        for split,key in [('train_personal','raw_train'),('test','test')]:
            if ctx[key] is None:
                start=time.monotonic();ctx[key]=evaluate_states(student,state['students'],args,heartbeat,rnd,split)
                reference.sync(args.device);ctx['evaluation_seconds']+=time.monotonic()-start;save()
        require(ctx['test']['client_macro']['samples']==10000,'Original test cohort changed')
        expected_main=sum(3*len(args.cache.get(cid,'train_personal')) for cid in active)
        require(expected_main==MAIN_STUDENT_PRESENTATIONS,'Main full-data student budget changed')
        expected_updates=sum(3*math.ceil(len(args.cache.get(cid,'train_personal'))/200)+2 for cid in active)
        require(sum(s['samples'] for s in ctx['student_stats'])==expected_main,'Main training budget changed')
        extra_samples=sum(s['samples'] for s in ctx['extra_stats'])
        actual_samples=expected_main+extra_samples
        actual_steps=sum(s['optimizer_steps'] for s in ctx['student_stats']+ctx['extra_stats'])
        require(actual_samples==ADOPTED_STUDENT_PRESENTATIONS and actual_steps==expected_updates,
                'Total student training budget differs')
        memory={key:max(value,ctx.get(key,0)) for key,value in reference.peaks(args.device).items()}
        row={'round':rnd,'profile':cli.profile,'active_clients':active,'raw_train':ctx['raw_train'],
            'test':ctx['test'],'local_train_loss':ctx['raw_train']['client_macro']['loss'],
            'local_test_loss':ctx['test']['client_macro']['loss'],'local_test_accuracy':ctx['test']['client_macro']['accuracy'],
            'adopted_student_train_samples':actual_samples,'adopted_student_optimizer_steps':expected_updates,
            'actual_student_train_samples':actual_samples,'actual_student_optimizer_steps':actual_steps,
            'extra_train_samples':extra_samples,
            'feature_seconds':ctx['feature_seconds'],'student_seconds':ctx['student_seconds'],
            'extra_seconds':ctx['extra_seconds'],'evaluation_seconds':ctx['evaluation_seconds'],
            'round_wall_seconds_including_interruptions':time.time()-ctx['started_at'],
            'round_wall_seconds':time.time()-ctx['started_at'],
            'peak_allocated_gib':memory.get('peak_allocated_bytes',0)/2**30,
            'peak_reserved_gib':memory.get('peak_reserved_bytes',0)/2**30,
            **memory}
        state['training_invocation_seconds']+=time.monotonic()-invocation_begin
        state['rows'].append(row);state['completed_rounds']=rnd;state['round_context']=None
        reference.atomic_json(output/'metrics.json',state['rows']);reference.atomic_json(output/f'evaluation_round_{rnd:03d}.json',
            {key:ctx[key] for key in ('raw_train','test')})
        state['rng']=reference.rng_state();reference.atomic_save(archive/f'round_{rnd:03d}.pt',state)
        save();reference.atomic_save(output/'last.pt',state);heartbeat.update('round_complete',round=rnd,metrics=row)
    reference.atomic_json(output/'report.json',{'status':'complete','protocol_id':PROTOCOL,'profile':cli.profile,'rounds':300,
        'config_hash':config['config_hash'],'last_round':state['rows'][-1],
        'wall_seconds_including_interruptions':time.time()-state['first_started_at'],
        'completed_round_invocation_seconds_including_intra_round_checkpoint_io':state['training_invocation_seconds'],
        'finished_at':reference.now()})
    heartbeat.update('complete',round=300)

def parse_args():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile',choices=['local','fixed'],required=True)
    parser.add_argument('--output-dir',required=True);parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--rounds',type=int,default=300);parser.add_argument('--resume',action='store_true')
    parser.add_argument('--check-only',action='store_true');return parser.parse_args()

if __name__=='__main__':
    cli=parse_args()
    try:run(cli)
    except Exception as error:
        if getattr(cli,'owns_output',False):reference.atomic_json(Path(cli.output_dir)/'failure.json',
            {'status':'failed','type':type(error).__name__,'error':str(error),'at':reference.now(),'traceback':traceback.format_exc()})
        raise
