"""300-round FedDPA-T control with cosine decay across communication rounds."""
from __future__ import annotations
import argparse, copy, fcntl, json, os, random, time, traceback
from pathlib import Path
import numpy as np
import torch
from feddpa import FedDPALeNet, average_global
from legacy_data import LegacyCache
from models import LeNet5
from training import train_client, evaluate_client, round_lr, ROUNDS, MIN_LR, MAX_LR
from utils import (atomic_json, atomic_save, digest, macro, now, read, require,
                   sha, tensor_sha)

ROOT = Path(__file__).resolve().parent
EXPECTED_ROOT = Path('/data/hackx/wax/final_optimized_1103/experiments/googlenet_lenet/feddpa_cosine_300_20261214/runtime')
PROTOCOL = 'feddpa_random_frozen_lenet_cosine300_v1'
CONTROL = ROOT.parents[1] / 'fig4_continue_300_20261214/f/runs/feddpa'
CONTROL_HASH = 'c47c56cdca726d3838ed12348ba79000675e1033666d0bdcc4498ddc0d92db71'
RANDOM_SHA = 'd965c64746dd69542935da4c806b6d55344e7b19a0e7e96f993ba8597479135e'
CACHE_SHA = 'd1f242ac6466fc2dffb89b2994d4b651a56d27c11df346ae63b6d2f54c73efd8'


def run(cli):
    require(ROOT == EXPECTED_ROOT and ROOT.resolve() == ROOT, 'Wrong isolated root')
    output = Path(cli.output_dir).resolve()
    require(output == ROOT / 'runs/feddpa' and cli.rounds == ROUNDS, 'Use the 300-round protocol')
    output.mkdir(parents=True, exist_ok=True)
    lock = (output / '.training.lock').open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    last_heartbeat = [0.]
    def heartbeat(phase, rnd, cid=-1, force=False, **extra):
        if not force and time.monotonic() - last_heartbeat[0] < 10: return
        value = {'protocol_id': PROTOCOL, 'pid': os.getpid(), 'phase': phase,
                 'round': rnd, 'client': cid, 'updated_at_utc': now(), **extra}
        atomic_json(output / 'heartbeat.json', value)
        print(json.dumps(value), flush=True); last_heartbeat[0] = time.monotonic()
    heartbeat('verifying_original_dataset', 0, force=True)
    paths = read(ROOT / 'inputs/paths.json')
    cache = LegacyCache(paths['cache_root'], 20, legacy_project_root=paths['legacy_project_root'])
    manifest = cache.manifest()
    require(manifest['sha256'] == CACHE_SHA, 'Original data cache changed')
    counts = {name: manifest['totals'][name]['samples'] for name in ('train_global', 'train_personal', 'test')}
    require(counts == {'train_global': 50000, 'train_personal': 253880, 'test': 10000}, 'Original counts changed')
    atomic_json(output / 'cache_manifest.json', manifest)
    snapshot = ROOT / 'inputs/random_student.pt'
    require(sha(snapshot) == 'a5c943a5727ff2075db69ee4a48cf0e7732f2bca0c9fcf9ee02153cb2d3f9c9f', 'Original snapshot file changed')
    initial = torch.load(snapshot, map_location='cpu', weights_only=False)
    require(initial['seed'] == 0 and initial['state_sha256'] == RANDOM_SHA
            and tensor_sha(initial['state']) == RANDOM_SHA, 'Wrong random initializer')
    model = FedDPALeNet(initial['state']).to(cli.device)
    require(tensor_sha(model.base_state()) == RANDOM_SHA, 'Original base differs after adding LoRA')
    config = {
        'protocol_id': PROTOCOL, 'method': 'FedDPA-T random frozen LeNet adaptation',
        'pretraining_used': False, 'frozen_backbone': True, 'full_head_trained': False,
        'trainable': 'global/private LoRA A/B factors only; all original weights and biases frozen',
        'initial_state_sha256': RANDOM_SHA, 'snapshot_file_sha256': sha(snapshot),
        'lora': {'rank': 8, 'alpha': 16, 'dropout': .05, 'zero_B_init': True,
                 'targets': ['conv1', 'conv2', 'fc1', 'fc2', 'fc3'],
                 'conv_policy': 'flattened kernel LoRA = spatial A convolution then 1x1 B convolution'},
        'clients': 20, 'participating_clients_per_round': list(range(20)), 'rounds': ROUNDS,
        'dataset_content_sha256': CACHE_SHA, 'dataset_counts': counts,
        'data_policy': 'all original records/order/multiplicity; no new holdout or repartition',
        'training': {'order': 'global then private, both present from round 1',
                     'private_anchor': 'received server-global adapter at round start, equation 3',
                     'global_upload': 'locally trained global LoRA; private LoRA persists on each client',
                     'aggregation': 'equal-client arithmetic mean of A and B separately, official FedAvg',
                     'budget': '3 original local epochs, batch 200, plus 2 extra batches of 24; alternating batches split between the two phases',
                     'sample_presentations_per_round': 762600,
                     'optimizer': 'fresh AdamW per phase with round_lr, betas(.9,.999), eps1e-8, weight_decay0, clip_norm1',
                     'lr_schedule': {'type': 'cosine across rounds', 'max_lr': MAX_LR, 'min_lr': MIN_LR,
                                     'first_round': 1, 'last_round': ROUNDS, 'within_round': 'constant for both phases'},
                     'train_alpha': .5, 'base_dropout': 'original LeNet dropout active during training; disabled at evaluation'},
        'inference': {'rule': 'base + (1-alpha)*global_delta + alpha*private_delta at every adapted projection',
                      'alpha': '.5 * mean cosine similarity', 'S': 5,
                      'embedding': 'penultimate ReLU-84 LeNet features WITH global LoRA',
                      'references': 'five randomly sampled distinct local training records for each query',
                      'reference_seed': 'sha256(seed0,feddpa_gate,round,client)',
                      'test_labels_used_for_gate_or_selection': False},
        'metric': 'equal-weight mean raw-image test CE over 20 clients; full 10000 original tests',
        'parameter_counts': {'frozen_base': sum(v.numel() for v in model.base_state().values()),
                             'one_adapter': sum(v.numel() for v in model.adapter_state('global').values()),
                             'two_adapters': 2 * sum(v.numel() for v in model.adapter_state('global').values())},
        'adaptation_notes': ['Original paper uses pretrained LLaMA and q/v LoRA; this is a no-pretraining random-frozen CNN ablation.',
                             'CNN projections and penultimate embeddings replace attention projections and last-token embeddings.',
                             '20 clients, 300 rounds and matched total sample budget replace the native NLP settings.',
                             'Paper Algorithm 2 order and section 4.3 GLOBAL embeddings take precedence over repository differences.'],
        'sources': {p.name: sha(p) for p in sorted(ROOT.glob('*.py')) if not p.name.startswith('test_')},
        'historical_expected_sha256': sha(ROOT.parent / 'historical_expected.json'),
        'existing_results_preserved': True, 'desired_ranking': None}
    control = read(CONTROL / 'config.json')
    reference = read(CONTROL / 'metrics.json')
    require(control['config_hash'] == CONTROL_HASH and len(reference) == ROUNDS, 'Wrong reference')
    require(read(CONTROL / 'report.json')['status'] == 'complete', 'Incomplete reference')
    for key in ('pretraining_used','frozen_backbone','initial_state_sha256','snapshot_file_sha256','lora',
                'clients','participating_clients_per_round','rounds','dataset_content_sha256','dataset_counts',
                'data_policy','inference','metric','parameter_counts','full_head_trained'):
        require(config[key] == control[key], 'Control mismatch: ' + key)
    for key in control['training']:
        if key not in ('lr_schedule', 'optimizer'):
            require(control['training'][key] == config['training'][key], 'Training mismatch: ' + key)
    for key in ('models.py','legacy_data.py','feddpa.py','utils.py'):
        require(config['sources'][key] == control['sources'][key], 'Control code changed: ' + key)
    config.update(reference_config_hash=CONTROL_HASH, reference_metrics_sha256=sha(CONTROL / 'metrics.json'),
                  from_scratch=True, seed=0)
    config['config_hash'] = digest(config)
    if (output / 'config.json').exists():
        require(read(output / 'config.json') == config, 'Bound experiment configuration changed')
    else: atomic_json(output / 'config.json', config)
    progress = output / 'progress.pt'
    if progress.exists():
        require(cli.resume, 'Existing checkpoint requires --resume')
        state = torch.load(progress, map_location='cpu', weights_only=False)
        require(state['config_hash'] == config['config_hash'], 'Checkpoint belongs to another configuration')
    else:
        require(not cli.resume, 'No checkpoint to resume')
        state = {'config_hash': config['config_hash'], 'round': 1, 'next_client': 0,
                 'global': model.adapter_state('global'),
                 'private': {cid: model.adapter_state('private') for cid in range(20)},
                 'uploads': {}, 'client_training': {}, 'metrics': [], 'started_at_utc': now(),
                 'rng_policy': 'deterministic round/client/phase reseeding; completed clients saved atomically'}
    def save():
        require(tensor_sha(model.base_state()) == RANDOM_SHA, 'Frozen base integrity failed')
        state['frozen_base_sha256'] = RANDOM_SHA
        state['saved_at_utc'] = now(); atomic_save(progress, state)
        atomic_json(output / 'metrics.json', state['metrics'])
    # Recover the derived metrics file if a prior process stopped between the
    # atomic checkpoint and metrics writes.
    atomic_json(output / 'metrics.json', state['metrics'])
    def evaluate(rnd):
        model.load_adapter('global', state['global'])
        results = {}
        for cid in range(20):
            model.load_adapter('private', state['private'][cid])
            results[str(cid)] = evaluate_client(model, cache.get(cid, 'test'), cache.get(cid, 'train_personal'),
                                                rnd, cid, cli.device, heartbeat)
        require(tensor_sha(model.base_state()) == RANDOM_SHA, 'Evaluation changed frozen base')
        result = macro(results)
        require(result['client_macro']['samples'] == 10000, 'Test cohort changed')
        return result
    if not (output / 'round_000_evaluation.json').exists():
        require(state['round'] == 1 and state['next_client'] == 0, 'Cannot synthesize round zero from trained state')
        test = evaluate(0)
        atomic_json(output / 'round_000_evaluation.json', {'round': 0, 'optimizer_steps': 0,
                    'test': test, 'initial_state_sha256': RANDOM_SHA, 'test_used_for_selection': False})
        heartbeat('round_zero_complete', 0, force=True, test=test['client_macro'])
        save()
    start = read(output / 'round_000_evaluation.json')['test']['client_macro']
    old_start = read(CONTROL / 'round_000_evaluation.json')['test']['client_macro']
    require(abs(start['loss']-old_start['loss']) < 1e-6 and start['accuracy']==old_start['accuracy'],
            'Round zero failed to match the original FedDPA-T')
    require(len(state['metrics']) == state['round'] - 1, 'Missing round')
    while state['round'] <= ROUNDS:
        rnd = state['round']; started = time.monotonic()
        for cid in range(state['next_client'], 20):
            heartbeat('starting_client', rnd, cid, force=True)
            result = train_client(model, cache.get(cid, 'train_personal'), state['global'],
                                  state['private'][cid], rnd, cid, cli.device, heartbeat)
            state['uploads'][cid] = result['global_state']; state['private'][cid] = result['private_state']
            state['client_training'][str(cid)] = {k: v for k, v in result.items() if not k.endswith('_state')}
            state['next_client'] = cid + 1; save()
        # Do not mutate the server anchor in a partially completed round.
        require(set(state['uploads']) == set(range(20)), 'Missing global uploads')
        state['global'] = average_global([state['uploads'][cid] for cid in range(20)])
        heartbeat('evaluating_completed_round', rnd, force=True)
        test = evaluate(rnd)
        samples = sum(v['samples'] for v in state['client_training'].values())
        require(samples == 762600, 'Original total sample budget differs')
        control_row = reference[rnd - 1]
        require(control_row['round'] == rnd and control_row['actual_train_samples'] == samples,
                'Mismatched reference round')
        for client, work in state['client_training'].items():
            for k in ('global_work', 'private_work'):
                target = control_row['training'][client][k]
                require(work[k]['lr'] == round_lr(rnd) and work[k]['samples'] == target['samples']
                        and work[k]['optimizer_steps'] == target['optimizer_steps'], 'Unequal training budget')
        record = {'round': rnd, 'profile': 'feddpa_cosine', 'active_clients': list(range(20)),
                  'lr': round_lr(rnd),
                  'test': test, 'test_used_for_selection': False,
                  'training': copy.deepcopy(state['client_training']),
                  'actual_train_samples': samples,
                  'optimizer_steps': sum(v['optimizer_steps'] for v in state['client_training'].values()),
                  'frozen_base_sha256': RANDOM_SHA, 'elapsed_seconds_this_attempt': time.monotonic() - started,
                  'completed_at_utc': now(), 'gpu_peak_allocated_bytes': torch.cuda.max_memory_allocated(cli.device)
                  if str(cli.device).startswith('cuda') else 0}
        state['metrics'].append(record); state['round'] += 1; state['next_client'] = 0
        state['uploads'] = {}; state['client_training'] = {}; save()
        heartbeat('round_complete', rnd, force=True, test=test['client_macro'])
    require(len(state['metrics']) == ROUNDS, 'Incomplete experiment')
    atomic_json(output / 'report.json', {'status': 'complete', 'protocol_id': PROTOCOL, 'rounds': ROUNDS,
                'final_test': state['metrics'][-1]['test'], 'config_hash': config['config_hash'],
                'pretraining_used': False, 'frozen_base_verified': True, 'frozen_base_sha256': RANDOM_SHA,
                'completed_at_utc': now()})
    heartbeat('complete', ROUNDS, force=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', default=str(ROOT / 'runs/feddpa'))
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--rounds', type=int, default=ROUNDS)
    parser.add_argument('--resume', action='store_true')
    cli = parser.parse_args()
    try: run(cli)
    except BaseException as error:
        atomic_json(Path(cli.output_dir) / 'failure.json', {'type': type(error).__name__,
                    'error': str(error), 'traceback': traceback.format_exc(), 'updated_at_utc': now()})
        raise
