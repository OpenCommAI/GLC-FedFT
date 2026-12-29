"""Build and verify fresh GoogLeNet features for the full original training view.

The bank preserves every original personal training record and its order,
including repeated records. No validation holdout or second indexing is used.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import torch
from torch.utils.data import DataLoader, TensorDataset


SCHEMA = 'googlenet_fixed_features_v1'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def file_hash(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for part in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            result.update(part)
    return result.hexdigest()


def tensor_hash(value):
    value = value.detach().cpu().contiguous()
    result = hashlib.sha256()
    result.update(str(value.dtype).encode())
    result.update(json.dumps(list(value.shape)).encode())
    result.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return result.hexdigest()


def state_hash(module):
    # Use the common project's tensor-state convention for the projector binding.
    import train as reference
    return reference.tensor_state_sha256(reference.cpu_state(module))


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name('.' + path.name + '.' + str(os.getpid()) + '.tmp')
    with temporary.open('w', encoding='utf-8') as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def atomic_save(path, value):
    path = Path(path)
    temporary = path.with_name('.' + path.name + '.' + str(os.getpid()) + '.tmp')
    with temporary.open('wb') as handle:
        torch.save(value, handle)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def immutable_json(path, value):
    if Path(path).exists():
        require(read_json(path) == value, 'Immutable feature input changed: ' + str(path))
    else:
        atomic_json(path, value)


def labels_of(dataset):
    from student_helpers import labels_of as common_labels
    return common_labels(dataset)


def validate_payload(payload, raw, config, cid):
    require(payload.get('schema') == SCHEMA and payload.get('backbone') == 'GoogLeNet',
            'Feature payload has a different backbone/schema')
    require(payload.get('cache_key') == config['feature_cache_key'] and payload.get('client_id') == cid
            and payload.get('samples') == len(raw), 'Feature input identity or count differs')
    require(payload.get('cache_manifest_sha256') == config['cache_manifest_sha256']
            and payload.get('split_manifest_sha256') == config['split_manifest_sha256'],
            'Feature data/split binding differs')
    images, labels = payload.get('images'), payload.get('labels')
    require(torch.is_tensor(images) and images.device.type == 'cpu' and images.dtype == torch.float32
            and tuple(images.shape) == (len(raw), 3, 32, 32) and bool(torch.isfinite(images).all()),
            'Expected finite float32 enhanced images [N,3,32,32]')
    require(torch.is_tensor(labels) and labels.device.type == 'cpu' and labels.dtype == torch.long
            and torch.equal(labels, labels_of(raw)), 'Enhanced labels/order differ from training view')
    return TensorDataset(images, labels)


class GoogLeNetInitialFeatures:
    """Read-only provenance-checked bank over every original personal training record."""
    def __init__(self, folder, cache, cache_hash, projector_hash, initial_hash=None,
                 heartbeat=None, metadata_only=False):
        self.folder = Path(folder)
        require(self.folder.resolve() == self.folder, 'Feature bank path must be absolute without symlinks')
        self.cache = cache
        self.cfg = read_json(self.folder / 'config.json')
        require(self.cfg.get('schema') == SCHEMA and self.cfg.get('backbone') == 'GoogLeNet',
                'A GoogLeNet feature bank is required')
        require(self.cfg.get('config_hash') == digest({k: v for k, v in self.cfg.items() if k != 'config_hash'}),
                'Feature config hash differs')
        require(self.cfg['cache_manifest_sha256'] == cache_hash
                and self.cfg['projector_initial_sha256'] == projector_hash,
                'Feature bank dataset or projector identity differs')
        if initial_hash is not None:
            require(self.cfg.get('initial_student_sha256') == initial_hash,
                    'Feature suite common student initialization differs')
        require(self.cfg['clients'] == list(range(cache.num_clients)), 'Feature client set differs')
        self.metadata_only = bool(metadata_only)
        self.identity = {'directory': str(self.folder), 'backbone': 'GoogLeNet',
            'config_hash': self.cfg['config_hash'], 'feature_cache_key': self.cfg['feature_cache_key'],
            'split_manifest_sha256': self.cfg['split_manifest_sha256'],
            'sample_view': 'complete original train_personal, already indexed'}
        self.manifest, self.signatures = None, {}
        if self.metadata_only:
            self.identity['verification'] = 'Configuration only; raw-only method does not read enhanced inputs'
            return
        self.manifest = read_json(self.folder / 'feature_manifest.json')
        report = read_json(self.folder / 'report.json')
        require(self.manifest.get('status') == 'complete' and report.get('status') == 'complete'
                and self.manifest.get('config_hash') == self.cfg['config_hash']
                and self.manifest.get('cache_key') == self.cfg['feature_cache_key']
                and report.get('feature_manifest_sha256') == digest(self.manifest),
                'Incomplete or unbound GoogLeNet feature bank')
        require(set(self.manifest['clients']) == set(map(str, self.cfg['clients'])),
                'Incomplete enhanced client bank')
        require(digest(read_json(self.folder / 'cache_manifest.json')) == cache_hash,
                'Feature source cache manifest changed')
        require(digest(read_json(self.folder / 'model_manifest.json')) == self.cfg['model_manifest_sha256'],
                'Feature foundation manifest changed')
        for cid in self.cfg['clients']:
            if heartbeat is not None:
                heartbeat.update('verifying_googlenet_fixed_features', False, round=0, client=cid)
            record = self.manifest['clients'][str(cid)]
            path = self.path(cid)
            info = path.stat()
            require((info.st_size, info.st_mtime_ns) == (record['bytes'], record['mtime_ns'])
                    and file_hash(path) == record['sha256'], 'Enhanced feature file changed')
            dataset = self.get(cid, check_signature=False)
            require(tensor_hash(dataset.tensors[0]) == record['images_sha256']
                    and tensor_hash(dataset.tensors[1]) == record['labels_sha256'],
                    'Enhanced feature tensor digest changed')
            self.signatures[cid] = (info.st_size, info.st_mtime_ns)
        self.identity.update(feature_manifest_sha256=digest(self.manifest),
                             verification='All client files, tensor digests and training-view label order verified')

    def path(self, cid):
        record = self.manifest['clients'][str(cid)]
        name = record['relative_path']
        require(name == f'client_{cid:02d}.pt', 'Unexpected feature filename')
        path = self.folder / 'fixed_enhanced' / name
        require(path.resolve().parent == (self.folder / 'fixed_enhanced').resolve(),
                'Feature file resolves outside bank')
        return path

    def get(self, cid, raw=None, check_signature=True):
        require(not self.metadata_only, 'Raw-only method cannot read enhanced inputs')
        path = self.path(cid)
        if check_signature:
            info = path.stat()
            require((info.st_size, info.st_mtime_ns) == self.signatures[cid],
                    'Read-only feature file changed during training')
        raw = self.cache.get(cid, 'train_personal') if raw is None else raw
        return validate_payload(torch.load(path, map_location='cpu', weights_only=True), raw, self.cfg, cid)


@torch.no_grad()
def build_bank(cache, model, projector, output, *, cache_hash, split_manifest_sha256,
               model_manifest, protocol_id, initial_student_sha256=None, device='cuda:0',
               batch_size=200, heartbeat=None):
    """Extract native32 GoogLeNet features without optimizing on any input image."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    require(output.resolve() == output, 'Feature output must be absolute without symlinks')
    require(isinstance(batch_size, int) and batch_size > 0, 'Invalid feature batch size')
    clients = list(range(cache.num_clients))
    require(digest(cache.manifest()) == cache_hash, 'Cache digest does not match the provided training view')
    projector_hash = state_hash(projector)
    model_hash = digest(model_manifest)
    key = digest({'schema': SCHEMA, 'backbone': 'GoogLeNet', 'cache': cache_hash,
                  'split': split_manifest_sha256, 'model': model_hash, 'projector': projector_hash,
                  'precision': 'float32', 'input': 'native CIFAR-normalized3x32x32'})
    config = {'schema': SCHEMA, 'protocol_id': protocol_id, 'backbone': 'GoogLeNet',
        'clients': clients, 'cache_manifest_sha256': cache_hash,
        'split_manifest_sha256': split_manifest_sha256, 'model_manifest_sha256': model_hash,
        'projector_initial_sha256': projector_hash, 'initial_student_sha256': initial_student_sha256,
        'feature_cache_key': key, 'precision': 'float32', 'feature_batch_size': batch_size,
        'input_policy': 'Stored CIFAR-normalized32x32 training images; no224resize',
        'sample_policy': 'Exact complete original personal training order and multiplicity',
        'training_on_inputs': False}
    config['config_hash'] = digest(config)
    immutable_json(output / 'config.json', config)
    immutable_json(output / 'cache_manifest.json', cache.manifest())
    immutable_json(output / 'model_manifest.json', model_manifest)
    folder = output / 'fixed_enhanced'
    folder.mkdir(exist_ok=True)
    manifest_path = output / 'feature_manifest.json'
    manifest = read_json(manifest_path) if manifest_path.exists() else {
        'status': 'building', 'schema': SCHEMA, 'config_hash': config['config_hash'],
        'cache_key': key, 'clients': {}}
    require(manifest.get('schema') == SCHEMA and manifest.get('config_hash') == config['config_hash']
            and manifest.get('cache_key') == key, 'Existing feature manifest belongs to different inputs')
    start = time.monotonic()
    if str(device).startswith('cuda'):
        torch.cuda.reset_peak_memory_stats(device)
    model.set_dense_delta({})
    model.eval()
    projector.eval()
    for cid in clients:
        raw = cache.get(cid, 'train_personal')
        path = folder / f'client_{cid:02d}.pt'
        if path.exists():
            saved = torch.load(path, map_location='cpu', weights_only=True)
            dataset = validate_payload(saved, raw, config, cid)
            existing = manifest['clients'].get(str(cid))
            if existing is not None:
                require(file_hash(path) == existing['sha256'], 'Existing enhanced feature content changed')
        else:
            images_all, labels_all = [], []
            for batch, (images, labels) in enumerate(DataLoader(raw, batch_size=batch_size, shuffle=False, num_workers=0)):
                require(tuple(images.shape[1:]) == (3, 32, 32), 'GoogLeNet fixed inputs must stay native32')
                features = model.features(images.to(device=device, dtype=torch.float32))
                enhanced = projector(features).detach().float().cpu()
                require(tuple(enhanced.shape) == (len(labels), 3, 32, 32)
                        and bool(torch.isfinite(enhanced).all()), 'Invalid GoogLeNet enhanced batch')
                images_all.append(enhanced)
                labels_all.append(labels.detach().cpu().long())
                if heartbeat is not None:
                    heartbeat.update('googlenet_fixed_feature_extraction', False, round=0, client=cid, batch=batch)
            payload = {'schema': SCHEMA, 'backbone': 'GoogLeNet', 'cache_key': key,
                'client_id': cid, 'samples': len(raw), 'images': torch.cat(images_all),
                'labels': torch.cat(labels_all), 'cache_manifest_sha256': cache_hash,
                'split_manifest_sha256': split_manifest_sha256}
            dataset = validate_payload(payload, raw, config, cid)
            atomic_save(path, payload)
        info = path.stat()
        manifest['clients'][str(cid)] = {'relative_path': path.name, 'samples': len(raw),
            'bytes': info.st_size, 'mtime_ns': info.st_mtime_ns, 'sha256': file_hash(path),
            'images_sha256': tensor_hash(dataset.tensors[0]), 'labels_sha256': tensor_hash(dataset.tensors[1])}
        atomic_json(manifest_path, manifest)
    require(set(manifest['clients']) == set(map(str, clients)), 'Incomplete fixed-feature client set')
    manifest['status'] = 'complete'
    atomic_json(manifest_path, manifest)
    report = {'status': 'complete', 'schema': SCHEMA, 'protocol_id': protocol_id,
        'backbone': 'GoogLeNet', 'clients': len(clients),
        'samples': sum(record['samples'] for record in manifest['clients'].values()),
        'config_hash': config['config_hash'], 'feature_manifest_sha256': digest(manifest),
        'model_manifest_sha256': model_hash, 'projector_initial_sha256': projector_hash,
        'split_manifest_sha256': split_manifest_sha256, 'elapsed_seconds_this_invocation': time.monotonic() - start,
        'visible_gpu': os.environ.get('CUDA_VISIBLE_DEVICES'), 'test_used': False,
        'validation_used': False, 'historical_enhanced_data_used': False}
    if str(device).startswith('cuda'):
        torch.cuda.synchronize(device)
        report.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                      peak_reserved_bytes=torch.cuda.max_memory_reserved(device))
    atomic_json(output / 'report.json', report)
    return report


def run(cli):
    from common import ROOT, PROTOCOL, ORIGINAL_RANDOM_SHA, settings, foundation_and_projector
    import train as reference
    require(Path(cli.experiment_root).resolve() == ROOT, 'Use the isolated GoogLeNet experiment root')
    args, paths, _, _ = settings(cli.device)
    output = Path(paths.get('fixed_features', ROOT / 'inputs/fixed_features'))
    output.mkdir(parents=True, exist_ok=True)
    heartbeat = reference.Heartbeat(output / 'heartbeat.json', 'googlenet_fixed_input_preparation')
    heartbeat.update('loading_googlenet_fixed_inputs', round=0)
    model, projector, model_manifest = foundation_and_projector(args, paths, heartbeat)
    initial_hash = None
    initial_path = ROOT / 'inputs/random_student.pt'
    if initial_path.exists():
        payload = torch.load(initial_path, map_location='cpu', weights_only=False)
        initial_hash = reference.tensor_state_sha256(payload['state'])
        require(payload['seed'] == 0 and payload['state_sha256'] == initial_hash == ORIGINAL_RANDOM_SHA,
                'Original random student initialization differs')
    report = build_bank(args.cache, model, projector, output,
        cache_hash=args.cache_manifest_sha256, split_manifest_sha256=args.split_manifest_sha256,
        model_manifest=model_manifest, protocol_id=PROTOCOL, initial_student_sha256=initial_hash,
        device=args.device, batch_size=args.feature_batch_size, heartbeat=heartbeat)
    heartbeat.update('complete', round=0, samples=report['samples'])
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment-root', required=True)
    parser.add_argument('--device', default='cuda:0')
    run(parser.parse_args())
