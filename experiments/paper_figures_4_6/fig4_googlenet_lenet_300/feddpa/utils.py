from __future__ import annotations
import hashlib, json, os
from datetime import datetime, timezone
from pathlib import Path
import torch

def now(): return datetime.now(timezone.utc).isoformat()
def require(value, message):
    if not value: raise ValueError(message)
def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def digest(value): return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()
def seed_for(*parts): return int.from_bytes(hashlib.sha256('|'.join(map(str, parts)).encode()).digest()[:4], 'little')
def atomic_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name('.' + path.name + '.tmp')
    with temporary.open('w', encoding='utf-8') as f:
        json.dump(value, f, indent=2, allow_nan=False); f.flush(); os.fsync(f.fileno())
    temporary.replace(path)
def atomic_save(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name('.' + path.name + '.tmp')
    with temporary.open('wb') as f:
        torch.save(value, f); f.flush(); os.fsync(f.fileno())
    temporary.replace(path)
def tensor_sha(state):
    h = hashlib.sha256()
    for name, value in sorted(state.items()):
        value = value.detach().cpu().contiguous()
        h.update(name.encode()); h.update(str(value.dtype).encode())
        h.update(json.dumps(list(value.shape)).encode())
        h.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()

def macro(results):
    require(set(results) == set(map(str, range(20))), 'Evaluate all 20 original clients')
    values = list(results.values()); total = sum(v['samples'] for v in values)
    return {'clients': results, 'client_macro': {
        'clients': 20, 'samples': total,
        'loss': sum(v['loss'] for v in values) / 20,
        'accuracy': sum(v['accuracy'] for v in values) / 20,
        'sample_weighted_loss': sum(v['loss'] * v['samples'] for v in values) / total,
        'sample_weighted_accuracy': sum(v['accuracy'] * v['samples'] for v in values) / total}}
