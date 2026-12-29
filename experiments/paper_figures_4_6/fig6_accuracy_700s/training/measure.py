"""Figure 6 checks and CSV export, with no dependency on previous experiments."""
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean, mean

import numpy as np

from protocol import METHODS, PLANS, POLICY_DIGESTS, ROUNDS_BY_METHOD, TIME_LIMIT, TUNING
from train import read_plan, write_rows, CLIENTS, PAYLOAD_BITS

ROOT = Path(__file__).resolve().parents[1]
INPUTS = ROOT / 'inputs'


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def plan(method):
    file = INPUTS / PLANS[method]
    check(digest(file) == POLICY_DIGESTS[file.name], method + ' allocation hash')
    _, _, _, z, delay = read_plan(file, method)
    time_s = np.r_[0., np.cumsum(delay)]
    check(time_s[-1] >= TIME_LIMIT, method + ' time coverage')
    return np.vstack([np.zeros(CLIENTS, dtype=bool), z]), time_s


def validate(csv_file):
    table = rows(csv_file)
    check(len(table) == sum(ROUNDS_BY_METHOD.values()) + len(METHODS), 'Unexpected row count')
    for method in METHODS:
        masks, times = plan(method)
        points = [r for r in table if r['method'] == method]
        check(len(points) == len(times), method + ' number of points')
        raw = []
        for i, (row, mask, t) in enumerate(zip(points, masks, times, strict=True)):
            at = f'{method} round {i}'
            check(i == int(row['round']) and abs(float(row['modeled_time_s'])-t) < 1e-9, at+' clock')
            check(int(row['selected_count']) == int(mask.sum()), at+' participants')
            raw.append(float(row['local_accuracy_percent']))
            check(0 <= raw[-1] <= 100 and 0 <= float(row['global_accuracy_percent']) <= 100, at+' range')
            check(abs(float(row['local_trailing5_percent'])-fmean(raw[-5:])) < 1e-10, at+' mean')
        print(f'{method}: {len(points)-1} rounds, {times[-1]:.6f} s, first >=700 s at round {np.searchsorted(times,TIME_LIMIT)}')


def extract(folder, method):
    path = folder / method
    masks, times = plan(method)
    n = ROUNDS_BY_METHOD[method]
    cfg = read(path/'experiment_config.json')
    status = read(path/'status.json')
    check(status['completed'] and status['finished_round'] == status['target_rounds'] == n, method+' incomplete')
    check(cfg['algorithm'] == method and cfg['allocations_sha256'] == POLICY_DIGESTS[PLANS[method]], method+' plan')
    check(all(cfg['tuning'][k] == v for k,v in TUNING.items()), method+' settings')
    check(cfg['dataset_sizes'] == read(INPUTS/'data_audit.json')['dataset_sizes'], method+' split')
    history = rows(path/'metrics.csv')
    clients = rows(path/'client_test_metrics.csv')
    check(len(history) == n+1 and len(clients) == CLIENTS*(n+1), method+' missing rows')
    output, values = [], []
    schedule = cfg['learning_rate_schedule']
    rate, best, stale = schedule['initial_local'], None, 0
    for i, (r, mask, t) in enumerate(zip(history, masks, times, strict=True)):
        at = f'{method} round {i}'
        ids = np.flatnonzero(mask).tolist()
        check(i == int(r['round']) and float(r['modeled_time_s']) == t, at+' time')
        check(json.loads(r['selected_ids']) == ids and int(r['selected_count']) == len(ids), at+' selection')
        check(int(r['round_upload_bits']) == len(ids)*PAYLOAD_BITS and
              int(r['round_download_bits']) == (CLIENTS*PAYLOAD_BITS if i else 0), at+' bits')
        check(int(r['global_optimizer_steps']) == (cfg['global_updates_per_round'][i-1] if i else 0), at+' updates')
        losses = json.loads(r['local_probe_losses'])
        check(len(losses) == CLIENTS and all(math.isfinite(x) for x in losses), at+' probes')
        loss = mean(losses)
        check(json.loads(r['learning_rates'])['local'] == rate, at+' local rate')
        if best is None or loss < best*(1-schedule['relative_improvement']):
            best, stale = loss, 0
        elif i > schedule['warmup_rounds']:
            stale += 1
        if stale >= schedule['patience']:
            rate, stale = max(schedule['minimum_local'], rate*schedule['factor']), 0
        check(json.loads(r['next_learning_rates'])['local'] == rate and
              json.loads(r['lr_plateau_rounds'])['local'] == stale, at+' local decay')
        block = sorted(clients[i*CLIENTS:(i+1)*CLIENTS], key=lambda x:int(x['client']))
        for j,c in enumerate(block):
            check(int(c['round']) == i and int(c['client']) == j and
                  int(c['test_n']) == cfg['dataset_sizes'][j]['test_n'] and
                  0 <= float(c['accuracy']) <= 1 and math.isfinite(float(c['loss'])), at+' local test')
        v = float(r['local_accuracy_percent'])
        check(abs(100*fmean(float(c['accuracy']) for c in block)-v) < 1e-10, at+' client mean')
        values.append(v)
        output.append(dict(method=method, round=i, modeled_time_s=float(t),
                           global_accuracy_percent=float(r['global_accuracy_percent']),
                           local_accuracy_percent=v, local_trailing5_percent=fmean(values[-5:]),
                           selected_count=len(ids)))
    return output


def collect(folder, dest):
    curves = [row for m in METHODS for row in extract(folder,m)]
    dest.mkdir(parents=True, exist_ok=True)
    write_rows(dest/'curves.csv', curves)
    validate(dest/'curves.csv')
