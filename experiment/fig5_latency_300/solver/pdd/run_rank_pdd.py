"""Run the legacy PDD outer loop with rank-dependent LoRA communication."""

import multiprocessing as mp
import os
from io import StringIO
import json
import math
import sys
from contextlib import redirect_stdout
from unittest.mock import patch

import numpy as np
import torch

from rank_fig5_model import EPSILON, HERE, STEPS, TEST_SEED, HeldOutRound, round13


SOURCE = HERE / "legacy_src"
MINIMUM_SELECTED = 5
DAMPING = 0.005


def solve(index):
    if str(SOURCE) not in sys.path: sys.path.insert(0, str(SOURCE))
    import PDD as legacy

    torch.set_num_threads(1)
    problem = HeldOutRound(index)
    scenario = legacy.DotDic(problem.scenario.copy())
    training = legacy.DotDic({**problem.training, "outer_iters": STEPS})
    amplitude = torch.as_tensor(problem.h, dtype=torch.float32)
    native_subproblem = legacy.solve_subproblem
    records = []

    def fixed_channel(num_users, max_distance):
        if (num_users, max_distance) != (scenario.clients, scenario.max_distance):
            raise ValueError("PDD requested a different channel shape or range")
        return amplitude

    def rank_subproblem(channel, client, z, bandwidth, lambda1, lambda2, lambda3,
                        rho1, rho2, rho3, paras, sce, capacities, z_min):
        # The native callback does not pass the client index or the personal
        # frequency. Recover those from the same native CPU split used by the
        # subproblem while retaining its golden-section search and penalties.
        def rank_client_delay(selected, bandwidth_hz, _h, _sce, _paras, global_cpu):
            personal_cpu, _ = legacy.optimal_fg_given_budget(
                selected, paras, sce, client, capacities[client]
            )
            personal_time = problem.personal_work / (personal_cpu * 1e9 + EPSILON)
            lora_time = upload_time = 0.0
            if selected:
                received = problem.received_up[client]
                noise = problem.noise_up * bandwidth_hz + EPSILON
                rate = bandwidth_hz * math.log2(1 + received / noise)
                lora_time = problem.global_work / (global_cpu * 1e9 + EPSILON)
                upload_time = problem.upload_bits[client] / (rate + EPSILON)
            return float(round13(problem.down_time[client], lora_time, personal_time, upload_time))

        with patch.object(legacy, "calculate_user_delay", rank_client_delay):
            return native_subproblem(channel, client, z, bandwidth, lambda1, lambda2, lambda3,
                                     rho1, rho2, rho3, paras, sce, capacities, z_min)

    def record_delay(z, bandwidth, _channel, _sce, _paras, _capacity, _rank,
                     personal, global_, *, use_softmax_max=True, gamma=2.0):
        mask = np.asarray(z, dtype=bool)
        bands, fp, fg = (np.asarray(allocation, dtype=np.float64)
                         for allocation in (bandwidth, personal, global_))
        per_client = problem.per_client_latency(mask, bands, fp, fg)
        hard_delay = float(per_client.max())
        legacy_delay = float(np.logaddexp.reduce(gamma * per_client) / gamma)
        records.append((mask,bands,fp,fg,legacy_delay))
        return legacy_delay if use_softmax_max else hard_delay

    with (patch.object(legacy, "generate_channel_gains", fixed_channel),
          patch.object(legacy, "solve_subproblem", rank_subproblem),
          patch.object(legacy, "calculate_total_delay", record_delay),
          StringIO() as log,
          redirect_stdout(log)):
        iterations, delays = legacy.train_pdd(training, scenario, problem.fmax, problem.ranks)

    if iterations != list(range(STEPS)) or delays != [row[-1] for row in records]:
        raise RuntimeError("Captured PDD iterations do not match the legacy outer loop")
    return np.stack([np.stack(r[:4]) for r in records])


if __name__ == "__main__":
    torch.set_num_threads(1)
    with mp.get_context("fork").Pool(min(4,len(os.sched_getaffinity(0)))) as pool:
        results=[]
        for i,a in enumerate(pool.imap(solve,range(128)),1):
            results.append(a)
            if i%8==0 or i==1: print(f"PDD {i}/128 scenarios",flush=True)
    a=np.stack(results,axis=1)
    assert a.shape==(300,128,4,20)
    np.savez_compressed(HERE/"pdd_alloc.npz",mask=a[:,:,0,:].astype(bool),b_hz=a[:,:,1,:],
                        fp_ghz=a[:,:,2,:],fg_ghz=a[:,:,3,:])
