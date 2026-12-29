"""Replay the archived pdd005 solver with 25.6 Mbit per transmission."""
from contextlib import contextmanager
from functools import lru_cache
import hashlib
import json
import sys
from unittest.mock import patch

import numpy as np

from pdd_src import rank_fig5_model as radio

PAYLOAD_BITS = 25_600_000


@contextmanager
def _alias(name, module):
    """Resolve an absolute import in the archived sources without changing other solvers."""
    old = sys.modules.get(name)
    sys.modules[name] = module
    try:
        yield
    finally:
        if old is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = old


@lru_cache(maxsize=1)
def _source():
    protocol = json.loads((radio.HERE / "pdd_protocol.json").read_text(encoding="utf-8"))
    for name, expected in protocol["hashes"].items():
        if name in {"audit.json", "resume_run.py", "pdd_alloc.npz"}:
            continue
        if hashlib.sha256((radio.HERE / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Modified pdd005 input {name}")
    if radio.STEPS != 300 or protocol["tau_cpu"] != .005 or protocol["tau_bw"] != .005:
        raise ValueError("PDD solver settings differ from the reference")
    from pdd_src.legacy_src import dotdic
    with _alias("dotdic", dotdic):
        from pdd_src.legacy_src import PDD
    with _alias("rank_fig5_model", radio):
        from pdd_src import run_rank_pdd
    return run_rank_pdd, PDD


def _case(channel):
    h = np.asarray(channel, dtype=np.float64)
    if h.shape != (20,) or not np.all(np.isfinite(h) & (h > 0)):
        raise ValueError("PDD needs a length-20 vector of positive channel amplitudes")
    case = radio.HeldOutRound()
    if (case.global_work, case.personal_work) != (800_000_000, 600_000_000):
        raise ValueError("Incorrect CPU cycle budgets")
    # Set the physical payload before the first golden-section subproblem.
    # The archived solver reads upload_bits and down_time for the candidate
    # costs, then uses the same arrays for every iteration's Eq. (13) score.
    # LoRA ranks are kept independent of this transmission budget.
    case.upload_bits = np.full(case.count, PAYLOAD_BITS, dtype=np.int64)
    case.download_bits = case.upload_bits.copy()
    case.h = h
    s = case.scenario
    case.received_up = s["P_up"] * h**2
    bw = case.budget / case.count
    snr = s["P_dp"] * h**2 / (s["N_dp"] * bw + radio.EPSILON)
    case.down_time = case.download_bits / (bw * np.log2(1 + snr) + radio.EPSILON)
    return case


def solve(channel):
    """Return raw iteration-300 rows [z, B in Hz, personal GHz, LoRA GHz].

    Use one process per worker as in the reference runner. Only selected
    clients consume the stored (damped) uplink bandwidth.
    """
    runner, legacy = _source()
    case = _case(channel)
    with _alias("PDD", legacy), patch.object(runner, "HeldOutRound", lambda index: case), \
            patch.object(sys, "path", sys.path.copy()):
        a = runner.solve(0)[-1].copy()
    if a.shape != (4, 20) or not np.all(np.isfinite(a)) or not np.isin(a[0], (0, 1)).all():
        raise ValueError("Invalid final PDD allocation")
    mask = a[0].astype(bool)
    if mask.sum() < 5 or case.score(mask, *a[1:]) is None:
        raise ValueError("PDD did not produce a feasible five-or-more allocation")
    return a


def verify():
    """Check the round-51 solution against an independent fixed-bit calculation."""
    h = np.load(radio.HERE / "test128.npy", allow_pickle=False)[0].astype(np.float64)
    case = _case(h)
    z, b, fp, fg = solve(h)
    mask = z.astype(bool)
    s = case.scenario
    down_band = s["max_bandwidth"] / len(h)
    down = 25_600_000 / (down_band * np.log2(1 + s["P_dp"] * h**2 /
                                              (s["N_dp"] * down_band + 1e-12)) + 1e-12)
    up = np.zeros_like(h)
    up[mask] = 25_600_000 / (b[mask] * np.log2(1 + s["P_up"] * h[mask]**2 /
                                                (s["N_up"] * b[mask] + 1e-12)) + 1e-12)
    compute = 0.6 / fp
    compute[mask] = np.maximum(compute[mask], 0.8 / fg[mask])
    expected = down + compute + up
    np.testing.assert_allclose(case.per_client_latency(mask, b, fp, fg), expected, rtol=1e-12)
    print("PDD fixed 25.6 Mbit, round 51:", expected.max(), "s, clients", np.flatnonzero(mask))


if __name__ == "__main__":
    verify()
