"""Recompute the 128-channel means from the final resource allocations."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from solver.common.rank_fig5_model import HeldOutRound, STEPS, HERE

N, K = 128, 20


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def smooth(values):
    out = np.empty_like(values)
    for i in range(len(values)):
        r = min(i, len(values) - 1 - i, 30)
        weights = np.exp(-.5 * (np.arange(-r, r + 1) / 10.) ** 2)
        out[i] = np.average(values[i-r:i+r+1], weights=weights)
    return out


def replay(cases, mask, bandwidth, fp, fg, *, ghz=False):
    if any(a.shape != mask.shape or not np.isfinite(a).all() for a in (bandwidth, fp, fg)):
        raise ValueError("Invalid allocations")
    if not np.isin(mask, [0, 1]).all() or mask.shape[-2:] != (N, K):
        raise ValueError("Invalid mask")
    z = mask.astype(bool)
    if (z.sum(-1).min() < 5 or (bandwidth[z] <= 0).any() or (fg[z] <= 0).any()
            or (fp <= 0).any() or ((bandwidth * z).sum(-1) > cases[0].budget * 1.000001).any()
            or (fp + z * fg > cases[0].fmax * 1.000001).any()):
        raise ValueError("Allocation violates the Fig. 5 resource checks")
    # The archived PDD verifier used GHz directly. The neural verifiers used Hz.
    # Keep the evaluation order to avoid double-precision rounding differences.
    cfg = cases[0]
    scale = 1. if ghz else 1.e9
    unit = 1.e9 if ghz else 1.
    large = np.divide(cfg.global_work / unit, fg * scale, out=np.zeros_like(fg), where=z)
    local = (cfg.personal_work / unit) / (fp * scale)
    down = np.stack([case.down_time for case in cases])
    power = np.stack([case.received_up for case in cases])
    width = z * bandwidth
    rate = width * np.log2(1. + power / (cfg.noise_up * width + 1.e-12))
    up = z * (cfg.upload_bits / (rate + 1.e-12))
    return (down + np.maximum(large, local) + up).max(axis=-1)


def aggregate(paths, target):
    cases = [HeldOutRound(i) for i in range(N)]
    reference = hashlib.sha256((HERE / "test128.npy").read_bytes()).digest()
    for path in paths.values():
        if hashlib.sha256((path / "test128.npy").read_bytes()).digest() != reference:
            raise ValueError(f"Unexpected channel file in {path}")

    records = read(paths["optimal"] / "exhaustive.json")["scenarios"]
    if [row["index"] for row in records] != list(range(N)):
        raise ValueError("Incomplete optimal solutions")
    best = [row["five"] for row in records]
    z = np.asarray([np.isin(np.arange(K), row["selected_clients"]) for row in best])
    optimum = replay(cases, z, *[
        np.asarray([row[f] for row in best], dtype=np.float64)
        for f in ("winning_bandwidth_hz", "winning_personal_ghz", "winning_global_ghz")
    ])
    np.testing.assert_allclose(optimum, [row["latency_s"] for row in best], rtol=0, atol=1.e-7)
    series = {"optimum": np.full(STEPS, optimum.mean())}
    for job, name in [("pdd", "pdd"), ("du", "du_pdd"), ("mdu", "mdu_pdd"), ("tns", "tns_csi")]:
        folder = paths[job]
        slug = "tns" if job == "tns" else name
        idx = slice(None)
        if job == "tns":
            arms = read(folder / "tns_protocol.json")["arms"]
            idx = (slice(None), arms.index("tns_csi"))
        with np.load(folder / (slug + "_alloc.npz"), allow_pickle=False) as a:
            allocation = [a[k][idx].astype(np.float64) for k in ("mask", "b_hz", "fp_ghz", "fg_ghz")]
        if allocation[0].shape != (STEPS, N, K):
            raise ValueError(f"Incomplete result for {name}")
        times = replay(cases, *allocation, ghz=job == "pdd")
        if (times < optimum - 1.e-6).any():
            raise ValueError(f"{name} violates the optimal reference")
        means = times.mean(axis=1)
        if job == "pdd":
            expected = read(folder / "pdd_protocol.json")["mean_s"]
        else:
            with (folder / (slug + "_test.csv")).open(encoding="utf-8-sig", newline="") as f:
                rows = [r for r in csv.DictReader(f) if r.get("arm", name) == name]
            if [int(r["iteration"]) for r in rows] != list(range(1, STEPS+1)):
                raise ValueError(f"Unexpected iteration order for {name}")
            expected = [float(r["mean_test_s"]) for r in rows]
        np.testing.assert_allclose(means, expected, atol=2.e-6, rtol=1.e-6)
        series[name] = means

    columns = {"iteration": range(1, STEPS+1), "channels": [N] * STEPS}
    for name, raw in series.items():
        columns[f"mean128_{name}_s"] = raw.tolist()
        columns[f"mean128_{name}_display_s"] = (raw if name == "optimum" else smooth(raw)).tolist()
        print(f"{name}: {raw[0]:.6f} -> {raw[-1]:.6f} s")
    with Path(target).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        writer.writerows(zip(*columns.values()))
