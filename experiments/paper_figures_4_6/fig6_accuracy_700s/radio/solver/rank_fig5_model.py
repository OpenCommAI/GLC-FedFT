"""Shared round-51 wireless instance and a fixed 25.6 Mbit payload in each direction."""

import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
CONFIG = HERE / "config"
SCENARIO_PATH = CONFIG / "config_1.json"
TRAINING_PATH = CONFIG / "config_2.json"
CHANNEL_PATH = HERE / "test_channel.json"
ROUND = 51
TEST_SEED = 42 + ROUND
STEPS = 300
MIN_RANK, MAX_RANK = 6, 12
FACTOR_VALUES_PER_RANK = 33_214
BITS_PER_VALUE = 32
EPSILON = 1e-12
PERSONAL_MULTIPLIER = 5


def round13(download, lora, small, upload, maximum=max):
    """Equation (13). Only the two local training tasks can overlap."""
    return download + maximum(lora, small) + upload


class HeldOutRound:
    def __init__(self, index=0):
        self.scenario = scenario = json.loads(SCENARIO_PATH.read_text())
        self.training = training = json.loads(TRAINING_PATH.read_text())
        channel = json.loads(CHANNEL_PATH.read_text(encoding="utf-8"))
        self.count = scenario["clients"]
        self.budget = scenario["max_bandwidth"]
        self.deadline = scenario["D_max"]
        self.fmax = np.asarray(channel["fmax_ghz"], dtype=np.float64)
        self.h = np.load(HERE / "test128.npy", allow_pickle=False)[index].astype(np.float64)
        if (channel["test_seed"] != TEST_SEED or self.fmax.shape != (self.count,)
                or self.h.shape != (self.count,) or not np.all(np.isfinite(self.h) & (self.h > 0))):
            raise ValueError("The cached channel is not the expected round-51 instance")
        span = np.ptp(self.fmax)
        relative_speed = (self.fmax - self.fmax.min()) / span if span else np.full(self.count, 0.5)
        self.ranks = np.rint(MIN_RANK + relative_speed * (MAX_RANK - MIN_RANK)).astype(np.int64)
        self.upload_bits = np.full(self.count, 25_600_000, dtype=np.int64)
        self.download_bits = self.upload_bits.copy()
        self.global_work = training["N"] * scenario["c_k"] * scenario["d_k"]
        self.personal_work = PERSONAL_MULTIPLIER * training["M"] * scenario["s_k"] * scenario["d_k"]
        self.noise_up = scenario["N_up"]
        self.received_up = scenario["P_up"] * self.h ** 2
        down_band = self.budget / self.count
        down_snr = scenario["P_dp"] * self.h ** 2 / (scenario["N_dp"] * down_band + EPSILON)
        down_rate = down_band * np.log2(1 + down_snr)
        self.down_time = self.download_bits / (down_rate + EPSILON)

    def uplink_rate(self, bandwidth):
        snr = self.received_up / (self.noise_up * bandwidth + EPSILON)
        return bandwidth * np.log2(1 + snr)

    def per_client_latency(self, mask, bandwidth, fp, fg):
        active_bandwidth = np.where(mask, bandwidth, 0)
        active_fg = np.where(mask, fg, 0)
        global_time = mask * self.global_work / (active_fg * 1e9 + EPSILON)
        local_time = self.personal_work / (fp * 1e9 + EPSILON)
        upload_time = mask * self.upload_bits / (self.uplink_rate(active_bandwidth) + EPSILON)
        return round13(self.down_time, global_time, local_time, upload_time, np.maximum)

    def score(self, mask, bandwidth, fp, fg):
        active_bandwidth = np.where(mask, bandwidth, 0)
        active_fg = np.where(mask, fg, 0)
        allocations = np.concatenate((active_bandwidth, fp, active_fg))
        if (not mask.any() or not np.all(np.isfinite(allocations))
                or (allocations < 0).any() or active_bandwidth.sum() > self.budget * (1 + 1e-6)
                or np.any(fp + active_fg > self.fmax * (1 + 1e-6))
                or np.any(mask & ((active_bandwidth <= 0) | (active_fg <= 0)))
                or np.any(fp <= 0)):
            return None
        return float(self.per_client_latency(mask, bandwidth, fp, fg).max())

    def min_bandwidth(self, rate):
        low = np.zeros(self.count)
        high = np.full(self.count, self.budget)
        for _ in range(47):
            mid = (low + high) / 2
            enough = self.uplink_rate(mid) >= rate
            high = np.where(enough, mid, high)
            low = np.where(enough, low, mid)
        return np.where(self.uplink_rate(high) >= rate, high, np.inf)

    def optimum(self, minimum_selected=1):
        if not 1 <= minimum_selected <= self.count:
            raise ValueError("Invalid minimum uploader count")
        # Even an unselected device must download and train the small model.
        baseline = float(np.max(self.down_time + self.personal_work / (self.fmax * 1e9)))
        # For a selected user the minimum of max(Cg/fg, Cp/fp) occurs
        # when both tasks finish at the same time with fg+fp = F.
        work = self.global_work + self.personal_work
        optimal_fg = self.fmax * (self.global_work / work)
        compute_time = work / (self.fmax * 1e9)
        cardinalities = np.zeros(1, dtype=np.uint8)
        for _ in range(self.count):
            cardinalities = np.concatenate((cardinalities, cardinalities + 1))
        eligible = cardinalities >= minimum_selected

        def feasible_sets(target):
            fg = optimal_fg
            available = target - self.down_time - compute_time
            rate = np.full(self.count, np.inf)
            np.divide(self.upload_bits, available, out=rate, where=available > 0)
            bandwidth = self.min_bandwidth(rate)
            subset_sums = np.zeros(1)
            for per_client in bandwidth:
                subset_sums = np.concatenate((subset_sums, subset_sums + per_client))
            return np.flatnonzero((subset_sums <= self.budget) & eligible), bandwidth, fg

        lower, upper = float(baseline), max(float(baseline) * 2, self.deadline)
        while not feasible_sets(upper)[0].size:
            upper *= 2
        while upper - lower > 1e-8:
            mid = (lower + upper) / 2
            if feasible_sets(mid)[0].size:
                upper = mid
            else:
                lower = mid

        masks, bandwidth, fg = feasible_sets(upper)
        mask = (masks[0] & (1 << np.arange(self.count))) != 0
        fg = np.where(mask, fg, 0)
        bandwidth = np.where(mask, bandwidth, 0)
        delay = self.score(mask, bandwidth, self.fmax - fg, fg)
        if delay is None or abs(upper - delay) > 1e-7:
            raise RuntimeError("The exhaustive allocation did not reproduce the objective")
        return {"latency_s": delay, "selected_clients": np.flatnonzero(mask).tolist(),
                "sets_checked_per_bound": int(eligible.sum()), "minimum_selected": minimum_selected,
                "fixed_floor_s": float(baseline), "winning_bandwidth_hz": bandwidth.tolist(),
                "winning_global_ghz": fg.tolist(), "winning_personal_ghz": (self.fmax-fg).tolist(),
                "eligible_solutions_at_last_bound": int(len(masks))}
