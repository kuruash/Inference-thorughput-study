"""Utility helpers for deterministic, device-aware benchmarking."""

from __future__ import annotations

import statistics
import time
from typing import Any

import torch
from torch import nn


def get_device(force_cpu: bool = False) -> torch.device:
    if force_cpu:
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_deterministic(seed: int = 0) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def maybe_synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def throughput_from_latency(batch_size: int, mean_latency_s: float) -> float:
    if mean_latency_s <= 0:
        return float("inf")
    return batch_size / mean_latency_s


def benchmark_inference(
    model: nn.Module,
    input_tensor: torch.Tensor,
    warmup_iterations: int,
    timed_iterations: int,
    device: torch.device,
) -> dict[str, Any]:
    """Run warmup + timed loops for one fixed model/input configuration."""
    if warmup_iterations < 0 or timed_iterations <= 0:
        raise ValueError("warmup_iterations must be >= 0 and timed_iterations must be > 0")

    latencies_s: list[float] = []
    baseline_memory_bytes = 0

    with torch.inference_mode():
        for _ in range(warmup_iterations):
            _ = model(input_tensor)
        maybe_synchronize(device)

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
            baseline_memory_bytes = torch.cuda.memory_allocated(device)

        for _ in range(timed_iterations):
            maybe_synchronize(device)
            start = time.perf_counter()
            _ = model(input_tensor)
            maybe_synchronize(device)
            latencies_s.append(time.perf_counter() - start)

    mean_latency_s = statistics.fmean(latencies_s)
    std_latency_s = statistics.stdev(latencies_s) if len(latencies_s) > 1 else 0.0
    throughput_samples_s = throughput_from_latency(input_tensor.shape[0], mean_latency_s)

    gpu_peak_memory_mb = float("nan")
    if device.type == "cuda":
        peak_allocated = torch.cuda.max_memory_allocated(device)
        delta_peak = max(peak_allocated - baseline_memory_bytes, 0)
        gpu_peak_memory_mb = delta_peak / (1024**2)

    return {
        "mean_latency_ms": mean_latency_s * 1_000.0,
        "std_latency_ms": std_latency_s * 1_000.0,
        "throughput_samples_s": throughput_samples_s,
        "gpu_peak_memory_mb": gpu_peak_memory_mb,
    }
