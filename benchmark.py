"""Run controlled inference throughput experiments across workload configurations."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import torch

from models import build_models
from utils import benchmark_inference, get_device, set_deterministic


BATCH_SIZES = [1, 2, 4, 8, 16, 32, 64, 128]
VISION_INPUT_SHAPES = [(3, 64, 64), (3, 128, 128), (3, 224, 224)]
SEQUENCE_INPUT_SHAPES = [(32, 128), (128, 128), (256, 128)]


@dataclass(frozen=True)
class WorkloadSpec:
    model_name: str
    model_type: str
    input_shapes: list[tuple[int, ...]]


WORKLOADS = [
    WorkloadSpec(
        model_name="small_cnn",
        model_type="vision",
        input_shapes=VISION_INPUT_SHAPES,
    ),
    WorkloadSpec(
        model_name="tiny_transformer",
        model_type="sequence",
        input_shapes=SEQUENCE_INPUT_SHAPES,
    ),
]

CSV_COLUMNS = [
    "timestamp_utc",
    "device",
    "model_name",
    "model_type",
    "batch_size",
    "input_shape",
    "warmup_iterations",
    "timed_iterations",
    "mean_latency_ms",
    "std_latency_ms",
    "throughput_samples_s",
    "gpu_peak_memory_mb",
    "status",
    "error",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inference throughput study")
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="Device selection (default: auto).",
    )
    parser.add_argument(
        "--warmup-iters",
        type=int,
        default=10,
        help="Warmup iterations discarded from metrics.",
    )
    parser.add_argument(
        "--timed-iters",
        type=int,
        default=30,
        help="Timed iterations used for metric computation.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Global random seed for deterministic setup.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results",
        help="Relative output directory for metrics artifacts.",
    )
    return parser.parse_args()


def format_shape(shape: tuple[int, ...]) -> str:
    return "x".join(str(dim) for dim in shape)


def build_input_tensor(
    model_type: str,
    batch_size: int,
    shape: tuple[int, ...],
    device: torch.device,
) -> torch.Tensor:
    if model_type == "vision":
        tensor_shape = (batch_size, *shape)
    elif model_type == "sequence":
        seq_len, model_dim = shape
        tensor_shape = (batch_size, seq_len, model_dim)
    else:
        raise ValueError(f"Unknown model_type: {model_type}")
    return torch.randn(tensor_shape, device=device, dtype=torch.float32)


def run_experiments(
    models: dict[str, torch.nn.Module],
    device: torch.device,
    warmup_iters: int,
    timed_iters: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    total_runs = len(BATCH_SIZES) * sum(len(w.input_shapes) for w in WORKLOADS)
    run_id = 0

    for workload in WORKLOADS:
        model = models[workload.model_name]
        for shape in workload.input_shapes:
            for batch_size in BATCH_SIZES:
                run_id += 1
                print(
                    f"[{run_id:02d}/{total_runs:02d}] "
                    f"model={workload.model_name} shape={format_shape(shape)} "
                    f"batch={batch_size}",
                    flush=True,
                )
                timestamp_utc = datetime.utcnow().isoformat(timespec="seconds")

                try:
                    input_tensor = build_input_tensor(
                        model_type=workload.model_type,
                        batch_size=batch_size,
                        shape=shape,
                        device=device,
                    )
                    metrics = benchmark_inference(
                        model=model,
                        input_tensor=input_tensor,
                        warmup_iterations=warmup_iters,
                        timed_iterations=timed_iters,
                        device=device,
                    )
                    row = {
                        "timestamp_utc": timestamp_utc,
                        "device": str(device),
                        "model_name": workload.model_name,
                        "model_type": workload.model_type,
                        "batch_size": batch_size,
                        "input_shape": format_shape(shape),
                        "warmup_iterations": warmup_iters,
                        "timed_iterations": timed_iters,
                        "mean_latency_ms": metrics["mean_latency_ms"],
                        "std_latency_ms": metrics["std_latency_ms"],
                        "throughput_samples_s": metrics["throughput_samples_s"],
                        "gpu_peak_memory_mb": metrics["gpu_peak_memory_mb"],
                        "status": "ok",
                        "error": "",
                    }
                except RuntimeError as exc:
                    message = " ".join(str(exc).split())
                    status = "oom" if "out of memory" in message.lower() else "runtime_error"
                    if status == "oom" and device.type == "cuda":
                        torch.cuda.empty_cache()
                    row = {
                        "timestamp_utc": timestamp_utc,
                        "device": str(device),
                        "model_name": workload.model_name,
                        "model_type": workload.model_type,
                        "batch_size": batch_size,
                        "input_shape": format_shape(shape),
                        "warmup_iterations": warmup_iters,
                        "timed_iterations": timed_iters,
                        "mean_latency_ms": float("nan"),
                        "std_latency_ms": float("nan"),
                        "throughput_samples_s": float("nan"),
                        "gpu_peak_memory_mb": float("nan"),
                        "status": status,
                        "error": message,
                    }

                rows.append(row)

    return rows


def write_csv(rows: list[dict[str, Any]], csv_path: Path) -> None:
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def parse_shape_string(shape_text: str) -> tuple[int, ...]:
    return tuple(int(token) for token in shape_text.split("x"))


def shape_size(shape: tuple[int, ...]) -> int:
    size = 1
    for value in shape:
        size *= value
    return size


def write_summary(rows: list[dict[str, Any]], summary_path: Path) -> None:
    ok_rows = [row for row in rows if row["status"] == "ok"]
    failed_rows = [row for row in rows if row["status"] != "ok"]
    lines: list[str] = []

    lines.append("Inference Throughput Study Summary")
    lines.append(f"Generated (UTC): {datetime.utcnow().isoformat(timespec='seconds')}")
    lines.append(f"Total runs: {len(rows)}")
    lines.append(f"Successful runs: {len(ok_rows)}")
    lines.append(f"Failed runs: {len(failed_rows)}")
    lines.append("")

    if not ok_rows:
        lines.append("No successful runs were recorded.")
        summary_path.write_text("\n".join(lines) + "\n")
        return

    model_names = sorted({row["model_name"] for row in ok_rows})
    for model_name in model_names:
        model_rows = [row for row in ok_rows if row["model_name"] == model_name]
        best_throughput = max(model_rows, key=lambda row: row["throughput_samples_s"])
        best_latency = min(model_rows, key=lambda row: row["mean_latency_ms"])
        largest_shape_row = max(
            model_rows,
            key=lambda row: shape_size(parse_shape_string(row["input_shape"])),
        )
        smallest_shape_row = min(
            model_rows,
            key=lambda row: shape_size(parse_shape_string(row["input_shape"])),
        )

        lines.append(f"Model: {model_name}")
        lines.append(
            "Best throughput: "
            f"{best_throughput['throughput_samples_s']:.3f} samples/s "
            f"(batch={best_throughput['batch_size']}, shape={best_throughput['input_shape']})"
        )
        lines.append(
            "Lowest mean latency: "
            f"{best_latency['mean_latency_ms']:.3f} ms "
            f"(batch={best_latency['batch_size']}, shape={best_latency['input_shape']})"
        )
        lines.append(
            "Largest input measured: "
            f"shape={largest_shape_row['input_shape']} "
            f"throughput={largest_shape_row['throughput_samples_s']:.3f} samples/s "
            f"latency={largest_shape_row['mean_latency_ms']:.3f} ms"
        )
        lines.append(
            "Smallest input measured: "
            f"shape={smallest_shape_row['input_shape']} "
            f"throughput={smallest_shape_row['throughput_samples_s']:.3f} samples/s "
            f"latency={smallest_shape_row['mean_latency_ms']:.3f} ms"
        )
        lines.append("")

    if failed_rows:
        lines.append("Failed configurations")
        for row in failed_rows:
            lines.append(
                f"{row['model_name']} shape={row['input_shape']} batch={row['batch_size']} "
                f"status={row['status']} error={row['error']}"
            )

    summary_path.write_text("\n".join(lines) + "\n")


def main() -> None:
    args = parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Requested --device cuda, but CUDA is not available.")

    force_cpu = args.device == "cpu"
    device = get_device(force_cpu=force_cpu)
    if args.device == "cuda":
        device = torch.device("cuda")

    set_deterministic(seed=args.seed)
    models = build_models(device=device)

    project_root = Path(__file__).resolve().parent
    output_dir = project_root / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "raw_metrics.csv"
    summary_path = output_dir / "summary.txt"

    rows = run_experiments(
        models=models,
        device=device,
        warmup_iters=args.warmup_iters,
        timed_iters=args.timed_iters,
    )
    write_csv(rows=rows, csv_path=csv_path)
    write_summary(rows=rows, summary_path=summary_path)

    print(f"Results written to {csv_path}")
    print(f"Summary written to {summary_path}")


if __name__ == "__main__":
    main()
