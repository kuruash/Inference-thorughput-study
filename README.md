# inference-throughput-study

## Problem Statement
Inference pipelines often optimize for either latency (single request responsiveness) or throughput (aggregate serving capacity), but these goals conflict as workload shape changes. This project isolates that tradeoff in a controlled PyTorch experiment by varying batch size and input tensor dimensions across two model classes.

## Hypotheses
1. Larger batch sizes should improve throughput up to a hardware/model-specific point, then flatten or regress.
2. Per-batch latency should generally increase with batch size, even when throughput improves.
3. Larger tensor shapes should reduce throughput due to higher compute and memory traffic.
4. On CUDA, memory usage should grow with both batch size and input shape, potentially limiting scaling.

## Methodology
### Workloads
- Vision model: `SmallConvNet` with inputs `(C,H,W)` in `{(3,64,64), (3,128,128), (3,224,224)}`
- Sequence model: `TinyTransformerLike` with inputs `(seq_len, dim)` in `{(32,128), (128,128), (256,128)}`
- Batch sizes: `{1,2,4,8,16,32,64,128}`

### Timing Procedure
1. Build models once and move them to the selected device.
2. Generate one random input tensor per configuration on-device.
3. Run warmup iterations (discarded).
4. Run timed iterations with:
   - device synchronization before and after each forward pass on CUDA
   - `torch.inference_mode()` to remove autograd overhead
5. Compute:
   - mean latency per batch (ms)
   - latency standard deviation (ms)
   - throughput (samples/sec)
   - peak GPU memory delta (MB) when CUDA is available

### Determinism Controls
- Fixed random seed
- `torch.use_deterministic_algorithms(True, warn_only=True)`
- cuDNN deterministic mode enabled and benchmark mode disabled

## Running the Study
```bash
cd inference-throughput-study
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python benchmark.py --device auto --warmup-iters 10 --timed-iters 30
```

Optional flags:
- `--device {auto,cpu,cuda}`
- `--seed <int>`
- `--output-dir <relative-path>`

## Output Artifacts
- `results/raw_metrics.csv`: one row per `(model, input_shape, batch_size)` configuration
- `results/summary.txt`: compact run summary from collected measurements

## Observations To Expect
- Throughput should rise rapidly from batch size 1 to moderate batch sizes, then taper.
- Latency variance tends to be lower on CPU and can spike on GPU at large shapes/batches.
- Larger image sizes and longer sequences usually reduce throughput at fixed batch size.
- GPU peak memory should increase with both shape and batch size; this is often the first hard scaling constraint.

These are expected trends only; actual values depend on hardware, PyTorch version, and runtime settings.
