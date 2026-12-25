# Hardware report

Measured in this project's container on 2026-12-23. Every figure below comes from a command run
here (`/proc/cpuinfo`, `free`, `df`, PyTorch, `scripts/benchmark_throughput.py`,
`fm train preflight`); nothing is taken from a datasheet.

**The CPU can change between container restarts.** After a restart on 2026-12-25 the container
ran on an Intel Xeon @ 2.80 GHz (4 vCPUs) with AVX2, AVX-512F and AVX-512 VNNI but neither
AVX-512 BF16 nor AMX. There, bf16 products over many tokens ran 2 to 4 times slower than in
float32, and the 4B model's replay generation ran about 5 times slower than on the AMX CPU below.
Long bf16 products now switch to float32 blocks on such CPUs: see `docs/MODEL_CHECKS.md`, "On a
CPU without native bf16 math". `asble doctor` shows which kind of CPU a machine has.

## Machine

| Item | Measured |
|---|---|
| CPU | Intel Xeon @ 2.10 GHz, **4 vCPUs** (one thread per core) |
| CPU features relevant to training | AVX2, FMA, AVX-512F, AVX-512 BF16, **AMX (bf16, tile)** |
| RAM | 16,868,503,552 bytes (15.7 GiB); 14.7 GiB available when measured |
| GPU | **none** (`/dev/nvidia*` absent, no `nvidia-smi`, `torch.cuda.is_available()` is false; no MPS) |
| Disk | 252G volume, 57G available (`df -h`); project 307M (198M of it the Run 1 dataset) plus a 940M virtual environment |
| OS / kernel | Linux 6.18.44 (cloud container) |
| Python / PyTorch | Python 3.13.18; torch 2.16.0+cpu, 4 intra-op threads; oneDNN available with bf16 support |
| Other libraries | huggingface_hub 2.8.0, tokenizers 0.23.3, numpy 2.5.3 |
| Not installed | transformers, safetensors, datasets, peft, bitsandbytes, pyarrow, psutil |
| Network | allow-listed hosts only (package registries, GitHub, huggingface.co and its CDN, download.pytorch.org) |

The container is ephemeral and the project is not in a git repository: anything worth keeping,
checkpoints included, has to be copied out by the owner.

## Measured training throughput (CPU)

`scripts/benchmark_throughput.py` times forward plus backward passes on random weights. The
optimizer step is not included and nothing is saved. Shapes marked "shape" reproduce a published
model's layer sizes. Their weights are random: the figures measure speed, never quality.

| Model | Parameters | Seq × batch | Mode | Time per step | Tokens/s | Peak RSS |
|---|---|---|---|---|---|---|
| `debug` | 0.78M | 256 × 8 | fp32 | 0.118 s | 17,366 | 0.37 GiB |
| `debug` | 0.78M | 256 × 8 | bf16 | — | 26,117 | — |
| `small` | 4.51M | 256 × 16 | fp32 | 0.681 s | 6,017 | 0.97 GiB |
| `small` | 4.51M | 256 × 16 | bf16 | 0.446 s | 9,192 | 0.76 GiB |
| `small`, Run 1 data and pipeline (`fm train preflight`) | 4.51M | 256 × 16 | bf16 | 0.397 s | **10,309** | 0.91 GiB |
| SmolLM2-135M shape | 134.5M | 512 × 2 | fp32, full | 3.92 s | 261 | 3.2 GiB |
| SmolLM2-135M shape | 134.5M | 512 × 2 | bf16, full | 2.19 s | 468 | 2.76 GiB |
| SmolLM2-135M shape | 134.5M | 512 × 2 | bf16, frozen base (LoRA-like) | 1.53 s | 669 | 2.34 GiB |
| SmolLM2-360M shape | 361.8M | 512 × 1 | bf16, full | 2.31 s | 221 | 4.49 GiB |
| SmolLM2-360M shape | 361.8M | 512 × 1 | bf16, frozen base | 1.44 s | 355 | 3.23 GiB |
| SmolLM2-360M shape | 361.8M | 512 × 1 | fp32, frozen base | 3.68 s | 139 | 3.11 GiB |
| Qwen2.5-0.5B shape | 494.1M | 512 × 1 | bf16, frozen base | 1.96 s | 262 | 4.75 GiB |

"Frozen base" stops weight gradients and keeps activation gradients, to approximate the compute
of LoRA. It is an approximation and was not measured with real adapters. bf16 is 1.5 to 1.8
times faster than fp32 here (AMX).

**Effective compute: about 0.38 TFLOP/s.** That is 6 × 134.5M parameters × 468 tokens/s for the
135M shape in bf16. A single data-centre GPU sustains a few hundred times more.

## What this hardware can and cannot do

| Job | Arithmetic | Verdict |
|---|---|---|
| From-scratch pre-training at a competitive scale (for example 1.7B parameters on 11T tokens, the published SmolLM2-1.7B budget) | about 37 tokens/s at 1.7B → ~9,000 years | impossible |
| From-scratch 135M model on 2T tokens | 468 tokens/s → ~135 years | impossible |
| Continued pre-training of a 360M model on 1B tokens | 221 tokens/s → ~0.8M tokens/hour → ~52 days | not feasible |
| Full fine-tuning of a 360M model on 5M tokens | ~0.8M tokens/hour → ~6 hours; memory ~6 GB of states plus activations | feasible, slow |
| LoRA fine-tuning of Qwen2.5-0.5B on 5M tokens | 262 tokens/s → ~0.94M tokens/hour → ~5.3 hours | feasible, slow |
| QLoRA | needs CUDA (bitsandbytes) | impossible here |
| From-scratch tiny model on narrow synthetic data (Run 1) | 10,309 tokens/s → 29.5M tokens in ~0.8 hours | feasible |

The CPU numbers above exclude the optimizer step and evaluation. For Run 1 the preflight
estimate includes evaluation. A competitive assistant cannot be produced on this machine.
That needs rented GPUs, which only the owner can authorise (see
[TRAINING_PLAN.md](TRAINING_PLAN.md), Stage 2).

## Reproduce

```bash
PYTHONPATH=src .venv/bin/python scripts/benchmark_throughput.py --profile small --seq-len 256 --batch 16 --steps 5 --precision bf16
```

```bash
PYTHONPATH=src .venv/bin/python scripts/benchmark_throughput.py --shape qwen2.5-0.5b --seq-len 512 --batch 1 --steps 3 --precision bf16 --mode frozen
```

```bash
FM_TRAINING_HARD_LOCK=1 PYTHONPATH=src .venv/bin/python -m foundation_model.cli train preflight --config configs/run_configs/run-001-small-synthetic.yaml --micro-batches 8
```
