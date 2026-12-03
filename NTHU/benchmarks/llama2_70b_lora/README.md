# MLPerf Training v6.0 — Llama 2 70B LoRA (closed division)

SCC26 student cluster submission: **14 × NVIDIA GH200 96GB, one GPU per node**,
pure data parallelism (TP = PP = CP = 1), GBS = 14.

System description: `../../systems/student_system.json`.
Results: `../../results/student_system/llama2_70b_lora/result_0.txt` … `result_9.txt`.

## What was run

NVIDIA's MLPerf v5.0 `llama2_70b_lora` implementation (NeMo / Megatron-Core in the
`nvcr.io/nvidia/pytorch:25.04-py3` container, run with Apptainer), plus the patches in
`source-or-patches/`. The configuration of all ten runs is in `config.sh`; one timed
run is `run_and_time.sh`.

Two things are worth pointing out, because they are what make a 70B model trainable on
a 96 GB GPU without tensor or context parallelism:

1. **The frozen base weights are stored and computed in FP8.** 69 G parameters of bf16
   would be ~138 GB. `FP8=True` comes unmodified from NVIDIA's own `config_common.sh`,
   so this is an exercised path, not something invented here; the bf16 checkpoint is
   restored into FP8 parameters. A run's own log records
   `lowest_numerical_precision_in_linear: fp8`.
2. **Saved activations are offloaded to Grace host memory instead of being recomputed.**
   With `CP=1` the per-GPU sequence is the full 8192 tokens, and the activations do not
   fit beside the weights. Rather than pay full recompute, 79 of the 80 layers' saved
   tensors are moved over NVLink-C2C (900 GB/s) into the node's 480 GB of LPDDR5X
   (`source-or-patches/cpu_offload_patch.py`). Measured peak HBM is ~76.9 GiB, against
   ~79.6 GiB for full recompute on the same code, and it is faster.

Because LoRA freezes the base weights there is no optimizer state to shard and no base
gradient to reduce, so the only cross-node traffic per step is the LoRA adapter gradient
all-reduce — tens of MB at `lora_rank=16` over `qkv_proj,o_proj`. That is what makes
one-GPU-per-node data parallelism the right shape here, and why `TP`/`CP` groups larger
than 1 (which would cross InfiniBand) were not used.

## Layout

| Path | What it is |
| --- | --- |
| `config.sh` | the configuration of all ten runs, with the power settings |
| `run_and_time.sh` | one timed run (calls `source-or-patches/run_final.sh`) |
| `source-or-patches/` | the launcher, configs and patches applied to NVIDIA's v5.0 code (see `MANIFEST.md` there) |
| `scripts/build_container.sh`, `containers/llama2_70b_lora_ngc25.04.def` | the Apptainer image |
| `scripts/run_competition.sh` | the ten runs as one Slurm dependency chain, as submitted |
| `scripts/cpu_gov.sh` | CPU governor and frequency ceiling on every node |
| `scripts/check_compliance.sh` | MLPerf compliance checker on one log |
| `configs/site.env.example` | site paths and Slurm partition; copy to `configs/site.env` |

Requirements: Slurm, Apptainer, aarch64 GH200 nodes and a filesystem every node mounts at
the same path. The power and cooling settings use our site's own tools: `nv_power`
(module power cap), `fan_speed` (chassis fans) and `sh_all --root` (CPU governor, via
`scripts/cpu_gov.sh`). Without them a single run prints a warning and continues with the
machine as it is; `scripts/run_competition.sh` refuses to start.

## Reproducing

Run everything from this directory.

```bash
# 0. site paths
cp configs/site.env.example configs/site.env   # set WORK_ROOT, PARTITION, ...

# 1. container, patched implementation, dataset and checkpoint
source-or-patches/setup.sh   # first run: submits the container build (~40 min) and stops
source-or-patches/setup.sh   # after the build: clones NVIDIA v5.0 at a pinned commit,
                             # applies the patches, downloads the dataset and the
                             # 138 GB checkpoint into DATA_ROOT

# 2. one run
SEED=1234 ./run_and_time.sh

# 3. all ten, as submitted (one Slurm dependency chain, one output dir per run)
SEEDS='1234 2468 4680 5678 5791 3579 6802 7913 8024 9135' scripts/run_competition.sh
```

`scripts/run_competition.sh` writes the logs to `$WORK_ROOT/runs/competition/results/result_1.txt`
… `result_10.txt` and prints the score; they were renamed `result_0.txt` … `result_9.txt`
for the submission.

## Convergence and compliance

Target: evaluation loss ≤ 0.925, first reached at an evaluation that is a multiple of
392 samples, with the first 3 evaluations skipped (`FLOOR(0.125 × 14 + 2)`).

The ten runs converge at 3528–4312 samples. Checked with the MLPerf logging package at
ruleset 6.0.0:

```bash
python -m mlperf_logging.rcp_checker      ../../results/student_system/llama2_70b_lora \
                                          --rcp_usage training --rcp_version 6.0.0 --verbose
python -m mlperf_logging.package_checker  <team> training 6.0.0 --werror
bash sources/logging/scripts/verify_for_v6.0_training.sh <team>
```

Rank 0 alone writes the MLPerf log, and every run has its own output directory: on NFS,
`O_APPEND` from two clients is not atomic, and a second writer silently overwrites the
first one's tail.

## Power

SCC26 allows 10 kW for the whole cluster, measured at 1-second intervals, during the
runs and between them. These runs hold the Grace+Hopper module cap at 580 W per node
and the chassis fans at a fixed 30%, with the CPU governor at `schedutil` and a 2.0 GHz
ceiling. The power settings are not part of the MLPerf configuration, but they are part
of how these times were produced, so they are recorded in `config.sh`. They are applied by
`source-or-patches/run_final.sh` (`POWER_CAP`, `FAN_SPEED`, pre-cool) and
`scripts/cpu_gov.sh` (governor and ceiling).
