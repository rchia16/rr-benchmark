# Respiratory rate from head-worn inertial sensors

How well does a respiratory-rate estimator trained during meditation and rest
transfer to a seated Stroop task? This benchmark compares ten neural models,
six signal-processing estimators and constant baselines in 15 participants.
It measures both zero-shot transfer and the effect of individual calibration.

## Quick start

Use Python 3.11 in a fresh environment. Place the separate data archive next
to `main.py` and run the following commands from that directory.

```bash
python -m pip install -r requirements.txt
python -m zipfile -e rr-benchmark-data-v1.0.zip .
python main.py --smoke-test
```

**Dataset v1.0** · The Zenodo deposit is pending. The separate archive
`rr-benchmark-data-v1.0.zip` (370 MiB) extracts to `data/`. Its SHA-256 is
`904dbf422b485bda4bd8f711aa82b6bc9d98a81a231bf6c9c55646b78072589f`.
The archive includes a data dictionary and per-file checksums. Keep participant
signals out of Git.

The smoke test fits Direct IMU–RR for one epoch in each domain, evaluates
participant S19 with seed 0, and exercises calibration, DSP and scoring.
Open `results/smoke/benchmark_summary.csv` to inspect the result.

### Run the full benchmark

```bash
python main.py
```

This fits **1,650 models** and writes results under `results/benchmark/`.
Allow at least 15 GiB for the run. A CUDA GPU is recommended. The script
uses the first visible GPU by default and runs on CPU if CUDA is unavailable.
The tested environment used PyTorch 2.7.1 with CUDA 12.6. The full experiment
is computationally expensive, especially on CPU.

### Run a smaller comparison

```bash
# Train a single M/R model and evaluate it on both domains
python main.py --models imu_rr --subjects S19 --seeds 0 --output results/direct

# Compare two architectures across all held-out participants
python main.py --models imu_rr f0 --seeds 0 --output results/comparison

# Run only the six DSP estimators and the constants
python main.py --dsp-only --output results/dsp

# Distribute independent folds across two GPUs
python main.py --devices cuda:0 cuda:1 --output results/two-gpu

# Continue that run after interruption
python main.py --devices cuda:0 cuda:1 --output results/two-gpu --resume
```

Use `--data-dir` for a different extraction location and `--devices cpu` to
force CPU execution. Each run needs its own output directory. Resume with the
same inputs, arguments and devices. Completed training and calibration folds
are checked by hash. Interrupted folds restart, and the deterministic and
summary outputs are recomputed.

`--subjects` selects test folds. All other participants remain available as
training sources. `--models` selects M/R models and their calibration runs,
including constant comparators. Omit it to include the separate Stroop-trained
Direct control and all DSP methods. Use `python main.py --help` for options.

## Data and reference

| Domain | Eligible windows | Conditions |
| --- | ---: | --- |
| Meditation/rest (M/R) | 817 of 838 | M, R |
| Stroop | 1,429 of 1,443 | L0, L1, L2, L3 |

Each nominal 20-second window has 2,400 six-axis IMU samples (120 Hz) and
360 aligned chest samples (18 Hz). Windows advance by a nominal 10 seconds.
The neural input is ordered `[batch, time, channels]` with accelerometer x/y/z
followed by gyroscope x/y/z. Chest signals supply the training reference and
evaluation labels. Inference uses IMU alone.

The reference uses chest acquisition timestamps relative to each IMU window.
Samples must bracket the 18 Hz grid, with no gaps over three sample periods.
After interpolation, standardisation, smoothing and bandpass filtering, the
dominant FFT frequency gives breaths/min. The raw archive includes the 35
excluded windows so the eligibility decisions can be reproduced.

### Optional reconstruction

The download is ready to run. To independently reconstruct the arrays without
overwriting the downloaded copy, use the following commands.

```bash
python preprocess.py --input data/raw --output results/rebuilt/processed
python reference.py --input data/raw --output results/rebuilt/processed
python main.py --data-dir results/rebuilt --models imu_rr --subjects S19 --seeds 0 --output results/rebuilt-fold
```

`preprocess.py` applies the shared neural IMU preprocessing to each valid
window. It standardises each channel, filters at 3–70 cycles/min with a
second-order Butterworth bandpass, then applies an eight-sample moving
average. `reference.py` reconstructs the chest waveform, RR labels and
calibration metadata. The full and DSP-only commands additionally require
the raw IMU signals and sample times under `data/raw/`.

## Experimental design

1. Hold out one participant. Use the stored training, validation and purge
   assignments of the other 14 participants. Preserve the within-run order
   and the four-window causal context, including the current window.
2. Train each M/R model on seeds 0–9, selecting the checkpoint with the
   lowest source validation MAE. Evaluate the held-out M/R and Stroop windows.
   The supervised control trains on other participants' Stroop windows.
3. Calibrate the M/R models on each Stroop level and across levels at nominal
   budgets of 30, 60 and 120 seconds. Preserve original prefix and purge
   identities. Record unavailable settings when a required reference is missing.
4. For the primary chronological comparison, take the first 12 valid labels
   in the original calibration recording, purge the following window, then
   evaluate later windows (15 participants, 1,207 windows). The fixed original
   prefix sensitivity retains 9 participants and 705 windows.
5. Compute MAE, RMSE, bias (prediction minus reference) and Pearson correlation
   by participant and seed. Average seeds within participant and give participants
   equal weight. Use 2,000 participant bootstrap draws for 95% intervals.
   Undefined correlations are omitted from correlation summaries.

### Models and training

| Model IDs | Supervision | Max epochs | Batch size | Learning rate |
| --- | --- | ---: | ---: | ---: |
| `inceptiontime`, `resnet1d`, `patchtst`, `tcn`, `cnn_gru`, `stft_cnn`, `tcn_dynamics` | RR | 60 | 128 | 0.001 |
| `imu_rr` | Direct Transformer, RR | 20 | 16 | 0.0003 |
| `imu_pressure_rr`, `f0` | Reference-supervised and profile-conditioned Transformers, RR and chest STFT | 20 | 16 | 0.0003 |

Training uses AdamW, weight decay 0.0001, gradient clipping at 1 and patience
of 12 epochs. The Transformer variants weight the smooth L1 RR loss by 0.1.
The reconstruction models add the chest STFT loss with unit weight. Fold seeds
are `1000 × seed + participant number`. Fresh training can differ across
hardware and numerical libraries.

Calibration includes frozen, bias, affine, isotonic, last-layer ridge, prefix
mean and median, and prefix and transductive SpAR with paired source OLS
controls. Transductive SpAR sees all unlabelled Stroop features. Prefix SpAR
sees only prefix features. The M/R ranking does not restrict calibration.

Joint and separate Hernandez estimators and joint legacy Röddiger use the
filtered IMU in float64. The two sensor-specific Röddiger estimators use
raw IMU with gravity and measured sample times. Both abstain if at least 3%
of interpolated acceleration values exceed 10 m/s² in absolute magnitude.
The constant comparators include source mean and median, condition median,
Stroop training median and a paced 6 breaths/min baseline for meditation.

## Reading the results

| File in the run directory | Contents |
| --- | --- |
| `run.json` | Protocol, input hashes, training settings, seed and participant selection |
| `benchmark_summary.csv` | Pooled and condition-specific scores, coverage and confidence intervals |
| `benchmark_participants.csv` | Seed-averaged participant scores |
| `benchmark_predictions.csv` | Window predictions including zero-shot transfer and controls |
| `mr/leaderboard.csv` | M/R neural ranking |
| `checkpoints.csv` | Checkpoint locations and SHA-256 digests |
| `stroop/availability.csv` | Prefix, purge and evaluation counts, exclusions and reasons |
| `stroop/window_predictions.csv` | Predictions for each available Stroop setting |
| `stroop/bootstrap_intervals.csv` | Calibration scores and intervals |
| `chronological_summary.csv` | Both chronological protocols and matched controls |

Output domain `levels` denotes Stroop. Seed −1 denotes a deterministic method.
Match windows by domain, subject, condition, run index and window index.
A successful complete run writes `verified_campaign.json` with scored file
hashes. Smaller runs use `completed_subset.json`.

## Code map and checks

Start with `main.py`. The fold loop calls `trainer.py` and `evaluator.py`.
Model definitions live in `models/`, calibration fits in `calibration.py`,
and window loading, batching and splits in `dataloader/`. Shared filters,
metrics and reproducibility functions live in `utils/`.

```bash
python -m unittest discover -s tests -p 'check_*.py'
```

The model, split and numerical checks run without the data. Extract the
archive first to also check every file hash, reconstruct every eligible input
and test both chronological cohorts.
