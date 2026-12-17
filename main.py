"""Run the timestamp-corrected, participant-held-out respiratory-rate benchmark."""

import argparse
from itertools import product
import json
from pathlib import Path

import pandas as pd
import torch
import torch.multiprocessing as mp

from dataloader.dataset import fold_datasets, load_domain
from evaluator import evaluate_stroop, summarize
from models import NEURAL_CANDIDATES
from models.dsp import dsp_predictions
from trainer import candidate_settings, train_fold
from utils.reproducibility import completed, sha256, write_json


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, help="Directory for a new run or a matching --resume")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--models", nargs="+", choices=NEURAL_CANDIDATES, metavar="NAME",
                       help="M/R models to train and evaluate on Stroop. Choices include " + ", ".join(NEURAL_CANDIDATES))
    modes.add_argument("--dsp-only", action="store_true", help="Evaluate DSP and constants only")
    modes.add_argument("--smoke-test", action="store_true", help="One epoch, one seed, one participant")
    parser.add_argument("--subjects", nargs="+", help="Held-out IDs only. Keep the full source cohort.")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--devices", nargs="+", help="For example cpu or cuda:0 cuda:1")
    parser.add_argument("--resume", action="store_true", help="Reuse verified folds of the same run")
    args = parser.parse_args()
    args.control = args.models is None and not args.dsp_only
    args.dsp = args.models is None
    args.models = [] if args.dsp_only else (args.models or list(NEURAL_CANDIDATES))
    if args.smoke_test:
        if args.subjects is not None or args.seeds != list(range(10)):
            parser.error("--smoke-test fixes S19 and seed 0. Omit --subjects and --seeds.")
        args.models, args.seeds, args.subjects = ["imu_rr"], [0], ["S19"]
    if args.output is None:
        args.output = Path("results") / ("smoke" if args.smoke_test else "benchmark")
    args.devices = args.devices or ["cuda:0" if torch.cuda.is_available() and not args.dsp_only else "cpu"]
    for device in args.devices:
        dev = torch.device(device)
        if dev.type == "cuda" and (dev.index or 0) >= torch.cuda.device_count():
            parser.error(f"Unavailable GPU {device}. Use --devices cpu to run on CPU.")
        if dev.type not in ("cpu", "cuda"):
            parser.error("Use cpu or cuda:N")
    for values in (args.devices, args.models, args.seeds, args.subjects or []):
        if len(values) != len(set(values)):
            parser.error(f"Duplicate entries in {values}")
    if min(args.seeds) < 0 or max(args.seeds) > 4294966:
        parser.error("Seeds must be between 0 and 4294966")
    return args


def prepare_run(args, cohort):
    args.subjects = args.subjects or cohort
    unknown = set(args.subjects) - set(cohort)
    if unknown:
        raise ValueError(f"Unknown participants {sorted(unknown)}. Available IDs are {cohort}")
    args.full = (args.control and not args.smoke_test and sorted(args.subjects) == cohort
                 and sorted(args.seeds) == list(range(10)))
    inputs = [args.data_dir / "processed" / domain / name
              for domain in ("mr", "stroop") for name in ("imu.npy", "pressure.npy", "windows.csv")]
    if args.models:
        inputs.append(args.data_dir / "processed/stroop/calibration_partitions.csv")
    if args.dsp:
        inputs.extend(args.data_dir / "raw" / domain / name
                      for domain in ("mr", "stroop") for name in ("imu.npy", "imu_time.npy", "windows.csv"))
    for path in inputs:
        if not path.is_file():
            raise FileNotFoundError(f"Missing benchmark input {path}. Extract the complete data archive.")

    settings = {
        "reference": "timestamp-aligned chest FFT, 360 samples at 18 Hz",
        "training": {name: candidate_settings(name, 1 if args.smoke_test else None) for name in args.models},
        "aggregation": "mean over seeds within each participant, then equal participant weights",
        "bootstrap_draws": 2000,
        "models": args.models, "seeds": args.seeds, "held_out": args.subjects,
        "control": args.control, "dsp": args.dsp, "smoke_test": args.smoke_test,
        "torch": str(torch.__version__), "devices": args.devices,
        "inputs": {str(p.relative_to(args.data_dir)): sha256(p) for p in inputs},
    }
    manifest = args.output / "run.json"
    if args.resume:
        if not manifest.exists() or json.loads(manifest.read_text()) != settings:
            raise ValueError("Resume requires the original data, devices and experiment settings")
    else:
        if args.output.exists() and any(args.output.iterdir()):
            raise FileExistsError(f"{args.output} contains files. Use --resume or a new --output.")
        write_json(manifest, settings)


def train_and_evaluate(rank, args, tasks):
    """Each device owns disjoint folds. No gradients are shared across folds."""
    device = torch.device(args.devices[rank])
    torch.set_num_threads(2)
    mr = load_domain(args.data_dir, "mr")
    stroop = load_domain(args.data_dir, "stroop")
    partitions = pd.read_csv(args.data_dir / "processed/stroop/calibration_partitions.csv")
    for domain, model, seed, subject in tasks[rank::len(args.devices)]:
        print(f"{device}  {domain}  {model}  seed {seed}  {subject}", flush=True)
        base = "mr" if domain == "mr" else "stroop/controls/imu_rr_loso"
        fold = Path("folds") / model / f"seed_{seed:03}" / subject
        training = args.output / base / fold
        calibration = args.output / "stroop" / fold
        trained = completed(training)
        if trained and (domain == "stroop" or completed(calibration)):
            continue
        datasets = fold_datasets(mr if domain == "mr" else stroop, subject)
        if not trained:
            train_fold(model, seed, subject, device, datasets, training, epochs=1 if args.smoke_test else None)
        if domain == "mr":
            evaluate_stroop(model, seed, subject, device, datasets, stroop, partitions,
                            training / "best_model.pt", calibration)


def main():
    args = parse_args()
    mr = load_domain(args.data_dir, "mr")
    stroop = load_domain(args.data_dir, "stroop")
    cohort = sorted(mr[0].subject.unique())
    if set(cohort) != set(stroop[0].subject) or (len(cohort), len(mr[0]), len(stroop[0])) != (15, 817, 1429):
        raise ValueError("Expected the corrected 15-participant benchmark with 817 M/R and 1429 Stroop windows")
    prepare_run(args, cohort)

    tasks = list(product(["mr"], args.models, args.seeds, args.subjects))
    if args.control:
        tasks += list(product(["stroop"], ["imu_rr"], args.seeds, args.subjects))
    if tasks:
        if len(args.devices) == 1:
            train_and_evaluate(0, args, tasks)
        else:
            mp.spawn(train_and_evaluate, args=(args, tasks), nprocs=len(args.devices))

    dsp = pd.DataFrame()
    if args.dsp:
        print("Evaluating all six signal-processing estimators", flush=True)
        parts = []
        for domain, (windows, imu, _) in (("mr", mr), ("stroop", stroop)):
            held_out = windows[windows.subject.isin(args.subjects)]
            parts.append(dsp_predictions(args.data_dir, domain, held_out, imu))
        dsp = pd.concat(parts, ignore_index=True)
        dsp.to_csv(args.output / "dsp_predictions.csv", index=False)

    summarize(args, mr[0], stroop[0], dsp)
    print(f"Finished {'full campaign' if args.full else 'subset'} in {args.output}")


if __name__ == "__main__":
    main()
