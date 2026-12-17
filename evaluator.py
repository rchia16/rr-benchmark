"""Inference, Stroop evaluation and participant-level reporting."""

import hashlib
import json
from itertools import product
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch

from calibration import CALIBRATION_METHODS, adaptation_predictions, prepare_spar_source, spar_predictions
from dataloader.dataset import KEYS, WindowDataset, context_loader, metadata, subset
from dataloader.splits import CHRONOLOGICAL_SETTINGS, STROOP_SCENARIOS, mapped_split
from models import CandidateModel, CandidateOutput
from utils.metrics import metrics, scoring_table, bootstrap_intervals
from utils.reproducibility import completed, json_default, mark_complete, sha256, write_json


def forward_batch(model: CandidateModel, batch, device: torch.device) -> tuple[CandidateOutput, torch.Tensor, torch.Tensor]:
    x, pressure, _condition, rr, context, context_mask = batch
    x = x.float().to(device)
    pressure = pressure.float().to(device)
    rr = rr.float().to(device).reshape(-1)
    output = model(x, context.float().to(device), context_mask.to(device))
    return output, pressure, rr


def collect_predictions(
    model: CandidateModel, dataset: WindowDataset, settings: dict[str, Any],
    device: torch.device, context_windows: int = 4,
) -> dict[str, Any]:
    loader = context_loader(dataset, int(settings["batch_size"]), False, 0, context_windows)
    model.eval()
    predictions, targets, latents = [], [], []
    with torch.no_grad():
        for batch in loader:
            output, _pressure, rr = forward_batch(model, batch, device)
            predictions.append(output.prediction.detach().cpu().reshape(-1).numpy())
            targets.append(rr.detach().cpu().numpy())
            latents.append(output.latent.detach().cpu().numpy())
    return {
        "prediction": np.concatenate(predictions),
        "target": np.concatenate(targets),
        "latent": np.concatenate(latents),
        "metadata": list(dataset.metadata),
    }


def initialize_candidate(model: CandidateModel, dataset: WindowDataset, device: torch.device, context_windows: int = 4) -> None:
    loader = context_loader(dataset, 2, False, 0, context_windows)
    batch = next(iter(loader))
    model.to(device)
    model.eval()
    with torch.no_grad():
        output, pressure, _rr = forward_batch(model, batch, device)
        if output.pressure_stft is not None:
            model.network.pressure_stft_target(pressure, target_tokens=output.pressure_stft.size(1))


def load_checkpoint(path, train_data, device):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = CandidateModel(checkpoint["model"], checkpoint["input_channels"])
    initialize_candidate(model, train_data, device)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.eval(), checkpoint["settings"]


def scored_identity(metadata: Sequence[Any], indices: np.ndarray) -> str:
    text = "\n".join(
        f"{metadata[index].subject}|{metadata[index].condition}|{metadata[index].run_index}|{metadata[index].window_index}"
        for index in indices
    )
    return hashlib.sha256(text.encode()).hexdigest()


def add_metric_rows(
    participant_rows: list[dict[str, Any]],
    condition_rows: list[dict[str, Any]],
    base: dict[str, Any],
    target: np.ndarray,
    prediction: np.ndarray,
    conditions: np.ndarray,
) -> None:
    participant_rows.append({**base, **metrics(target, prediction)})
    for condition in sorted(set(conditions.tolist())):
        keep = conditions == condition
        condition_rows.append({**base, "condition": condition, **metrics(target[keep], prediction[keep])})


BUDGETS = (30, 60, 120)
SCENARIOS = tuple(product(BUDGETS, STROOP_SCENARIOS)) + tuple((120, name) for name in CHRONOLOGICAL_SETTINGS)


def evaluate_stroop(model_name, seed, subject, device, datasets, stroop, partitions, checkpoint, fold_dir):
    """Fit each adaptation on the prescribed support and record unavailable settings."""
    train, validation, _ = datasets
    model, settings = load_checkpoint(checkpoint, train, device)
    source_train = collect_predictions(model, train, settings, device)
    source_validation = collect_predictions(model, validation, settings, device)
    target = subset(stroop, stroop[0].loc[stroop[0].subject.eq(subject)])
    target_cache = collect_predictions(model, target, settings, device)
    original_rows = partitions.loc[partitions.subject.eq(subject)]
    original = metadata(original_rows)
    chronology = original_rows.set_index(KEYS[1:]).partition
    fold_dir.mkdir(parents=True, exist_ok=True)
    score_calibrations(model_name, seed, subject, source_train, source_validation,
                       target_cache, original, chronology, fold_dir)


def score_calibrations(model_name, seed, subject, source_train, source_validation,
                       target_cache, original, chronology, fold_dir):
    windows = target_cache["metadata"]
    indices = np.arange(len(windows))
    conditions = np.asarray([item.condition for item in windows])
    fold = dict(model=model_name, seed=seed, subject=subject)
    participant_rows, condition_rows, prediction_rows = [], [], []
    availability_rows, parameter_rows = [], []
    spar_source = prepare_spar_source(source_train["latent"], source_train["target"])
    spar_fits = {}

    def record(base, scored, predictions):
        targets = target_cache["target"][scored]
        add_metric_rows(participant_rows, condition_rows, base, targets, predictions, conditions[scored])
        for index, target, prediction in zip(scored, targets, predictions, strict=True):
            item = windows[index]
            prediction_rows.append(dict(
                **base, condition=item.condition, run_index=item.run_index,
                window_index=item.window_index, start_time=item.start_time,
                rr_true=target, rr_pred=prediction,
            ))

    zero = dict(**fold, method="none", calibration_scenario="none", calibration_seconds=0,
                scored_window_hash=scored_identity(windows, indices))
    record(zero, indices, target_cache["prediction"])

    for seconds, scenario in SCENARIOS:
        prefix, purge, scored, error = mapped_split(original, chronology, windows, scenario, seconds, 10, 1)
        identity = scored_identity(windows, scored) if not error else ""
        counts = dict(n_calibration_windows=len(prefix), n_purge_windows=len(purge),
                      n_scored_windows=len(scored))
        for method in CALIBRATION_METHODS:
            base = dict(**fold, method=method, calibration_scenario=scenario,
                        calibration_seconds=seconds, scored_window_hash=identity)
            if error:
                availability_rows.append(dict(**base, **counts, available=False, reason=error))
                continue
            if method.startswith("spar_"):
                outputs = spar_predictions(method, source_train, target_cache["latent"],
                                           prefix, scored, spar_source, spar_fits)
            else:
                prediction, parameters, reason = adaptation_predictions(
                    method, source_train, source_validation, target_cache, prefix, scored
                )
                if reason:
                    availability_rows.append(dict(**base, **counts, available=False, reason=reason))
                    continue
                outputs = [(method, prediction, parameters)]

            for name, prediction, parameters in outputs:
                result = {**base, "method": name}
                availability_rows.append(dict(**result, **counts, available=True, reason="ok"))
                encoded = json.dumps(parameters, sort_keys=True, default=json_default)
                parameter_rows.append(dict(**result, parameters_json=encoded))
                record(result, scored, np.asarray(prediction, dtype=float))

    pd.DataFrame(participant_rows).to_csv(fold_dir / "participant_metrics.csv", index=False)
    pd.DataFrame(condition_rows).to_csv(fold_dir / "condition_metrics.csv", index=False)
    pd.DataFrame(prediction_rows).to_csv(fold_dir / "window_predictions.csv", index=False)
    pd.DataFrame(availability_rows).to_csv(fold_dir / "availability.csv", index=False)
    pd.DataFrame(parameter_rows).to_csv(fold_dir / "parameters.csv", index=False)
    mark_complete(fold_dir, [name + ".csv" for name in STROOP_FILES])


STROOP_FILES = ("participant_metrics", "condition_metrics", "window_predictions", "availability", "parameters")


def constants(mr, stroop, subjects):
    """Compute training-only constants with each evaluated participant excluded."""
    rows = []
    domains = {"mr": mr, "levels": stroop}
    for domain, windows in domains.items():
        for subject, test in windows[windows.subject.isin(subjects)].groupby("subject"):
            source_mr = domains["mr"].query("source_role == 'train' and subject != @subject")
            source = windows.query("source_role == 'train' and subject != @subject")
            baselines = {"source_mean": source_mr.corrected_rr.mean(),
                         "source_train_median": source_mr.corrected_rr.median()}
            if domain == "levels":
                baselines["stroop_train_median"] = source.corrected_rr.median()
            medians = source.groupby("condition").corrected_rr.median()
            for row in test.itertuples():
                names = dict(**baselines, condition_median=medians[row.condition])
                if row.condition == "M":
                    names["paced_6"] = 6
                common = {key: getattr(row, key) for key in KEYS}
                rows.extend(dict(**common, domain=domain, model=model, seed=-1, rr_pred=prediction,
                                 rr_true=row.corrected_rr, start_time=row.reference_start)
                            for model, prediction in names.items())
    return pd.DataFrame(rows)


def collect_stroop(run, folders):
    """Stream the multi-GB prediction and parameter CSVs one fold at a time."""
    root = run / "stroop"
    for name in STROOP_FILES:
        with (root / f"{name}.csv").open("wb") as output:
            for i, folder in enumerate(folders):
                with (folder / f"{name}.csv").open("rb") as source:
                    if i:
                        source.readline()
                    output.write(source.read())
    participants = pd.read_csv(root / "participant_metrics.csv")
    zero_shot = participants.query("calibration_seconds == 0")
    zero_shot.to_csv(root / "zero_shot.csv", index=False)
    calibration = participants.query("calibration_seconds > 0")
    calibration.to_csv(root / "calibration.csv", index=False)

    keys = ["model", "method", "calibration_scenario", "calibration_seconds"]
    participant_average = participants.groupby(keys + ["subject"], as_index=False)[
        ["MAE", "RMSE", "Pearson_r", "bias"]
    ].mean()
    bootstrap_intervals(
        participant_average, keys, samples=2000
    ).to_csv(root / "bootstrap_intervals.csv", index=False)

    paired = []
    nonzero = participant_average[participant_average.calibration_seconds > 0]
    controls = nonzero[nonzero.method == "frozen_control"]
    for method in sorted(set(nonzero.method) - {"frozen_control"}):
        adapted = nonzero[nonzero.method == method]
        joined = adapted.merge(
            controls,
            on=["model", "subject", "calibration_scenario", "calibration_seconds"],
            suffixes=("_adapted", "_frozen"),
        )
        for _, row in joined.iterrows():
            paired.append(
                {
                    "model": row.model,
                    "subject": row.subject,
                    "method": method,
                    "calibration_scenario": row.calibration_scenario,
                    "calibration_seconds": row.calibration_seconds,
                    "adapted_minus_frozen_MAE": row.MAE_adapted - row.MAE_frozen,
                    "adapted_minus_frozen_RMSE": row.RMSE_adapted - row.RMSE_frozen,
                }
            )
    pd.DataFrame(paired).to_csv(root / "paired_comparisons.csv", index=False)


def validate_predictions(frame, windows):
    if frame.duplicated(["model", "seed", *KEYS]).any():
        raise ValueError("Duplicate predictions")
    for (model, seed), group in frame.groupby(["model", "seed"]):
        expected = windows if model != "paced_6" else windows.loc[windows.condition.eq("M")]
        match = expected.merge(group, on=KEYS, how="outer", validate="one_to_one", indicator=True)
        if not (match._merge.eq("both").all()
                and np.allclose(match.corrected_rr, match.rr_true, rtol=0, atol=1e-5)
                and np.allclose(match.reference_start, match.start_time, rtol=0, atol=1e-6)):
            raise ValueError(f"Invalid prediction support for {model}, seed {seed}")
        if model not in {"roddiger_accel_dsp", "roddiger_gyro_dsp"} and not np.isfinite(group.rr_pred).all():
            raise ValueError(f"Non-finite {model} prediction")


def summarize_stroop(run, tasks):
    folders = [run / "stroop" / "folds" / m / f"seed_{s:03}" / p for m,s,p in tasks]
    if not all(completed(folder) for folder in folders):
        raise ValueError("Incomplete Stroop folds")
    collect_stroop(run, folders)
    availability = pd.read_csv(run / "stroop/availability.csv")
    keys = ["model", "seed", "subject", "method", "calibration_scenario", "calibration_seconds"]
    expected = {(*task, method, scenario, seconds) for task in tasks
                for method in CALIBRATION_METHODS for seconds, scenario in SCENARIOS}
    if availability.duplicated(keys).any() or not expected.issubset(
            availability[keys].itertuples(index=False, name=None)):
        raise ValueError("Incomplete calibration availability")
    zero, chronological = [], []
    columns = ["model", "seed", *KEYS, "start_time", "rr_true", "rr_pred"]
    for chunk in pd.read_csv(run / "stroop/window_predictions.csv", chunksize=100000):
        zero.append(chunk.loc[chunk.method.eq("none"), columns])
        chronological.append(chunk.loc[chunk.calibration_scenario.isin(CHRONOLOGICAL_SETTINGS)])
    fixed = pd.concat(chronological, ignore_index=True)
    fixed.to_csv(run / "chronological_calibration_predictions.csv", index=False)
    return pd.concat(zero, ignore_index=True).assign(domain="levels"), fixed, len(availability)


def chronological_summary(pred, fixed, models):
    controls = pred.loc[pred.domain.eq("levels") & ~pred.model.isin(models)].drop(columns="domain")
    summaries = []
    for scenario, group in fixed.groupby("calibration_scenario"):
        shared = group.loc[group.method.eq("frozen_control"), ["seed", *KEYS]].drop_duplicates()
        neural = shared.merge(controls.loc[controls.model.eq("target_imu_rr")], on=["seed", *KEYS],
                              validate="one_to_one")
        dsps = shared[KEYS].drop_duplicates().merge(controls.loc[controls.seed.eq(-1)], on=KEYS,
                                                   validate="one_to_many")
        chron = pd.concat([group.assign(model=group.model + "/" + group.method), neural, dsps], ignore_index=True)
        _, summary = scoring_table(chron.assign(domain=scenario))
        summaries.append(summary)
    return pd.concat(summaries, ignore_index=True)


def rank_models(run, tasks):
    # Rank using the original in-memory fold metrics. Predictions exported to CSV
    # have fewer significant digits than those used for checkpoint evaluation.
    metrics = pd.concat([
        pd.read_csv(run / "mr/folds" / model / f"seed_{seed:03}" / subject / "metrics.csv")
        for model, seed, subject in tasks
    ], ignore_index=True)
    metrics.to_csv(run / "mr/subject_seed_metrics.csv", index=False)
    scores = ["MAE", "RMSE", "Pearson_r", "bias"]
    people = metrics.groupby(["model", "subject"], as_index=False)[scores].mean()
    leaderboard = people.groupby("model", as_index=False)[scores].mean()
    leaderboard["n_participants"] = people.groupby("model").subject.nunique().to_numpy()
    leaderboard = leaderboard.sort_values(
        ["MAE", "RMSE", "Pearson_r", "model"], ascending=[True, True, False, True]
    )
    leaderboard.insert(0, "rank", range(1, len(leaderboard) + 1))
    leaderboard.to_csv(run / "mr/leaderboard.csv", index=False)
    top_three = leaderboard.head(3).model.tolist()
    write_json(run / "mr/top_three.json", {"models": top_three, "neural_only": True})
    bootstrap_intervals(people, ["model"], samples=2000).to_csv(run / "mr/bootstrap_intervals.csv", index=False)


def summarize(args, mr, stroop, dsp):
    run = args.output
    parts = [dsp, constants(mr, stroop, args.subjects)]
    artifacts = ["benchmark_predictions.csv", "benchmark_summary.csv", "benchmark_participants.csv",
                 "run.json"]
    if args.dsp:
        artifacts.append("dsp_predictions.csv")
    availability_rows = 0
    if not args.dsp_only:
        tasks = list(product(args.models, args.seeds, args.subjects))
        checkpoints = []
        for domain, models, base in (("mr", args.models, "mr"),
                                    ("levels", ["imu_rr"] if args.control else [], "stroop/controls/imu_rr_loso")):
            for model, seed, subject in product(models, args.seeds, args.subjects):
                folder = run / base / "folds" / model / f"seed_{seed:03}" / subject
                if not completed(folder):
                    raise ValueError(f"Incomplete training fold in {folder}")
                rows = pd.read_csv(folder / "predictions.csv")
                if not (rows.model.eq(model) & rows.seed.eq(seed) & rows.subject.eq(subject)).all():
                    raise ValueError(f"Unexpected fold identity in {folder}")
                label = model if domain == "mr" else "target_imu_rr"
                parts.append(rows.assign(domain=domain, model=label))
                checkpoint = folder / "best_model.pt"
                checkpoints.append(dict(model=label, seed=seed, subject=subject,
                                        checkpoint=checkpoint.relative_to(run), sha256=sha256(checkpoint)))
        pd.DataFrame(checkpoints).to_csv(run / "checkpoints.csv", index=False)
        zero, fixed, availability_rows = summarize_stroop(run, tasks)
        parts.append(zero)
        artifacts += ["chronological_summary.csv", "chronological_calibration_predictions.csv",
                      "stroop/bootstrap_intervals.csv", "stroop/availability.csv", "checkpoints.csv",
                      "stroop/window_predictions.csv", "mr/leaderboard.csv", "mr/bootstrap_intervals.csv"]
    pred = pd.concat(parts, ignore_index=True)
    for domain, windows in (("mr", mr), ("levels", stroop)):
        validate_predictions(pred[pred.domain.eq(domain)], windows[windows.subject.isin(args.subjects)])
    pred.to_csv(run / "benchmark_predictions.csv", index=False)
    participants, summary = scoring_table(pred)
    participants.to_csv(run / "benchmark_participants.csv", index=False)
    summary.to_csv(run / "benchmark_summary.csv", index=False)
    if not args.dsp_only:
        chronology = chronological_summary(pred, fixed, args.models)
        if args.full:
            support = chronology.loc[(chronology.model == "imu_rr/frozen_control") &
                                     (chronology.evaluation == "pooled")].set_index("domain")
            for scenario, n, count in (("chronological_12_valid", 15, 1207), ("fixed_chronological", 9, 705)):
                row = support.loc[scenario]
                if (row.n_participants, row.windows) != (n, count):
                    raise ValueError(f"Unexpected chronological support for {scenario}")
        chronology.to_csv(run / "chronological_summary.csv", index=False)
        rank_models(run, tasks)
    record = {"complete": True, "full_campaign": args.full, "source_models": args.models,
              "calibration_methods": list(CALIBRATION_METHODS) if args.models else [],
              "calibration_availability_rows": availability_rows,
              "scored_artifacts": {f: sha256(run / f) for f in artifacts}}
    write_json(run / ("verified_campaign.json" if args.full else "completed_subset.json"), record)
