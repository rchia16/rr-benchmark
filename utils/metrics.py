"""Participant-weighted scores and percentile bootstrap intervals."""

from typing import Sequence

import numpy as np
import pandas as pd


def metrics(target: Sequence[float], prediction: Sequence[float]) -> dict[str, float | int]:
    target_array = np.asarray(target, dtype=float).reshape(-1)
    prediction_array = np.asarray(prediction, dtype=float).reshape(-1)
    error = prediction_array - target_array
    correlation = (
        float(np.corrcoef(target_array, prediction_array)[0, 1])
        if len(target_array) > 1 and np.std(target_array) > 1e-8 and np.std(prediction_array) > 1e-8
        else float("nan")
    )
    return {
        "MAE": float(np.mean(np.abs(error))),
        "RMSE": float(np.sqrt(np.mean(error ** 2))),
        "Pearson_r": correlation,
        "bias": float(np.mean(error)),
        "n_windows": int(len(target_array)),
    }


def bootstrap_intervals(
    participant_rows: pd.DataFrame,
    group_columns: Sequence[str],
    *,
    samples: int,
    seed: int = 0,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for keys, group in participant_rows.groupby(list(group_columns), dropna=False, sort=True):
        key_values = keys if isinstance(keys, tuple) else (keys,)
        result = dict(zip(group_columns, key_values))
        for metric_name in ("MAE", "RMSE", "Pearson_r", "bias"):
            values = group[metric_name].to_numpy(dtype=float)
            finite = values[np.isfinite(values)]
            if not len(finite):
                result[f"{metric_name}_mean"] = np.nan
                result[f"{metric_name}_ci_low"] = np.nan
                result[f"{metric_name}_ci_high"] = np.nan
                continue
            indices = rng.integers(0, len(finite), size=(samples, len(finite)))
            estimates = finite[indices].mean(axis=1)
            result[f"{metric_name}_mean"] = float(np.mean(finite))
            result[f"{metric_name}_ci_low"] = float(np.percentile(estimates, 2.5))
            result[f"{metric_name}_ci_high"] = float(np.percentile(estimates, 97.5))
        result["n_participants"] = int(group["subject"].nunique())
        rows.append(result)
    return pd.DataFrame(rows)


def scoring_table(frame):
    usable = frame.loc[np.isfinite(frame.rr_pred)]
    pooled = usable.loc[usable.model.ne("paced_6")].assign(evaluation="pooled")
    long = pd.concat([pooled, usable.assign(evaluation=usable.condition)], ignore_index=True)
    keys = ["domain", "model", "evaluation"]
    rows = []
    for tags, group in long.groupby([*keys, "subject", "seed"]):
        tag = dict(zip([*keys, "subject", "seed"], tags))
        rows.append({**tag, **metrics(group.rr_true, group.rr_pred)})
    folds = pd.DataFrame(rows)
    people = folds.groupby([*keys, "subject"], as_index=False)[["MAE", "RMSE", "bias", "Pearson_r", "n_windows"]].mean()
    summary = bootstrap_intervals(people, keys, samples=2000)
    support = people.groupby(keys, as_index=False).agg(windows=("n_windows", "sum"), valid_r=("Pearson_r", "count"))
    return people, summary.merge(support, on=keys, validate="one_to_one")
