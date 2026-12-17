"""Reconstruct calibration sets before mapping onto timestamp-valid windows."""

from typing import Any, Sequence

import numpy as np
from .dataset import WindowMetadata

STROOP_SCENARIOS = ("L0", "L1", "L2", "L3", "all")
CHRONOLOGICAL_SETTINGS = ("fixed_chronological", "chronological_12_valid")


def assert_no_raw_overlap(
    metadata: Sequence[WindowMetadata], left: Sequence[int], right: Sequence[int]
) -> None:
    """Fail if protected splits share raw time samples within a recording run."""
    for left_index in left:
        a = metadata[int(left_index)]
        if a.start_time is None or a.end_time is None:
            raise ValueError("Overlap checks require window start and end timestamps.")
        for right_index in right:
            b = metadata[int(right_index)]
            if (a.subject, a.condition, a.run_index) != (b.subject, b.condition, b.run_index):
                continue
            if max(a.start_time, b.start_time) <= min(a.end_time, b.end_time):
                raise ValueError(
                    "Protected splits contain overlapping raw samples: "
                    f"{a.subject}/{a.condition}/run_{a.run_index}, windows "
                    f"{a.window_index} and {b.window_index}."
                )


def calibration_indices(
    metadata: Sequence[Any], scenario: str, seconds: int, stride_seconds: float, purge_windows: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str | None]:
    """Build independent per-run prefix/purge/scored sets."""
    if scenario not in STROOP_SCENARIOS:
        raise ValueError(f"Unknown calibration scenario {scenario!r}.")
    requested = int(np.ceil(float(seconds) / float(stride_seconds)))
    calibration, purge, scored = [], [], []
    start = 0
    while start < len(metadata):
        end = start + 1
        while end < len(metadata) and (
            metadata[end].subject,
            metadata[end].condition,
            metadata[end].run_index,
        ) == (
            metadata[start].subject,
            metadata[start].condition,
            metadata[start].run_index,
        ):
            end += 1
        condition = metadata[start].condition
        selected_run = scenario == "all" or condition == scenario
        indices = np.arange(start, end, dtype=np.int64)
        if selected_run:
            if len(indices) <= requested + int(purge_windows):
                return np.array([], dtype=np.int64), np.array([], dtype=np.int64), np.array([], dtype=np.int64), "insufficient_prefix_windows"
            calibration.extend(indices[:requested])
            purge.extend(indices[requested : requested + int(purge_windows)])
            scored.extend(indices[requested + int(purge_windows) :])
        else:
            scored.extend(indices)
        start = end
    if scenario != "all" and not calibration:
        return np.array([], dtype=np.int64), np.array([], dtype=np.int64), np.array([], dtype=np.int64), "condition_not_present"
    calibration_array = np.asarray(calibration, dtype=np.int64)
    scored_array = np.asarray(scored, dtype=np.int64)
    assert_no_raw_overlap(metadata, calibration_array, scored_array)
    return (
        calibration_array,
        np.asarray(purge, dtype=np.int64),
        scored_array,
        None,
    )


def identity(item):
    return item.condition, item.run_index, item.window_index


def mapped_split(original, chronological, current, scenario, seconds, stride, purge_count):
    indices = np.empty(0, dtype=int)
    lookup = {identity(window): i for i, window in enumerate(current)}
    if scenario == "fixed_chronological":
        roles = chronological.reindex([identity(w) for w in original])
        chosen, purge, scored = (np.flatnonzero(roles.eq(label)) for label in ("prefix", "purge", "scored"))
        error = None if len(chosen) == 12 and len(scored) else "fixed_chronology_unavailable"
    elif scenario == "chronological_12_valid":
        prefix = chronological.loc[chronological.eq("prefix")]
        if prefix.empty:
            return indices, indices, indices, "fixed_chronology_unavailable"
        first_condition, first_run, _ = prefix.index[0]
        run = [(i, w) for i, w in enumerate(original) if (w.condition, w.run_index) == (first_condition, first_run)]
        run = sorted(run, key=lambda pair: pair[1].start_time)
        eligible = [(i, w) for i, w in run if identity(w) in lookup]
        if len(eligible) < 12:
            return indices, indices, indices, "fewer_than_12_valid_chronological_labels"
        last = eligible[11][0]
        last_in_run = next(j for j, (i, _) in enumerate(run) if i == last)
        purge = np.asarray([i for i, _ in run[last_in_run + 1:last_in_run + 1 + purge_count]], dtype=int)
        if len(purge) != purge_count:
            return indices, indices, indices, "insufficient_chronological_purge"
        cutoff = max([original[last].end_time] + [original[i].end_time for i in purge])
        chosen = np.asarray([i for i, _ in eligible[:12]], dtype=int)
        scored = np.asarray([i for i, w in enumerate(original) if w.start_time > cutoff], dtype=int)
        error = None
    else:
        chosen, purge, scored, error = calibration_indices(original, scenario, seconds, stride, purge_count)
    if error:
        return indices, indices, indices, error
    if any(identity(original[i]) not in lookup for i in chosen):
        return indices, indices, indices, "missing_reference_in_original_prefix"

    def retained(old):
        return np.asarray([lookup[identity(original[i])] for i in old if identity(original[i]) in lookup], dtype=int)
    scored = retained(scored)
    if not len(scored):
        return indices, indices, indices, "no_timestamp_valid_scored_windows"
    return retained(chosen), retained(purge), scored, None
