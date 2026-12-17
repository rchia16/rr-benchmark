"""Rebuild the chest reference on an 18 Hz grid relative to each IMU window start."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, sosfilt

FS = 18
GRID = np.arange(360) / FS
FFT_LENGTH = 1798
FILTER = butter(2, [4 / 60, 70 / 60], fs=FS, btype="bandpass", output="sos")
FREQUENCIES = np.fft.rfftfreq(FFT_LENGTH, 1 / FS)[:-1] * 60


def estimate(times, values):
    """Return eligibility, filtered chest waveform and dominant frequency in breaths/min."""
    left = np.searchsorted(times, 0, side="right") - 1
    right = np.searchsorted(times, GRID[-1], side="left")
    if left < 0 or right == len(times):
        return "unbracketed_grid", None, np.nan
    t, v = times[left:right + 1], values[left:right + 1]
    step = np.diff(t)
    if not np.isfinite(v).all() or (step <= 0).any() or step.max() > 3 / FS:
        return "irregular_or_missing_samples", None, np.nan
    samples = np.interp(GRID, t, v)
    if np.ptp(samples) < 1 or np.unique(v).size <= 2:
        return "near_constant_chest_waveform", None, np.nan
    scaled = (samples - samples.mean()) / samples.std()
    filtered = sosfilt(FILTER, uniform_filter1d(scaled, 16, mode="constant"))
    spectrum = np.abs(np.fft.rfft(filtered, n=FFT_LENGTH))[:-1]
    return "valid", filtered.astype(np.float32), np.float32(FREQUENCIES[spectrum.argmax()]).item()


def rebuild(source, output):
    windows = pd.read_csv(source / "windows.csv")
    with np.load(source / "pressure.npz") as archive:
        time, values, offsets = archive["time"], archive["values"], archive["offsets"]
    if len(offsets) != len(windows) + 1 or offsets[-1] != len(time) or len(time) != len(values):
        raise ValueError(f"Inconsistent pressure offsets in {source}")
    waves, rates = [], []
    for i, (start, end) in enumerate(zip(offsets, offsets[1:])):
        status, wave, rate = estimate(time[start:end], values[start:end])
        if status != windows.reference_status[i]:
            raise ValueError(f"Eligibility changed at {source} row {i}: {status}")
        if wave is not None:
            waves.append(wave)
            rates.append(rate)

    output.mkdir(parents=True, exist_ok=True)
    if "partition" in windows:
        # Retain original prefix identities even when a chest label was lost.
        windows.to_csv(output / "calibration_partitions.csv", index=False)
        windows = windows.drop(columns="partition")
    valid = windows[windows.reference_status == "valid"].copy()
    valid["raw_index"] = valid.index
    valid["corrected_rr"] = rates
    valid.to_csv(output / "windows.csv", index=False)
    np.save(output / "pressure.npy", np.stack(waves))
    print(f"{output}: {len(valid)} valid references out of {len(windows)} windows")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/raw"))
    parser.add_argument("--output", type=Path, default=Path("data/processed"))
    args = parser.parse_args()
    for domain in ("mr", "stroop"):
        rebuild(args.input / domain, args.output / domain)
