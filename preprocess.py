"""Rebuild the shared filtered IMU inputs from windowed accelerometer and gyroscope data."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from utils.signal_processing import IMU_FS, butter_bandpass_filter, movingaverage


def filter_imu(window):
    # Match the original column-wise reduction order before the causal filter.
    scaled = StandardScaler().fit_transform(np.asfortranarray(window))
    filtered = butter_bandpass_filter(scaled, 3 / 60, 70 / 60, IMU_FS, order=2)
    return movingaverage(filtered, 8)


def preprocess(source, output):
    windows = pd.read_csv(source / "windows.csv")
    imu = np.load(source / "imu.npy", mmap_mode="r")
    if imu.shape != (len(windows), 2400, 6):
        raise ValueError(f"Expected [windows, 2400, 6] in {source}, got {imu.shape}")
    valid = windows.index[windows.reference_status == "valid"]
    output.mkdir(parents=True, exist_ok=True)
    # Keep float64 for the four filtered-input DSP methods. Neural batches use float32.
    np.save(output / "imu.npy", np.stack([filter_imu(imu[i]) for i in valid]))
    print(f"{output}: {len(valid)} filtered IMU windows")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/raw"))
    parser.add_argument("--output", type=Path, default=Path("data/processed"))
    args = parser.parse_args()
    for domain in ("mr", "stroop"):
        preprocess(args.input / domain, args.output / domain)
