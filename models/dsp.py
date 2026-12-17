"""Four estimators on filtered IMU and two motion-screened estimators on raw IMU."""

import numpy as np
import pandas as pd
from scipy.fft import fft, fftfreq
from scipy.interpolate import CubicSpline
from scipy.ndimage import uniform_filter1d
from scipy.signal import convolve
from scipy.signal.windows import triang
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from utils.signal_processing import IMU_FS, butter_bandpass_filter, movingaverage

FS_RESAMPLE = 256


def do_pad_fft(signal, fs):
    # Preserve floor division and the original two-sided frequency resolution.
    n = max(len(signal), 2 * int(fs // 0.02))
    padded = np.pad(signal.squeeze(), (0, n - len(signal)))
    return fftfreq(n, 1 / fs)[:n // 2], 2.0 / n * np.abs(fft(padded)[:n // 2])


def filtered_estimate(data, fs=IMU_FS, *, roddiger=False):
    """Joint or sensor-specific PCA followed by a single dominant frequency."""
    if roddiger:
        data = movingaverage(data - movingaverage(data, 3), 2 * fs)
    duration = len(data) // fs
    spline = CubicSpline(np.linspace(0, duration, len(data)), data)
    x = spline(np.linspace(0, duration, int(len(data) * (FS_RESAMPLE / fs))))
    with np.errstate(invalid="ignore"):
        x = np.nan_to_num((x - x.mean(axis=0)) / x.std(axis=0), nan=0)
    x = np.clip(x, -2, 2)
    if roddiger:
        x = butter_bandpass_filter(x, 0.1, 0.5, FS_RESAMPLE, order=4)
        # The archived joint method convolves across the channel dimension too.
        weights = np.repeat(triang(2 * FS_RESAMPLE)[:, None], x.shape[1], axis=1)
        x = convolve(x, weights, mode="same") / sum(weights)
    else:
        x = movingaverage(x, int(FS_RESAMPLE * 60 / 45))
        x = butter_bandpass_filter(x, 3 / 60, 45 / 60, FS_RESAMPLE, order=4)
    component = PCA(n_components=1, random_state=0).fit_transform(x)
    freq, magnitude = do_pad_fft(StandardScaler().fit_transform(component), FS_RESAMPLE)
    return float(freq[magnitude.argmax()] * 60)


def _time_by_channel(window: np.ndarray) -> np.ndarray:
    """Return one ordered IMU window as ``[time, channels]``.

    The legacy DSP implementation operates on time-major arrays. Dataset
    windows are normally already time-major, but channel-first arrays are
    accepted for direct use with PyTorch-style datasets.
    """
    data = np.asarray(window, dtype=float)
    if data.ndim == 1:
        data = data[:, None]
    if data.ndim != 2:
        raise ValueError(f"Expected one IMU window with shape [time, channels], got {data.shape}.")
    if data.shape[0] < data.shape[1]:
        data = data.T
    if len(data) < 2:
        raise ValueError("An IMU window must contain at least two time samples.")
    if not np.isfinite(data).all():
        raise ValueError("An IMU window contains non-finite values.")
    return data


def _roddiger_times(data: np.ndarray, fs: float, timestamps):
    """Use acquisition timestamps when available, otherwise a regular clock."""
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError("Sampling frequency must be positive.")
    if timestamps is None:
        times = np.arange(len(data), dtype=float) / fs
    else:
        times = np.asarray(timestamps, dtype=float)
        if times.shape != (len(data),) or not np.isfinite(times).all():
            raise ValueError("Expected one finite acquisition timestamp per sample.")
        times = times - times[0]
    if np.any(np.diff(times) <= 0):
        raise ValueError("Acquisition timestamps must increase strictly.")
    # Use fixed 1/256-second spacing over the measured acquisition span.
    uniform_times = np.arange(int(np.floor(times[-1] * FS_RESAMPLE)) + 1) / FS_RESAMPLE
    return times, uniform_times


def roddiger_motion_fraction(window: np.ndarray, fs: float, *, timestamps=None) -> float:
    """Fraction of interpolated accelerometer scalar values with |a| > 10 m/s².

    The rejection decision is shared by both sensors. Inputs must be raw
    acceleration in m/s², with gravity retained, followed by gyroscope axes.
    The paper's 'all accelerometer data points' is interpreted as all three
    axes together, rather than vector norms or the worst individual axis.
    """
    data = _time_by_channel(window)
    if data.shape[1] != 6:
        raise ValueError("Expected six raw channels: acc_x/y/z, gyr_x/y/z.")
    times, uniform_times = _roddiger_times(data, fs, timestamps)
    acceleration = CubicSpline(times, data[:, :3])(uniform_times)
    return float(np.mean(np.abs(acceleration) > 10.0))


def _roddiger_preprocess(data: np.ndarray, fs: float, timestamps=None) -> np.ndarray:
    """Paper §3.2 steps 1–5 for one sensor, without changing axis amplitudes."""
    times, uniform_times = _roddiger_times(data, fs, timestamps)
    # The paper does not specify boundary handling. Reflecting samples keeps
    # constant gravity offsets from becoming artificial edge impulses.
    detrended = data - uniform_filter1d(data, 3, axis=0, mode="reflect")
    smoothed = uniform_filter1d(detrended, round(2 * fs), axis=0, mode="reflect")
    interpolated = CubicSpline(times, smoothed)(uniform_times)
    # ±2 SD clipping in native units; no axis or component standardization.
    limits = 2 * interpolated.std(axis=0)
    clipped = np.clip(interpolated, -limits, limits)
    filtered = butter_bandpass_filter(clipped, 0.1, 0.5, fs=FS_RESAMPLE, order=4)
    weights = triang(2 * FS_RESAMPLE)
    # A [time, 1] kernel smooths each axis independently.
    return convolve(filtered, weights[:, None], mode="same") / weights.sum()


def _roddiger_spectral_bpm(processed: np.ndarray) -> float:
    """Paper §3.2 steps 6–7: strongest FFT peak across all three PCs."""
    components = PCA(n_components=3, svd_solver="full").fit_transform(processed)
    peaks = []
    for component in components.T:
        frequencies, magnitudes = do_pad_fft(component, fs=FS_RESAMPLE)
        index = int(np.argmax(magnitudes))
        peaks.append((float(magnitudes[index]), float(frequencies[index])))
    # Whitening/standardizing PCs would change the spectral magnitude ranking.
    return max(peaks, key=lambda peak: peak[0])[1] * 60.0


def dsp_predictions(data_dir, domain, windows, imu):
    raw_dir = data_dir / "raw" / domain
    raw = np.load(raw_dir / "imu.npy", mmap_mode="r")
    clock = np.load(raw_dir / "imu_time.npy", mmap_mode="r")
    columns = ["subject", "condition", "run_index", "window_index"]
    ids = pd.read_csv(raw_dir / "windows.csv").iloc[windows.raw_index]
    if not ids[columns].reset_index(drop=True).equals(windows[columns].reset_index(drop=True)):
        raise ValueError(f"Raw and filtered {domain} windows are misaligned")
    rows = []
    for w in windows.itertuples():
        x = imu[w.Index]
        original, times = raw[w.raw_index], clock[w.raw_index]
        motion = roddiger_motion_fraction(original, IMU_FS, timestamps=times)
        predictions = {
            "hernandez_dsp": filtered_estimate(x),
            "hernandez_accel_dsp": filtered_estimate(x[:, :3]),
            "hernandez_gyro_dsp": filtered_estimate(x[:, 3:]),
            "roddiger_legacy_dsp": filtered_estimate(x, roddiger=True),
        }
        for sensor, axes in (("accel", slice(0, 3)), ("gyro", slice(3, 6))):
            value = np.nan
            if motion < 0.03:
                filtered = _roddiger_preprocess(original[:, axes], IMU_FS, times)
                value = _roddiger_spectral_bpm(filtered)
            predictions[f"roddiger_{sensor}_dsp"] = value
        for model, value in predictions.items():
            rows.append(dict(subject=w.subject, condition=w.condition, run_index=w.run_index,
                             window_index=w.window_index, domain="levels" if domain == "stroop" else domain,
                             model=model, seed=-1, rr_true=w.corrected_rr, start_time=w.reference_start,
                             rr_pred=value, raw_motion_fraction=motion))
    return pd.DataFrame(rows)
