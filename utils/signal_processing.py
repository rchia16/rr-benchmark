"""Filters shared between IMU preparation and the classical estimators."""

from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, sosfilt

IMU_FS = 120


def butter_bandpass_filter(data, lowcut, highcut, fs, order, axis=0):
    nyquist = fs / 2
    sos = butter(order, [lowcut / nyquist, highcut / nyquist], btype="band", output="sos")
    return sosfilt(sos, data, axis=axis)


def movingaverage(data, window_size):
    return uniform_filter1d(data, size=window_size, mode="constant", axis=0)
