"""Pulse arrival time on aligned 500 Hz ECG and PPG arrays."""

from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, find_peaks, sosfiltfilt

FS = 500
BLOCK = 10 * FS
MINUTE = 6 * BLOCK
ECG_FILTER = butter(3, [5, 25], fs=FS, btype="bandpass", output="sos")
PPG_FILTER = butter(3, [0.5, 8], fs=FS, btype="bandpass", output="sos")


@dataclass(frozen=True)
class Calibration:
    start_seconds: float | None
    usable_blocks: int
    center_ms: float | None


def _r_peaks(ecg):
    filtered = sosfiltfilt(ECG_FILTER, np.asarray(ecg, dtype=float))
    high, low = np.quantile(filtered, [0.99, 0.01])
    signed = filtered if high > -low else -filtered
    threshold = max(0.05, np.quantile(signed, 0.98) * 0.45)
    return find_peaks(signed, distance=150, prominence=threshold)[0]


def _optical(ppg, screen):
    filtered = sosfiltfilt(PPG_FILTER, np.asarray(ppg, dtype=float))
    low, high = np.quantile(filtered, [0.05, 0.95])
    span = high - low
    if span <= 0 or (screen and span < 0.1):
        return None
    optical = (filtered - np.median(filtered)) / span
    if screen:
        peaks = find_peaks(optical, distance=150, prominence=0.22)[0]
        lengths = np.diff(peaks)
        if np.count_nonzero((lengths >= 165) & (lengths <= 775)) < 6:
            return None
    return optical


def _block_delay(ecg, ppg):
    optical = _optical(ppg, screen=True)
    if optical is None:
        return None
    peaks = _r_peaks(ecg)
    if not 9 <= len(peaks) <= 24:
        return None
    rr = np.diff(peaks) / FS
    if rr.min() < 0.33 or rr.max() > 1.55 or rr.std() / rr.mean() > 0.13:
        return None
    slope = np.gradient(optical)
    candidates = []
    for left, right in zip(peaks[:-1], peaks[1:]):
        offset = int(np.argmax(slope[left:right]))
        if 2 < offset < right - left - 3 and slope[left + offset] > 0.001:
            candidates.append(2 * offset)
    if len(candidates) < 6:
        return None
    delays = np.asarray(candidates)
    median = np.median(delays)
    if np.median(np.abs(delays - median)) <= 20:
        return float(median)
    return None


def calibrate(ecg, ppg, *, signal_anchor=False, minimum_blocks=1):
    """Estimate a center from one 60 s segment of aligned native-amplitude input.

    The array origin is the record origin. Missing samples are NaNs.
    With signal_anchor, the first two finite and varying channels start the
    calibration on the shared 10 s grid.
    """
    ecg, ppg = np.asarray(ecg), np.asarray(ppg)
    if ecg.ndim != 1 or ecg.shape != ppg.shape:
        raise ValueError("ECG and PPG must be aligned, equal-length vectors")
    if not 1 <= minimum_blocks <= 6:
        raise ValueError("minimum_blocks must be between 1 and 6")
    start = 0
    if signal_anchor:
        start = None
        for candidate in range(0, len(ecg) - BLOCK + 1, BLOCK):
            a = ecg[candidate:candidate + BLOCK]
            b = ppg[candidate:candidate + BLOCK]
            if np.isfinite(a).all() and np.isfinite(b).all() and np.ptp(a) > 0 and np.ptp(b) > 0:
                start = candidate
                break
        if start is None:
            return Calibration(None, 0, None)
    delays = []
    for left in range(start, start + MINUTE, BLOCK):
        a = ecg[left:left + BLOCK]
        b = ppg[left:left + BLOCK]
        if len(a) != BLOCK or not (np.isfinite(a).all() and np.isfinite(b).all()):
            continue
        value = _block_delay(a, b)
        if value is not None:
            delays.append(value)
    center = float(10 * np.rint(np.median(delays) / 10)) if len(delays) >= minimum_blocks else None
    return Calibration(start / FS, len(delays), center)


def measure_window(ecg, ppg, center_ms):
    """Return median R-to-upstroke delay in milliseconds or None after screening."""
    ecg, ppg = np.asarray(ecg), np.asarray(ppg)
    if ecg.shape != (BLOCK,) or ppg.shape != (BLOCK,):
        raise ValueError("Each evaluation input must contain 5000 samples")
    if center_ms is None or not (np.isfinite(ecg).all() and np.isfinite(ppg).all()):
        return None
    peaks = _r_peaks(ecg)
    optical = _optical(ppg, screen=False)
    if len(peaks) < 6 or optical is None:
        return None
    center = int(center_ms) // 2
    half_width = int(min(100, 0.42 * np.median(np.diff(peaks))))
    slope = np.gradient(optical)
    threshold = 0.45 * np.quantile(slope, 0.975)
    landmarks = []
    for peak in peaks:
        left, right = peak + center - half_width, peak + center + half_width
        if left < 0 or right > len(optical):
            continue
        upstroke = left + int(np.argmax(slope[left:right]))
        if upstroke <= left + 2 or upstroke >= right - 3 or slope[upstroke] < threshold or upstroke < 80:
            continue
        base = optical[upstroke - 80:upstroke].min()
        foot = upstroke - (optical[upstroke] - base) / slope[upstroke]
        landmarks.append([2 * (upstroke - peak), 2 * (foot - peak)])
    if len(landmarks) < 6:
        return None
    landmarks = np.asarray(landmarks)
    median = np.median(landmarks, axis=0)
    if np.median(np.abs(landmarks - median), axis=0).max() <= 20:
        return float(median[0])
    return None


def compare(delay_a_ms, delay_b_ms):
    """Return +1 for higher pressure in B, -1 for A, 0 for a tie, or None."""
    if delay_a_ms is None or delay_b_ms is None:
        return None
    return int(np.sign(delay_a_ms - delay_b_ms))

