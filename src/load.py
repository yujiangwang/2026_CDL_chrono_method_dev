"""
Loader for labfront Garmin parquet files → clean HR time series.

Primary output is a z-scored 1-D numpy array at a fixed grid (default 5-min)
plus a boolean NaN mask (True = originally missing) for future masked-CDL use.

Usage
-----
from src.load import load_hr

signal, mask, time_idx = load_hr("Data/seed/collate_labfront/S040.parquet")

# Slice to one week
signal, mask, time_idx = load_hr(..., start="2025-06-09", end="2025-06-16")

# Keep raw (no z-score), coarser grid
signal, mask, time_idx = load_hr(..., freq="15min", zscore=False)
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd


# Physiological artefact threshold: HR below this is treated as off-wrist / sensor
# dropout. 0 bpm always artefact; <30 bpm extremely rare in healthy adults awake.
_HR_MIN_BPM = 30


def load_hr(
    path: str | Path,
    freq: str = "5min",
    start: str | None = None,
    end: str | None = None,
    zscore: bool = True,
    interpolate_max_gap_bins: int = 6,
) -> tuple[np.ndarray, np.ndarray, pd.DatetimeIndex]:
    """Load and clean heart rate from a labfront long-format parquet.

    Parameters
    ----------
    path
        Path to a labfront parquet file (e.g. ``Data/seed/collate_labfront/S040.parquet``).
    freq
        Resample frequency string (pandas offset alias). Default ``"5min"``.
    start, end
        Optional UTC date/datetime strings for time-slicing before resampling.
        E.g. ``start="2025-06-09"`` or ``start="2025-06-09T00:00:00+00:00"``.
    zscore
        If True, z-score the output signal (zero mean, unit variance) using the
        mean and std of *non-missing* samples. alphaCSC expects a normalised signal.
    interpolate_max_gap_bins
        Linearly interpolate gaps up to this many consecutive NaN bins long.
        Gaps longer than this stay NaN (and are tracked in the mask).
        At 5-min resolution, 6 bins = 30 min — covers typical short wear gaps.
        Set to 0 to skip interpolation entirely.

    Returns
    -------
    signal : np.ndarray, shape (T,)
        Clean HR values on a regular ``freq`` grid. NaN-filled bins that exceed
        ``interpolate_max_gap_bins`` remain as NaN; everything else is imputed.
    mask : np.ndarray[bool], shape (T,)
        ``True`` where the *original* resampled bin was missing (NaN before any
        interpolation). Keep this for masked-CDL work in Stage 2.
    time_idx : pd.DatetimeIndex
        UTC timestamps corresponding to each sample.

    Notes
    -----
    - Artefact filter: drops HR < 30 bpm before resampling (off-wrist dropout).
    - Resampling: mean of all valid samples in each bin (may leave NaN for empty bins).
    - The returned signal contains NaN only where gaps exceed the imputation limit.
      alphaCSC requires a fully dense array; for Stage 1 passes the signal through
      a final linear interpolation over *all* remaining NaN (with a warning) so the
      caller can proceed immediately. The mask preserves the original gap locations.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_parquet(path, columns=["isoDate", "metric", "beatsPerMinute"])

    hr = df[df["metric"] == "garmin-device-heart-rate"].copy()
    if hr.empty:
        raise ValueError(f"No 'garmin-device-heart-rate' rows found in {path.name}")

    # Parse timestamps to UTC. isoDate strings carry tz offset (e.g. +01:00 or Z).
    hr["t"] = pd.to_datetime(hr["isoDate"], utc=True, format="ISO8601")

    # Artefact removal: off-wrist / sensor dropout produces 0 bpm or near-zero.
    n_before = len(hr)
    hr = hr[hr["beatsPerMinute"] >= _HR_MIN_BPM]
    n_dropped = n_before - len(hr)
    if n_dropped > 0:
        frac = n_dropped / n_before
        warnings.warn(
            f"{path.name}: dropped {n_dropped} HR rows with BPM < {_HR_MIN_BPM} "
            f"({frac:.1%} of HR rows)",
            stacklevel=2,
        )

    hr = hr.set_index("t").sort_index()

    # Optional time-slice
    if start is not None:
        hr = hr[pd.Timestamp(start, tz="UTC"):]
    if end is not None:
        hr = hr[: pd.Timestamp(end, tz="UTC")]

    if hr.empty:
        raise ValueError("No HR data in the requested time window.")

    # Resample to regular grid
    series: pd.Series = hr["beatsPerMinute"].resample(freq).mean()
    time_idx: pd.DatetimeIndex = series.index

    # Record original missing mask before any imputation
    mask: np.ndarray = series.isna().to_numpy()

    # Short-gap interpolation (linear)
    if interpolate_max_gap_bins > 0:
        series = series.interpolate(method="linear", limit=interpolate_max_gap_bins)

    # Warn + fill any remaining long gaps (alphaCSC needs dense input for Stage 1)
    remaining_nan = series.isna().sum()
    if remaining_nan > 0:
        long_gap_frac = remaining_nan / len(series)
        warnings.warn(
            f"{path.name}: {remaining_nan} bins ({long_gap_frac:.1%}) still NaN after "
            f"short-gap interpolation (limit={interpolate_max_gap_bins} bins). "
            "Filling with linear interpolation across full gaps for Stage 1. "
            "Use the returned mask for masked-CDL in Stage 2.",
            stacklevel=2,
        )
        series = series.interpolate(method="linear", limit_direction="both")

    # Final fallback for leading/trailing NaN (edge of recording)
    series = series.ffill().bfill()

    signal: np.ndarray = series.to_numpy(dtype=np.float64)

    if zscore:
        # Use only originally-present samples for mean/std to avoid imputation bias
        valid = signal[~mask] if mask.any() else signal
        mu, sigma = valid.mean(), valid.std()
        if sigma < 1e-9:
            raise ValueError("HR signal has near-zero variance; check input data.")
        signal = (signal - mu) / sigma

    return signal, mask, time_idx
