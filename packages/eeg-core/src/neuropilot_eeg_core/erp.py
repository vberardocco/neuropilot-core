"""Event-related / task EEG: events, epoching, baseline, ERP, time-frequency.

Research Use Only. Covers the second major study family (after resting-state):
epoching from events (or fixed-length resting-state windows), baseline correction,
ERP averaging + component windows, and Morlet time-frequency power. Each function
returns ``(result, metadata)`` and feeds the reproducible Methods paragraph.
"""

from __future__ import annotations

from typing import Any

import mne
import numpy as np

from ._versions import library_versions
from .metadata import StepMetadata


def find_events(
    raw: mne.io.BaseRaw, *, verbose: bool | str | None = False
) -> tuple[np.ndarray, dict[str, int], StepMetadata]:
    """Extract events from the recording's annotations. Returns (events, id, meta)."""
    try:
        events, event_id = mne.events_from_annotations(raw, verbose=verbose)
    except Exception as exc:  # noqa: BLE001 - clearer message for the no-events case
        raise ValueError(
            "No annotations/events found in the recording; pass events explicitly."
        ) from exc
    if len(events) == 0:
        raise ValueError("No events found in the recording's annotations.")
    meta = StepMetadata(
        step="find_events",
        params={},
        library_versions=library_versions("mne", "numpy"),
        citations=["mne"],
        info={
            "n_events": int(len(events)),
            "event_id": {k: int(v) for k, v in event_id.items()},
        },
    )
    return events, event_id, meta


def make_epochs(
    raw: mne.io.BaseRaw,
    *,
    events: np.ndarray | None = None,
    event_id: dict[str, int] | None = None,
    tmin: float = -0.2,
    tmax: float = 0.8,
    baseline: tuple[float | None, float | None] | None = (None, 0.0),
    picks: str = "eeg",
    reject_by_annotation: bool = False,
    verbose: bool | str | None = False,
) -> tuple[mne.Epochs, StepMetadata]:
    """Epoch around events with baseline correction. Returns ``(epochs, metadata)``.

    If ``events`` is omitted, events are taken from the recording's annotations.
    """
    if events is None:
        events, derived, _ = find_events(raw, verbose=verbose)
        if event_id is None:
            event_id = derived

    epochs = mne.Epochs(
        raw,
        events,
        event_id=event_id,
        tmin=tmin,
        tmax=tmax,
        baseline=baseline,
        picks=picks,
        preload=True,
        reject_by_annotation=reject_by_annotation,
        verbose=verbose,
    )
    meta = StepMetadata(
        step="make_epochs",
        params={
            "tmin": tmin,
            "tmax": tmax,
            "baseline": list(baseline) if baseline else None,
            "event_id": {k: int(v) for k, v in (event_id or {}).items()},
        },
        library_versions=library_versions("mne", "numpy"),
        citations=["mne"],
        info={
            "n_epochs": int(len(epochs)),
            "n_events": int(len(events)),
            "n_dropped": int(len(events) - len(epochs)),
        },
    )
    return epochs, meta


def make_fixed_length_epochs(
    raw: mne.io.BaseRaw,
    *,
    duration: float = 2.0,
    overlap: float = 0.0,
    verbose: bool | str | None = False,
) -> tuple[mne.Epochs, StepMetadata]:
    """Segment continuous (resting-state) data into fixed-length epochs."""
    epochs = mne.make_fixed_length_epochs(
        raw, duration=duration, overlap=overlap, preload=True, verbose=verbose
    )
    meta = StepMetadata(
        step="make_fixed_length_epochs",
        params={"duration": duration, "overlap": overlap},
        library_versions=library_versions("mne", "numpy"),
        citations=["mne"],
        info={"n_epochs": int(len(epochs)), "duration_s": duration},
    )
    return epochs, meta


def average_epochs(
    epochs: mne.Epochs, *, condition: str | None = None
) -> tuple[mne.Evoked, StepMetadata]:
    """Average epochs into an evoked response (ERP). Returns ``(evoked, metadata)``."""
    selected = epochs[condition] if condition else epochs
    evoked = selected.average()
    meta = StepMetadata(
        step="average_epochs",
        params={"condition": condition},
        library_versions=library_versions("mne", "numpy"),
        citations=["mne"],
        info={
            "n_averaged": int(evoked.nave),
            "n_channels": len(evoked.ch_names),
            "tmin_s": float(evoked.times[0]),
            "tmax_s": float(evoked.times[-1]),
        },
    )
    return evoked, meta


def erp_window_mean(
    evoked: mne.Evoked, *, tmin: float, tmax: float
) -> tuple[dict[str, Any], StepMetadata]:
    """Mean amplitude per channel in [tmin, tmax] s, plus the peak channel (µV)."""
    cropped = evoked.copy().crop(tmin, tmax)
    mean_uv = cropped.data.mean(axis=1) * 1e6  # V -> µV
    per_channel = {ch: float(v) for ch, v in zip(evoked.ch_names, mean_uv, strict=True)}
    peak_idx = int(np.argmax(np.abs(mean_uv)))
    result = {
        "window_s": [float(tmin), float(tmax)],
        "mean_amplitude_uv": per_channel,
        "peak_channel": evoked.ch_names[peak_idx],
        "peak_amplitude_uv": float(mean_uv[peak_idx]),
    }
    meta = StepMetadata(
        step="erp_window_mean",
        params={"tmin": tmin, "tmax": tmax},
        library_versions=library_versions("mne", "numpy"),
        citations=["mne"],
        info={
            "peak_channel": result["peak_channel"],
            "peak_amplitude_uv": result["peak_amplitude_uv"],
        },
    )
    return result, meta


def time_frequency_morlet(
    epochs: mne.Epochs,
    *,
    freqs: np.ndarray | None = None,
    n_cycles: np.ndarray | float | None = None,
    decim: int = 2,
    verbose: bool | str | None = False,
) -> tuple[Any, StepMetadata]:
    """Average Morlet time-frequency power across epochs. Returns ``(tfr, metadata)``."""
    if freqs is None:
        freqs = np.arange(4.0, 40.0, 2.0)
    freqs = np.asarray(freqs, dtype=float)
    if n_cycles is None:
        n_cycles = freqs / 2.0

    power = epochs.compute_tfr(
        method="morlet",
        freqs=freqs,
        n_cycles=n_cycles,
        average=True,
        return_itc=False,
        decim=decim,
        verbose=verbose,
    )
    meta = StepMetadata(
        step="time_frequency_morlet",
        params={
            "fmin": float(freqs[0]),
            "fmax": float(freqs[-1]),
            "n_freqs": int(freqs.size),
            "decim": decim,
        },
        library_versions=library_versions("mne", "numpy", "scipy"),
        citations=["morlet", "mne"],
        info={"n_freqs": int(freqs.size), "n_times": int(power.times.size)},
    )
    return power, meta
