"""Preprocessing (``preprocess``): filtering, notch, re-reference, bad channels.

Research Use Only. All parameters are explicit with documented, sensible
defaults. The input ``Raw`` is never mutated — a filtered copy is returned.
"""

from __future__ import annotations

import mne
import numpy as np

from ._versions import library_versions
from .metadata import StepMetadata

# MAD-to-sigma consistency constant (for a normal distribution).
_MAD_TO_SIGMA = 0.6744897501960817


def _detect_bad_channels(
    raw: mne.io.BaseRaw,
    picks: list[int],
    z_thresh: float,
) -> tuple[list[str], dict[str, float]]:
    """Flag channels whose log-variance is a robust-z outlier (flat *or* noisy).

    Transparent and deterministic: compute per-channel variance, take its log,
    then a median/MAD-based robust z-score. ``|z| > z_thresh`` → bad. This catches
    both dead/flat channels (very negative z) and noisy channels (very positive z).
    """
    data = raw.get_data(picks=picks)
    variance = data.var(axis=1)
    log_var = np.log(variance + np.finfo(float).tiny)
    median = np.median(log_var)
    mad = np.median(np.abs(log_var - median))
    if mad == 0:
        robust_z = np.zeros_like(log_var)
    else:
        robust_z = _MAD_TO_SIGMA * (log_var - median) / mad

    ch_names = [raw.ch_names[i] for i in picks]
    bads = [ch for ch, z in zip(ch_names, robust_z, strict=True) if abs(z) > z_thresh]
    scores = {ch: float(z) for ch, z in zip(ch_names, robust_z, strict=True)}
    return bads, scores


def preprocess(
    raw: mne.io.BaseRaw,
    *,
    l_freq: float | None = 1.0,
    h_freq: float | None = 40.0,
    notch_freqs: float | list[float] | None = None,
    reference: str | list[str] | None = "average",
    detect_bad_channels: bool = True,
    bad_channel_z_thresh: float = 5.0,
    verbose: bool | str | None = False,
) -> tuple[mne.io.BaseRaw, StepMetadata]:
    """Preprocess an EEG recording and return ``(raw_clean, metadata)``.

    Steps (in order): optional notch filter, band-pass filter, bad-channel
    detection, re-referencing. Operates on a copy.

    Parameters
    ----------
    l_freq, h_freq:
        Band-pass edges in Hz (``None`` to skip that edge). Defaults 1–40 Hz.
    notch_freqs:
        Line-noise frequency/frequencies to notch out, e.g. ``50`` (EU) or
        ``60`` (US). ``None`` (default) skips notch — set it for your mains.
    reference:
        EEG reference. ``"average"`` (default) re-references to the average of
        the good channels; a list of channel names uses those as reference;
        ``None`` leaves the reference unchanged.
    detect_bad_channels:
        Run the robust-variance bad-channel heuristic and store results in
        ``raw.info['bads']``.
    bad_channel_z_thresh:
        Robust-z threshold for flagging bad channels (higher = more permissive).
    """
    raw = raw.copy()
    if raw.preload is False:
        raw.load_data(verbose=verbose)

    # --- notch (line noise) ---
    notch_used: list[float] = []
    if notch_freqs is not None:
        notch_arr = np.atleast_1d(np.asarray(notch_freqs, dtype=float))
        nyquist = raw.info["sfreq"] / 2.0
        notch_arr = notch_arr[notch_arr < nyquist]
        if notch_arr.size:
            raw.notch_filter(freqs=notch_arr, picks="eeg", verbose=verbose)
            notch_used = [float(f) for f in notch_arr]

    # --- band-pass ---
    if l_freq is not None or h_freq is not None:
        raw.filter(l_freq=l_freq, h_freq=h_freq, picks="eeg", verbose=verbose)

    # --- bad-channel detection ---
    eeg_picks = mne.pick_types(raw.info, eeg=True, exclude=[])
    detected_bads: list[str] = []
    bad_scores: dict[str, float] = {}
    if detect_bad_channels and len(eeg_picks):
        detected_bads, bad_scores = _detect_bad_channels(
            raw, list(eeg_picks), bad_channel_z_thresh
        )
        # Merge with any pre-existing bads, preserving order without duplicates.
        merged = list(dict.fromkeys([*raw.info["bads"], *detected_bads]))
        raw.info["bads"] = merged

    # --- re-reference (average uses good channels; bads are excluded by MNE) ---
    reference_applied: str | list[str] | None = None
    if reference is not None:
        ref = "average" if reference == "average" else reference
        raw.set_eeg_reference(ref_channels=ref, projection=False, verbose=verbose)
        reference_applied = reference

    meta = StepMetadata(
        step="preprocess",
        params={
            "l_freq": l_freq,
            "h_freq": h_freq,
            "notch_freqs": notch_used or None,
            "reference": reference,
            "detect_bad_channels": detect_bad_channels,
            "bad_channel_z_thresh": bad_channel_z_thresh,
        },
        library_versions=library_versions("mne", "numpy", "scipy"),
        citations=["mne"],
        info={
            "filter_design": "FIR, zero-phase (MNE default)",
            "reference_applied": reference_applied,
            "notch_applied_hz": notch_used or None,
            "bad_channels": detected_bads,
            "n_bad_channels": len(detected_bads),
            "bad_channel_scores": {ch: bad_scores[ch] for ch in detected_bads},
        },
    )
    return raw, meta


def resample(
    raw: mne.io.BaseRaw,
    *,
    sfreq: float,
    npad: str | int = "auto",
    verbose: bool | str | None = False,
) -> tuple[mne.io.BaseRaw, StepMetadata]:
    """Resample to ``sfreq`` Hz and return ``(raw, metadata)`` (operates on a copy).

    Downsampling (e.g. to 250 Hz) is a near-universal first step that speeds up
    everything downstream; MNE applies an anti-aliasing filter automatically.
    """
    raw = raw.copy()
    if raw.preload is False:
        raw.load_data(verbose=verbose)
    original = float(raw.info["sfreq"])
    raw.resample(sfreq, npad=npad, verbose=verbose)
    meta = StepMetadata(
        step="resample",
        params={"sfreq": float(sfreq), "npad": npad},
        library_versions=library_versions("mne", "numpy", "scipy"),
        citations=["mne"],
        info={
            "original_sfreq_hz": original,
            "new_sfreq_hz": float(raw.info["sfreq"]),
            "n_times": int(raw.n_times),
        },
    )
    return raw, meta


def interpolate_bad_channels(
    raw: mne.io.BaseRaw,
    *,
    reset_bads: bool = True,
    mode: str = "accurate",
    verbose: bool | str | None = False,
) -> tuple[mne.io.BaseRaw, StepMetadata]:
    """Reconstruct channels in ``raw.info['bads']`` via spherical-spline interpolation.

    Requires a montage (sensor positions). No-op (recorded as such) if there are no
    bad channels or no montage.
    """
    raw = raw.copy()
    if raw.preload is False:
        raw.load_data(verbose=verbose)
    bads = list(raw.info["bads"])
    has_montage = raw.get_montage() is not None
    interpolated: list[str] = []
    if bads and has_montage:
        raw.interpolate_bads(reset_bads=reset_bads, mode=mode, verbose=verbose)
        interpolated = bads

    meta = StepMetadata(
        step="interpolate_bad_channels",
        params={"reset_bads": reset_bads, "mode": mode},
        library_versions=library_versions("mne", "numpy", "scipy"),
        citations=["mne", "interpolation"],
        info={
            "method": "spherical spline",
            "interpolated_channels": interpolated,
            "n_interpolated": len(interpolated),
            "skipped_reason": (
                None
                if interpolated
                else ("no bad channels" if not bads else "no montage")
            ),
        },
    )
    return raw, meta
