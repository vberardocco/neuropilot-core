"""Spectral analysis: PSD (``compute_psd``) and band power (``compute_band_power``).

Research Use Only. Power spectral density is estimated with Welch's method;
band power is the integral of the PSD over each canonical EEG band. All numbers
are produced by real computation (never hard-coded or hallucinated), and the
estimation is deterministic given the same input and parameters.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import mne
import numpy as np
from scipy.integrate import simpson

from ._versions import library_versions
from .metadata import StepMetadata

#: Canonical EEG frequency bands (Hz). Contiguous from 0.5 to 45 Hz.
DEFAULT_BANDS: dict[str, tuple[float, float]] = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 45.0),
}


@dataclass
class PSDResult:
    """Power spectral density for each channel.

    ``psds`` has shape ``(n_channels, n_freqs)`` in V²/Hz; ``freqs`` is in Hz.
    """

    psds: np.ndarray
    freqs: np.ndarray
    ch_names: list[str]
    unit: str = "V^2/Hz"


@dataclass
class BandPower:
    """Per-channel band power, absolute (V²) and relative (fraction of total).

    ``absolute`` and ``relative`` have shape ``(n_channels, n_bands)`` with
    columns ordered as ``band_names``.
    """

    bands: dict[str, tuple[float, float]]
    ch_names: list[str]
    band_names: list[str]
    absolute: np.ndarray
    relative: np.ndarray
    absolute_unit: str = "V^2"
    _index: dict[str, int] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        self._index = {name: i for i, name in enumerate(self.band_names)}

    def values(self, band: str, kind: str = "absolute") -> np.ndarray:
        """Return a 1-D array (one value per channel) for ``band``.

        ``kind`` is ``"absolute"`` or ``"relative"``.
        """
        if band not in self._index:
            raise KeyError(f"Unknown band '{band}'. Available: {self.band_names}")
        if kind not in ("absolute", "relative"):
            raise ValueError("kind must be 'absolute' or 'relative'")
        col = self._index[band]
        matrix = self.absolute if kind == "absolute" else self.relative
        return matrix[:, col]

    def as_records(self) -> list[dict[str, object]]:
        """Flatten to row-per-channel records (handy for CSV export)."""
        records: list[dict[str, object]] = []
        for i, ch in enumerate(self.ch_names):
            row: dict[str, object] = {"channel": ch}
            for band in self.band_names:
                col = self._index[band]
                row[f"{band}_abs"] = float(self.absolute[i, col])
                row[f"{band}_rel"] = float(self.relative[i, col])
            records.append(row)
        return records


def compute_psd(
    raw: mne.io.BaseRaw,
    *,
    method: str = "welch",
    fmin: float = 0.5,
    fmax: float = 45.0,
    n_fft: int | None = None,
    n_overlap: int | None = None,
    picks: str = "eeg",
    verbose: bool | str | None = False,
) -> tuple[PSDResult, StepMetadata]:
    """Estimate the power spectral density and return ``(PSDResult, metadata)``.

    Defaults to Welch's method. ``n_fft`` defaults to ``min(512, n_times)`` and
    ``n_overlap`` to ``n_fft // 2`` (50% overlap).
    """
    n_times = int(raw.n_times)
    resolved_n_fft = int(min(512, n_times)) if n_fft is None else int(n_fft)
    resolved_n_overlap = resolved_n_fft // 2 if n_overlap is None else int(n_overlap)

    if picks == "eeg":
        picks_idx = mne.pick_types(raw.info, eeg=True, exclude=[])
    else:
        picks_idx = mne.pick_types(raw.info, exclude=[])

    spectrum = raw.compute_psd(
        method=method,
        fmin=fmin,
        fmax=fmax,
        n_fft=resolved_n_fft,
        n_overlap=resolved_n_overlap,
        picks=picks_idx,
        verbose=verbose,
    )
    # exclude=() keeps bad channels too, so per-channel band power is complete and
    # the data rows stay aligned with ch_names. (get_data drops bads by default.)
    psds, freqs = spectrum.get_data(return_freqs=True, exclude=())
    ch_names = list(spectrum.ch_names)

    result = PSDResult(
        psds=np.asarray(psds), freqs=np.asarray(freqs), ch_names=ch_names
    )
    meta = StepMetadata(
        step="compute_psd",
        params={
            "method": method,
            "fmin": fmin,
            "fmax": fmax,
            "n_fft": resolved_n_fft,
            "n_overlap": resolved_n_overlap,
            "picks": picks,
        },
        library_versions=library_versions("mne", "numpy", "scipy"),
        citations=["welch", "mne", "scipy"],
        info={
            "n_channels": len(ch_names),
            "n_freqs": int(result.freqs.size),
            "freq_resolution_hz": (
                float(result.freqs[1] - result.freqs[0])
                if result.freqs.size > 1
                else None
            ),
            "unit": result.unit,
        },
    )
    return result, meta


@dataclass
class IndividualAlphaFrequency:
    """Individual alpha frequency: peak and centre-of-gravity within the alpha band."""

    peak_hz: float | None
    cog_hz: float | None
    band: tuple[float, float]
    ch_names: list[str]


def individual_alpha_frequency(
    source: mne.io.BaseRaw | PSDResult,
    *,
    band: tuple[float, float] = (7.0, 13.0),
    verbose: bool | str | None = False,
    **psd_kwargs: object,
) -> tuple[IndividualAlphaFrequency, StepMetadata]:
    """Estimate the individual alpha frequency from the channel-averaged PSD.

    Returns the peak frequency (argmax) and the centre of gravity within ``band``.
    """
    if isinstance(source, PSDResult):
        psd = source
        versions = library_versions("numpy", "scipy")
    else:
        psd, psd_meta = compute_psd(source, verbose=verbose, **psd_kwargs)  # type: ignore[arg-type]
        versions = psd_meta.library_versions

    mask = (psd.freqs >= band[0]) & (psd.freqs <= band[1])
    band_freqs = psd.freqs[mask]
    mean_psd = psd.psds.mean(axis=0)[mask]
    if band_freqs.size == 0 or mean_psd.sum() <= 0:
        peak: float | None = None
        cog: float | None = None
    else:
        peak = float(band_freqs[int(np.argmax(mean_psd))])
        cog = float((band_freqs * mean_psd).sum() / mean_psd.sum())

    result = IndividualAlphaFrequency(
        peak_hz=peak,
        cog_hz=cog,
        band=(float(band[0]), float(band[1])),
        ch_names=list(psd.ch_names),
    )
    meta = StepMetadata(
        step="individual_alpha_frequency",
        params={"band": [float(band[0]), float(band[1])]},
        library_versions=versions,
        citations=["iaf", "welch", "mne"],
        info={"peak_hz": peak, "cog_hz": cog},
    )
    return result, meta


def _integrate_band(
    psds: np.ndarray, freqs: np.ndarray, fmin: float, fmax: float
) -> np.ndarray:
    """Integrate PSD over [fmin, fmax] per channel (Simpson's rule). Shape (n_ch,)."""
    mask = (freqs >= fmin) & (freqs <= fmax)
    if mask.sum() < 2:
        return np.zeros(psds.shape[0])
    return simpson(psds[:, mask], x=freqs[mask], axis=1)


def compute_band_power(
    source: mne.io.BaseRaw | PSDResult,
    *,
    bands: dict[str, tuple[float, float]] | None = None,
    verbose: bool | str | None = False,
    **psd_kwargs: object,
) -> tuple[BandPower, StepMetadata]:
    """Compute per-channel absolute and relative band power.

    ``source`` may be a ``Raw`` (a PSD is computed first, forwarding
    ``psd_kwargs``) or a precomputed :class:`PSDResult`. Relative power is each
    band's absolute power divided by the per-channel sum across the bands.
    """
    bands = dict(DEFAULT_BANDS if bands is None else bands)

    if isinstance(source, PSDResult):
        psd = source
        psd_versions = library_versions("numpy", "scipy")
        psd_params: dict[str, object] = {"source": "precomputed PSDResult"}
    else:
        psd, psd_meta = compute_psd(source, verbose=verbose, **psd_kwargs)  # type: ignore[arg-type]
        psd_versions = psd_meta.library_versions
        psd_params = psd_meta.params

    band_names = list(bands)
    n_ch = len(psd.ch_names)
    absolute = np.zeros((n_ch, len(band_names)))
    for j, name in enumerate(band_names):
        fmin, fmax = bands[name]
        absolute[:, j] = _integrate_band(psd.psds, psd.freqs, fmin, fmax)

    total = absolute.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        relative = np.where(total > 0, absolute / total, 0.0)

    result = BandPower(
        bands=bands,
        ch_names=list(psd.ch_names),
        band_names=band_names,
        absolute=absolute,
        relative=relative,
    )
    meta = StepMetadata(
        step="compute_band_power",
        params={
            "bands": {k: list(v) for k, v in bands.items()},
            "psd": psd_params,
            "relative_definition": "band / sum(bands) per channel",
        },
        library_versions=psd_versions,
        citations=["welch", "mne", "scipy"],
        info={
            "n_channels": n_ch,
            "band_names": band_names,
            "absolute_unit": result.absolute_unit,
        },
    )
    return result, meta
