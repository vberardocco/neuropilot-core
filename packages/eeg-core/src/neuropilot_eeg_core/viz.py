"""Visualization (``plot_topomap``): publishable scalp topographies.

Research Use Only. Uses a non-interactive Matplotlib backend so figures render
headless (CI, servers) and export cleanly to PNG/SVG.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless; must be set before pyplot import

import matplotlib.pyplot as plt  # noqa: E402
import mne  # noqa: E402
import numpy as np  # noqa: E402

from ._versions import library_versions  # noqa: E402
from .metadata import StepMetadata  # noqa: E402
from .spectral import BandPower, PSDResult  # noqa: E402


def plot_topomap(
    band_power: BandPower,
    info: mne.Info,
    *,
    band: str = "alpha",
    kind: str = "relative",
    cmap: str = "RdBu_r",
    title: str | None = None,
    out_path: str | Path | None = None,
    exclude_bads: bool = True,
    show: bool = False,
    dpi: int = 150,
) -> tuple[plt.Figure, StepMetadata]:
    """Plot a scalp topomap of one band's power and return ``(figure, metadata)``.

    Parameters
    ----------
    band_power:
        Result of :func:`compute_band_power`.
    info:
        An MNE ``Info`` carrying sensor positions (i.e. a montage was set).
    band:
        Which band to plot (e.g. ``"alpha"``).
    kind:
        ``"absolute"`` (V²) or ``"relative"`` (fraction of total).
    out_path:
        If given, the figure is saved here. Format is inferred from the suffix
        (``.png`` or ``.svg``).

    Raises
    ------
    ValueError:
        If no channels with positions are shared between ``band_power`` and
        ``info``.
    """
    values_all = band_power.values(band, kind=kind)
    value_by_ch = dict(zip(band_power.ch_names, values_all, strict=True))

    # Channels in `info` that are EEG, carry a position, and have a band value.
    eeg_picks = mne.pick_types(info, eeg=True, exclude=[])
    montage = info.get_montage()
    positions = montage.get_positions()["ch_pos"] if montage is not None else {}

    bads = set(info["bads"]) if exclude_bads else set()
    keep: list[int] = []
    for idx in eeg_picks:
        ch = info["ch_names"][idx]
        if ch in bads:
            continue
        pos = positions.get(ch)
        has_pos = pos is not None and not bool(np.isnan(np.asarray(pos)).any())
        if has_pos and ch in value_by_ch:
            keep.append(idx)

    if not keep:
        raise ValueError(
            "No channels with positions in common between the band power and the "
            "montage. Did you set a montage in load_recording()?"
        )

    sub_info = mne.pick_info(info, keep)
    values = np.array([value_by_ch[info["ch_names"][i]] for i in keep])

    fig, ax = plt.subplots(figsize=(4.5, 4.0), dpi=dpi)
    im, _ = mne.viz.plot_topomap(
        values, sub_info, axes=ax, cmap=cmap, show=False, contours=6
    )
    unit = band_power.absolute_unit if kind == "absolute" else "fraction"
    cbar = fig.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label(f"{band} power ({unit})")
    fmin, fmax = band_power.bands[band]
    ax.set_title(title or f"{band.capitalize()} ({fmin:g}-{fmax:g} Hz), {kind}")
    fig.tight_layout()

    saved_to: str | None = None
    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, bbox_inches="tight")
        saved_to = str(out_path)

    if show:  # pragma: no cover - interactive only
        plt.show()

    meta = StepMetadata(
        step="plot_topomap",
        params={
            "band": band,
            "kind": kind,
            "cmap": cmap,
            "dpi": dpi,
            "exclude_bads": exclude_bads,
        },
        library_versions=library_versions("mne", "matplotlib", "numpy"),
        citations=["mne"],
        info={
            "band_hz": [float(fmin), float(fmax)],
            "n_channels_plotted": len(keep),
            "value_min": float(values.min()),
            "value_max": float(values.max()),
            "saved_to": saved_to,
        },
    )
    return fig, meta


def plot_psd(
    psd: PSDResult,
    *,
    dB: bool = True,
    out_path: str | Path | None = None,
    title: str | None = None,
    show: bool = False,
    dpi: int = 150,
) -> tuple[plt.Figure, StepMetadata]:
    """Plot the power spectral density (per-channel + mean) and return ``(fig, meta)``."""
    freqs = psd.freqs
    data = psd.psds
    if dB:
        data = 10.0 * np.log10(data + np.finfo(float).tiny)
        ylabel = "PSD (dB; 10·log10 V²/Hz)"
    else:
        ylabel = "PSD (V²/Hz)"

    fig, ax = plt.subplots(figsize=(5.5, 3.6), dpi=dpi)
    for row in data:
        ax.plot(freqs, row, color="#9fb0c0", linewidth=0.4, alpha=0.4)
    ax.plot(freqs, data.mean(axis=0), color="#5aa9ff", linewidth=1.8, label="mean")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel(ylabel)
    ax.set_title(title or "Power spectral density")
    ax.set_xlim(float(freqs[0]), float(freqs[-1]))
    ax.legend(loc="upper right", fontsize=8, frameon=False)
    fig.tight_layout()

    saved_to: str | None = None
    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, bbox_inches="tight")
        saved_to = str(out_path)
    if show:  # pragma: no cover - interactive only
        plt.show()

    meta = StepMetadata(
        step="plot_psd",
        params={"dB": dB, "dpi": dpi},
        library_versions=library_versions("mne", "matplotlib", "numpy"),
        citations=["welch", "mne"],
        info={
            "n_channels": len(psd.ch_names),
            "fmin_hz": float(freqs[0]),
            "fmax_hz": float(freqs[-1]),
            "saved_to": saved_to,
        },
    )
    return fig, meta


def _save_fig(fig: plt.Figure, out_path: str | Path | None) -> str | None:
    if out_path is None:
        return None
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    return str(out_path)


def plot_erp(
    evoked: mne.Evoked,
    *,
    spatial_colors: bool = True,
    out_path: str | Path | None = None,
    show: bool = False,
    dpi: int = 150,
) -> tuple[plt.Figure, StepMetadata]:
    """Plot the evoked response (ERP) and return ``(figure, metadata)``."""
    fig = evoked.plot(spatial_colors=spatial_colors, show=False)
    fig.set_dpi(dpi)
    saved_to = _save_fig(fig, out_path)
    if show:  # pragma: no cover - interactive only
        plt.show()
    meta = StepMetadata(
        step="plot_erp",
        params={"spatial_colors": spatial_colors, "dpi": dpi},
        library_versions=library_versions("mne", "matplotlib"),
        citations=["mne"],
        info={"n_averaged": int(evoked.nave), "saved_to": saved_to},
    )
    return fig, meta


def plot_tfr(
    tfr: object,
    *,
    combine: str = "mean",
    out_path: str | Path | None = None,
    show: bool = False,
    dpi: int = 150,
) -> tuple[plt.Figure, StepMetadata]:
    """Plot a time-frequency heatmap (channels combined) and return ``(figure, meta)``."""
    figs = tfr.plot(combine=combine, show=False)  # type: ignore[attr-defined]
    fig = figs[0] if isinstance(figs, list) else figs
    fig.set_dpi(dpi)
    saved_to = _save_fig(fig, out_path)
    if show:  # pragma: no cover - interactive only
        plt.show()
    meta = StepMetadata(
        step="plot_tfr",
        params={"combine": combine, "dpi": dpi},
        library_versions=library_versions("mne", "matplotlib"),
        citations=["morlet", "mne"],
        info={"saved_to": saved_to},
    )
    return fig, meta
