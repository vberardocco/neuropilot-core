"""Load EEG recordings (``load_recording``).

Research Use Only. Reads EDF / EDF+ / BDF via MNE-Python, detects channels,
sampling rate and (optionally) sets a standard montage so downstream topomaps
have sensor positions.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import mne

from ._versions import library_versions
from .metadata import StepMetadata

# Map file extension -> MNE reader. EDF+ also uses read_raw_edf.
_READERS = {
    ".edf": mne.io.read_raw_edf,
    ".bdf": mne.io.read_raw_bdf,
    ".vhdr": mne.io.read_raw_brainvision,  # BrainVision (+ .eeg/.vmrk siblings)
    ".set": mne.io.read_raw_eeglab,  # EEGLAB (+ optional .fdt)
    ".fif": mne.io.read_raw_fif,  # MNE native (also .fif.gz)
}

#: Reader kwargs we never want to surface to the user but must pass through.
_DEFAULT_MONTAGE = "standard_1005"


def _clean_name(name: str) -> str:
    """Normalize a channel label: strip whitespace and trailing dots.

    EDF exporters (e.g. the PhysioNet EEGBCI set) pad 10-20 labels with trailing
    dots like ``"Fc5."``. Removing them lets a standard montage match by name.
    """
    return name.strip().strip(".").strip()


def load_recording(
    path: str | Path,
    *,
    preload: bool = True,
    clean_channel_names: bool = True,
    montage: str | None = _DEFAULT_MONTAGE,
    montage_match_case: bool = False,
    verbose: bool | str | None = False,
) -> tuple[mne.io.BaseRaw, StepMetadata]:
    """Load an EEG recording and return ``(raw, metadata)``.

    Parameters
    ----------
    path:
        Path to an ``.edf`` / ``.bdf`` file.
    preload:
        Load data into memory immediately (required for filtering later).
    clean_channel_names:
        Strip whitespace and trailing dots from channel labels (see
        :func:`_clean_name`).
    montage:
        Name of a standard MNE montage to apply (e.g. ``"standard_1005"``), or
        ``None`` to skip. Channels that don't match keep no position.
    montage_match_case:
        Whether montage name matching is case-sensitive (default ``False`` so
        ``"Fc5"`` matches ``"FC5"``).
    verbose:
        Forwarded to MNE.

    Returns
    -------
    (raw, metadata):
        The MNE ``Raw`` object and a :class:`StepMetadata` describing the load.

    Raises
    ------
    FileNotFoundError:
        If ``path`` does not exist.
    ValueError:
        If the file extension is unsupported or the file cannot be read as EEG.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"EEG file not found: {path}")
    if not path.is_file():
        raise ValueError(f"Expected a file, got a directory: {path}")

    suffix = path.suffix.lower()
    if path.name.lower().endswith(".fif.gz"):
        suffix = ".fif"
    reader = _READERS.get(suffix)
    if reader is None:
        supported = ", ".join(sorted(_READERS))
        raise ValueError(f"Unsupported EEG format '{suffix}'. Supported: {supported}.")

    try:
        raw = reader(path, preload=preload, verbose=verbose)
    except (
        Exception
    ) as exc:  # noqa: BLE001 - re-raise with a clear, user-facing message
        raise ValueError(
            f"Could not read '{path.name}' as an EEG recording ({suffix}): {exc}"
        ) from exc

    renamed: dict[str, str] = {}
    if clean_channel_names:
        renamed = {c: _clean_name(c) for c in raw.ch_names}
        # Only rename if it actually changes something and stays unique.
        changed = {k: v for k, v in renamed.items() if k != v}
        if changed and len(set(renamed.values())) == len(renamed):
            raw.rename_channels(changed, verbose=verbose)

    montage_applied = False
    n_positions = 0
    if montage is not None:
        try:
            mont = mne.channels.make_standard_montage(montage)
            raw.set_montage(
                mont,
                match_case=montage_match_case,
                on_missing="warn",
                verbose=verbose,
            )
            montage_applied = True
            n_positions = _count_positions(raw)
        except Exception as exc:  # noqa: BLE001 - montage is best-effort, never fatal
            # Leave positions unset; record why. Topomaps will then raise clearly.
            montage_applied = False
            renamed["__montage_error__"] = str(exc)

    duration_s = float(raw.times[-1]) if raw.n_times else 0.0
    meta = StepMetadata(
        step="load_recording",
        params={
            "path": path.name,
            "format": suffix,
            "preload": preload,
            "clean_channel_names": clean_channel_names,
            "montage": montage,
            "montage_match_case": montage_match_case,
        },
        library_versions=library_versions("mne", "numpy"),
        citations=["mne"],
        info={
            "n_channels": len(raw.ch_names),
            "ch_names": list(raw.ch_names),
            "sfreq_hz": float(raw.info["sfreq"]),
            "duration_s": round(duration_s, 3),
            "n_times": int(raw.n_times),
            "montage_applied": montage_applied,
            "channels_with_positions": n_positions,
            "highpass_hz": float(raw.info.get("highpass") or 0.0),
            "lowpass_hz": float(raw.info.get("lowpass") or 0.0),
        },
    )
    return raw, meta


def _count_positions(raw: mne.io.BaseRaw) -> int:
    """Count channels that received a finite 3-D position from the montage."""
    montage = raw.get_montage()
    if montage is None:
        return 0
    positions: dict[str, Any] = montage.get_positions().get("ch_pos") or {}
    count = 0
    for ch in raw.ch_names:
        pos = positions.get(ch)
        if pos is not None and not _has_nan(pos):
            count += 1
    return count


def _has_nan(arr: Any) -> bool:
    try:
        return bool((arr != arr).any())
    except Exception:  # noqa: BLE001
        return False
