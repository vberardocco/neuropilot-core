"""ICA-based artifact removal: fit, detect ocular/cardiac components, apply.

Research Use Only. The default path uses core MNE only (no heavy deps): fit ICA,
auto-detect eye/heart components by correlation with an EOG/ECG reference (a frontal
channel is used as an ocular proxy when no EOG channel exists), then reconstruct the
cleaned signal. Full ICLabel classification is optional via the ``extras``
(``mne-icalabel``) and is loaded lazily.
"""

from __future__ import annotations

from typing import Any

import mne

from ._versions import library_versions
from .metadata import StepMetadata

# Frontal channels used as an ocular (EOG) proxy when no EOG channel is present.
_EOG_PROXIES = ("Fpz", "Fp1", "Fp2", "AFz", "AF7", "AF8", "Fz")


def fit_ica(
    raw: mne.io.BaseRaw,
    *,
    n_components: int | float | None = 15,
    method: str = "infomax",
    extended: bool = True,
    random_state: int = 42,
    max_iter: int | str = "auto",
    verbose: bool | str | None = False,
) -> tuple[mne.preprocessing.ICA, StepMetadata]:
    """Fit ICA on (high-pass-filtered) EEG. Returns ``(ica, metadata)``.

    Defaults to extended Infomax (pure MNE/NumPy, no extra deps — the same family
    EEGLAB's ``runica`` uses). ``random_state`` is fixed for reproducibility.
    """
    fit_params = {"extended": extended} if method == "infomax" else None
    ica = mne.preprocessing.ICA(
        n_components=n_components,
        method=method,
        fit_params=fit_params,
        random_state=random_state,
        max_iter=max_iter,
    )
    ica.fit(raw, verbose=verbose)
    meta = StepMetadata(
        step="fit_ica",
        params={
            "n_components": n_components,
            "method": method,
            "random_state": random_state,
        },
        library_versions=library_versions("mne", "numpy", "scipy"),
        citations=["ica", "mne"],
        info={"n_components": int(ica.n_components_)},
    )
    return ica, meta


def find_artifact_components(
    ica: mne.preprocessing.ICA,
    raw: mne.io.BaseRaw,
    *,
    eog_ch: str | None = None,
    detect_ecg: bool = True,
    verbose: bool | str | None = False,
) -> tuple[list[int], StepMetadata]:
    """Flag eye/heart ICA components by correlation; sets ``ica.exclude``.

    Uses ``eog_ch`` as the ocular reference, or the first available frontal channel
    as a proxy. ECG detection uses MNE's synthetic-ECG correlation.
    """
    if eog_ch is None:
        eog_ch = next((c for c in _EOG_PROXIES if c in raw.ch_names), None)

    eog_inds: list[int] = []
    ecg_inds: list[int] = []
    if eog_ch is not None:
        eog_inds, _ = ica.find_bads_eog(raw, ch_name=eog_ch, verbose=verbose)
    if detect_ecg:
        try:
            ecg_inds, _ = ica.find_bads_ecg(raw, method="correlation", verbose=verbose)
        except Exception:  # noqa: BLE001 - ECG detection is best-effort
            ecg_inds = []

    exclude = sorted({*eog_inds, *ecg_inds})
    ica.exclude = exclude
    meta = StepMetadata(
        step="find_artifact_components",
        params={"eog_ch": eog_ch, "detect_ecg": detect_ecg},
        library_versions=library_versions("mne", "numpy", "scipy"),
        citations=["ica", "mne"],
        info={
            "eog_proxy": eog_ch,
            "eog_components": [int(i) for i in eog_inds],
            "ecg_components": [int(i) for i in ecg_inds],
            "excluded": [int(i) for i in exclude],
            "n_excluded": len(exclude),
        },
    )
    return exclude, meta


def apply_ica(
    raw: mne.io.BaseRaw,
    ica: mne.preprocessing.ICA,
    *,
    verbose: bool | str | None = False,
) -> tuple[mne.io.BaseRaw, StepMetadata]:
    """Reconstruct the signal without ``ica.exclude`` components (operates on a copy)."""
    raw = raw.copy()
    if raw.preload is False:
        raw.load_data(verbose=verbose)
    ica.apply(raw, verbose=verbose)
    meta = StepMetadata(
        step="apply_ica",
        params={"excluded": [int(i) for i in ica.exclude]},
        library_versions=library_versions("mne", "numpy", "scipy"),
        citations=["ica", "mne"],
        info={"n_excluded": len(ica.exclude)},
    )
    return raw, meta


def label_components_iclabel(
    ica: mne.preprocessing.ICA, raw: mne.io.BaseRaw
) -> tuple[dict[str, Any], StepMetadata]:
    """Classify components with ICLabel (optional; requires the ``extras``).

    Returns per-component labels + probabilities. Raises a clear error if
    ``mne-icalabel`` is not installed.
    """
    try:
        from mne_icalabel import label_components as _label
    except ImportError as exc:  # pragma: no cover - exercised only without extras
        raise RuntimeError(
            "Automatic IC labelling needs 'mne-icalabel'. Install the extras: "
            "pip install 'neuropilot-eeg-core[extras]'."
        ) from exc

    out = _label(raw, ica, method="iclabel")
    labels = list(out["labels"])
    proba = [float(p) for p in out["y_pred_proba"]]
    result = {"labels": labels, "proba": proba}
    meta = StepMetadata(
        step="label_components_iclabel",
        params={"method": "iclabel"},
        library_versions=library_versions("mne", "numpy"),
        citations=["iclabel", "ica", "mne"],
        info={"labels": labels},
    )
    return result, meta
