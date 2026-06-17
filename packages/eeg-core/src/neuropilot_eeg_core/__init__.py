"""NeuroPilot EEG core — reusable, open-source EEG analysis pipeline.

Research Use Only (RUO). Not a medical device. No diagnostic or clinical claims.

Every public function returns ``(result, metadata)`` where ``metadata`` records the
parameters used and the library versions, making runs reproducible and the
"Methods" paragraph auto-generatable via :func:`generate_methods`.

Typical flow
------------
>>> raw, m1 = load_recording("rest.edf")
>>> raw, m2 = resample(raw, sfreq=250)
>>> raw, m3 = preprocess(raw, notch_freqs=60)
>>> raw, m4 = interpolate_bad_channels(raw)
>>> bp, m5 = compute_band_power(raw)
>>> fig, m6 = plot_topomap(bp, raw.info, band="alpha", out_path="alpha.png")
>>> report = generate_methods([m1, m2, m3, m4, m5, m6])
>>> print(report.full_report())
"""

from __future__ import annotations

from ._versions import library_versions
from .erp import (
    average_epochs,
    erp_window_mean,
    find_events,
    make_epochs,
    make_fixed_length_epochs,
    time_frequency_morlet,
)
from .ica import (
    apply_ica,
    find_artifact_components,
    fit_ica,
    label_components_iclabel,
)
from .io import load_recording
from .metadata import CITATIONS, Citation, StepMetadata
from .methods import MethodsReport, generate_methods, quality_report
from .preprocessing import interpolate_bad_channels, preprocess, resample
from .spectral import (
    DEFAULT_BANDS,
    BandPower,
    IndividualAlphaFrequency,
    PSDResult,
    compute_band_power,
    compute_psd,
    individual_alpha_frequency,
)
from .viz import plot_erp, plot_psd, plot_tfr, plot_topomap

__version__ = "0.4.0"

__all__ = [
    "__version__",
    # I/O
    "load_recording",
    # preprocessing
    "resample",
    "preprocess",
    "interpolate_bad_channels",
    # spectral
    "compute_psd",
    "compute_band_power",
    "individual_alpha_frequency",
    "PSDResult",
    "BandPower",
    "IndividualAlphaFrequency",
    "DEFAULT_BANDS",
    # ICA artifact removal
    "fit_ica",
    "find_artifact_components",
    "apply_ica",
    "label_components_iclabel",
    # ERP / task
    "find_events",
    "make_epochs",
    "make_fixed_length_epochs",
    "average_epochs",
    "erp_window_mean",
    "time_frequency_morlet",
    # visualization
    "plot_topomap",
    "plot_psd",
    "plot_erp",
    "plot_tfr",
    # methods / reproducibility
    "generate_methods",
    "quality_report",
    "MethodsReport",
    "StepMetadata",
    "Citation",
    "CITATIONS",
    "library_versions",
]
