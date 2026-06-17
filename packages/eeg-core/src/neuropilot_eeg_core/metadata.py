"""Reproducibility metadata: every analysis step returns one of these.

Design contract for the whole package: each public function returns
``(result, StepMetadata)``. ``StepMetadata`` records *exactly* what was done —
the parameters actually used (defaults filled in), the library versions, and the
scientific citations for the method — so that:

* two runs on the same input produce the same output, and
* :func:`neuropilot_eeg_core.generate_methods` can write a "Methods" paragraph
  and a reference list straight from the accumulated metadata.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class Citation:
    """A single scientific/software reference."""

    key: str
    text: str
    doi: str | None = None
    url: str | None = None

    def formatted(self) -> str:
        out = self.text
        if self.doi:
            out += f" https://doi.org/{self.doi}"
        elif self.url:
            out += f" {self.url}"
        return out


# Registry of references used across the pipeline. Steps reference these by key;
# generate_methods() resolves and de-duplicates them.
CITATIONS: dict[str, Citation] = {
    "mne": Citation(
        key="mne",
        text=(
            "Gramfort A, Luessi M, Larson E, et al. (2013). MEG and EEG data "
            "analysis with MNE-Python. Frontiers in Neuroscience, 7:267."
        ),
        doi="10.3389/fnins.2013.00267",
    ),
    "numpy": Citation(
        key="numpy",
        text=(
            "Harris CR, Millman KJ, van der Walt SJ, et al. (2020). Array "
            "programming with NumPy. Nature, 585:357-362."
        ),
        doi="10.1038/s41586-020-2649-2",
    ),
    "scipy": Citation(
        key="scipy",
        text=(
            "Virtanen P, Gommers R, Oliphant TE, et al. (2020). SciPy 1.0: "
            "fundamental algorithms for scientific computing in Python. Nature "
            "Methods, 17:261-272."
        ),
        doi="10.1038/s41592-019-0686-2",
    ),
    "welch": Citation(
        key="welch",
        text=(
            "Welch PD (1967). The use of fast Fourier transform for the "
            "estimation of power spectra: a method based on time averaging over "
            "short, modified periodograms. IEEE Transactions on Audio and "
            "Electroacoustics, 15(2):70-73."
        ),
        doi="10.1109/TAU.1967.1161901",
    ),
    "physionet": Citation(
        key="physionet",
        text=(
            "Goldberger AL, Amaral LAN, Glass L, et al. (2000). PhysioBank, "
            "PhysioToolkit, and PhysioNet: components of a new research resource "
            "for complex physiologic signals. Circulation, 101(23):e215-e220."
        ),
        doi="10.1161/01.CIR.101.23.e215",
    ),
    "eegbci": Citation(
        key="eegbci",
        text=(
            "Schalk G, McFarland DJ, Hinterberger T, Birbaumer N, Wolpaw JR "
            "(2004). BCI2000: a general-purpose brain-computer interface (BCI) "
            "system. IEEE Transactions on Biomedical Engineering, 51(6):1034-1043."
        ),
        doi="10.1109/TBME.2004.827072",
    ),
    "interpolation": Citation(
        key="interpolation",
        text=(
            "Perrin F, Pernier J, Bertrand O, Echallier JF (1989). Spherical "
            "splines for scalp potential and current density mapping. "
            "Electroencephalography and Clinical Neurophysiology, 72(2):184-187."
        ),
        doi="10.1016/0013-4694(89)90180-6",
    ),
    "iaf": Citation(
        key="iaf",
        text=(
            "Corcoran AW, Alday PM, Schlesewsky M, Bornkessel-Schlesewsky I "
            "(2018). Toward a reliable, automated method of individual alpha "
            "frequency (IAF) quantification. Psychophysiology, 55(7):e13064."
        ),
        doi="10.1111/psyp.13064",
    ),
    "morlet": Citation(
        key="morlet",
        text=(
            "Tallon-Baudry C, Bertrand O (1999). Oscillatory gamma activity in "
            "humans and its role in object representation. Trends in Cognitive "
            "Sciences, 3(4):151-162."
        ),
        doi="10.1016/S1364-6613(99)01299-1",
    ),
    "ica": Citation(
        key="ica",
        text=(
            "Makeig S, Bell AJ, Jung T-P, Sejnowski TJ (1996). Independent "
            "component analysis of electroencephalographic data. Advances in "
            "Neural Information Processing Systems, 8:145-151."
        ),
        doi=None,
        url="https://papers.nips.cc/paper/1091",
    ),
    "iclabel": Citation(
        key="iclabel",
        text=(
            "Pion-Tonachini L, Kreutz-Delgado K, Makeig S (2019). ICLabel: an "
            "automated electroencephalographic independent component classifier, "
            "dataset, and website. NeuroImage, 198:181-197."
        ),
        doi="10.1016/j.neuroimage.2019.05.026",
    ),
}


def resolve_citations(keys: list[str]) -> list[Citation]:
    """Resolve citation keys to :class:`Citation` objects, preserving order, de-duped."""
    seen: set[str] = set()
    out: list[Citation] = []
    for key in keys:
        if key in seen:
            continue
        seen.add(key)
        if key in CITATIONS:
            out.append(CITATIONS[key])
    return out


@dataclass
class StepMetadata:
    """Reproducibility record for a single analysis step.

    Attributes
    ----------
    step:
        Stable identifier of the operation, e.g. ``"load_recording"``.
    params:
        Every parameter actually used (defaults filled in). JSON-serializable.
    library_versions:
        ``{library: version}`` for the libraries involved in this step.
    citations:
        Citation *keys* (see :data:`CITATIONS`) for the methods used.
    info:
        Step-specific observations (e.g. detected bad channels). JSON-serializable.
    """

    step: str
    params: dict[str, Any]
    library_versions: dict[str, str]
    citations: list[str] = field(default_factory=list)
    info: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return a plain, JSON-serializable dict (for storage / API responses)."""
        return asdict(self)
