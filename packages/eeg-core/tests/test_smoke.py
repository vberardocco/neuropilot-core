"""Smoke test: the package imports and exposes a version.

Real domain tests (deterministic band power on a sample EDF, etc.) land in Fase 1.
"""

import neuropilot_eeg_core


def test_package_has_version() -> None:
    assert isinstance(neuropilot_eeg_core.__version__, str)
    assert neuropilot_eeg_core.__version__
