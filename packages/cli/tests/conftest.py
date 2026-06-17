"""Fixtures for CLI tests. Needs the scientific stack (the `run` command uses it)."""

from __future__ import annotations

import warnings
from pathlib import Path

import pytest

mne = pytest.importorskip("mne")
pytest.importorskip("typer")

mne.set_log_level("ERROR")
warnings.simplefilter("ignore")

REPO_ROOT = Path(__file__).resolve().parents[3]
COMMITTED_SAMPLE = REPO_ROOT / "examples" / "eegbci" / "S001R01.edf"


@pytest.fixture(scope="session")
def sample_edf() -> Path:
    """Path to the committed sample recording (skips if unavailable)."""
    if COMMITTED_SAMPLE.exists():
        return COMMITTED_SAMPLE
    pytest.skip(f"sample EEG not found at {COMMITTED_SAMPLE}")
