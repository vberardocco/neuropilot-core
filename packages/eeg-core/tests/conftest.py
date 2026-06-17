"""Shared pytest fixtures for eeg-core tests.

The sample recording is the committed PhysioNet EEGBCI file (offline,
deterministic). If it's missing, we fall back to downloading it; if that also
fails (no network), the dependent tests skip cleanly.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import pytest

# eeg-core tests need the scientific stack; skip the whole suite if absent.
mne = pytest.importorskip("mne")

mne.set_log_level("ERROR")
warnings.simplefilter("ignore")

REPO_ROOT = Path(__file__).resolve().parents[3]
COMMITTED_SAMPLE = REPO_ROOT / "examples" / "eegbci" / "S001R01.edf"


@pytest.fixture(scope="session")
def sample_edf() -> Path:
    """Path to a small, real EEG recording (64 ch, 160 Hz, ~61 s)."""
    if COMMITTED_SAMPLE.exists():
        return COMMITTED_SAMPLE
    try:
        from mne.datasets import eegbci

        paths = eegbci.load_data(1, [1], update_path=True)
        return Path(paths[0])
    except Exception as exc:  # noqa: BLE001
        pytest.skip(
            f"sample EEG unavailable (no committed file, download failed): {exc}"
        )
