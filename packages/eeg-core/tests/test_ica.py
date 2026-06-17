"""Tests for ICA-based artifact removal (core-MNE path; ICLabel optional)."""

from __future__ import annotations

from pathlib import Path

import pytest

import neuropilot_eeg_core as npc

N_COMPONENTS = 15


@pytest.fixture(scope="module")
def fitted(sample_edf: Path):
    raw, _ = npc.load_recording(sample_edf)
    raw, _ = npc.preprocess(raw, notch_freqs=60)
    ica, meta = npc.fit_ica(raw, n_components=N_COMPONENTS)
    return ica, raw, meta


def test_fit_ica(fitted) -> None:
    ica, _raw, meta = fitted
    assert meta.step == "fit_ica"
    assert ica.n_components_ == N_COMPONENTS
    assert "ica" in meta.citations


def test_find_and_apply_ica(fitted) -> None:
    ica, raw, _ = fitted
    exclude, meta = npc.find_artifact_components(ica, raw)
    assert isinstance(exclude, list)
    assert meta.info["n_excluded"] == len(exclude)
    assert ica.exclude == exclude
    # an EOG proxy was chosen from the frontal channels
    assert meta.info["eog_proxy"] in raw.ch_names

    cleaned, ameta = npc.apply_ica(raw, ica)
    assert cleaned.get_data().shape == raw.get_data().shape
    assert ameta.info["n_excluded"] == len(exclude)


def test_methods_includes_ica(fitted) -> None:
    ica, raw, m_fit = fitted
    _exclude, m_find = npc.find_artifact_components(ica, raw)
    _cleaned, m_apply = npc.apply_ica(raw, ica)
    report = npc.generate_methods([m_fit, m_find, m_apply])
    assert "Independent component analysis" in report.text


def test_iclabel_is_optional(fitted) -> None:
    pytest.importorskip("mne_icalabel")  # skipped unless the extras are installed
    ica, raw, _ = fitted
    result, meta = npc.label_components_iclabel(ica, raw)
    assert len(result["labels"]) == ica.n_components_
    assert meta.step == "label_components_iclabel"
