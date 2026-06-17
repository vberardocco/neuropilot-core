"""Tests for the ERP / task family: epoching, ERP averaging, time-frequency."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import neuropilot_eeg_core as npc


@pytest.fixture(scope="module")
def epochs(sample_edf: Path):
    """Epochs built from synthetic, evenly spaced events on the sample recording."""
    raw, _ = npc.load_recording(sample_edf)
    raw, _ = npc.preprocess(raw, notch_freqs=60)
    sfreq = raw.info["sfreq"]
    onsets_s = np.arange(2, 50, 3)
    samples = (onsets_s * sfreq).astype(int) + raw.first_samp
    events = np.column_stack(
        [samples, np.zeros_like(samples), np.ones_like(samples)]
    ).astype(int)
    ep, meta = npc.make_epochs(
        raw,
        events=events,
        event_id={"stim": 1},
        tmin=-0.2,
        tmax=0.5,
        baseline=(None, 0.0),
    )
    return ep, meta, len(events)


def test_make_fixed_length_epochs(sample_edf: Path) -> None:
    raw, _ = npc.load_recording(sample_edf)
    epochs, meta = npc.make_fixed_length_epochs(raw, duration=2.0)
    assert meta.info["n_epochs"] == len(epochs) > 0
    assert meta.info["n_epochs"] >= 25  # ~61 s / 2 s


def test_make_epochs_from_events(epochs) -> None:
    ep, meta, n_events = epochs
    assert meta.step == "make_epochs"
    assert len(ep) == n_events  # all synthetic epochs fit in the recording
    assert meta.info["n_epochs"] == n_events
    assert meta.params["baseline"] == [None, 0.0]


def test_average_epochs_to_erp(epochs) -> None:
    ep, _, n_events = epochs
    evoked, meta = npc.average_epochs(ep)
    assert evoked.nave == n_events
    assert meta.info["n_averaged"] == n_events
    assert evoked.times[0] < 0 < evoked.times[-1]


def test_erp_window_mean(epochs) -> None:
    ep, _, _ = epochs
    evoked, _ = npc.average_epochs(ep)
    result, meta = npc.erp_window_mean(evoked, tmin=0.1, tmax=0.3)
    assert result["peak_channel"] in evoked.ch_names
    assert isinstance(result["mean_amplitude_uv"], dict)
    assert len(result["mean_amplitude_uv"]) == len(evoked.ch_names)


def test_time_frequency_morlet(epochs) -> None:
    ep, _, _ = epochs
    tfr, meta = npc.time_frequency_morlet(
        ep, freqs=np.arange(6.0, 30.0, 3.0), n_cycles=2.0
    )
    assert meta.step == "time_frequency_morlet"
    assert meta.info["n_freqs"] == 8
    assert meta.info["n_times"] > 0
    assert "morlet" in meta.citations


def test_plot_erp_and_tfr_save(epochs, tmp_path: Path) -> None:
    ep, _, _ = epochs
    evoked, _ = npc.average_epochs(ep)
    erp_png = tmp_path / "erp.png"
    _fig, m1 = npc.plot_erp(evoked, out_path=erp_png)
    assert erp_png.exists() and erp_png.stat().st_size > 0

    tfr, _ = npc.time_frequency_morlet(
        ep, freqs=np.arange(6.0, 30.0, 3.0), n_cycles=2.0
    )
    tfr_png = tmp_path / "tfr.png"
    _fig2, m2 = npc.plot_tfr(tfr, out_path=tfr_png)
    assert tfr_png.exists() and tfr_png.stat().st_size > 0


def test_methods_includes_erp_steps(epochs) -> None:
    ep, m_epochs, _ = epochs
    _evoked, m_avg = npc.average_epochs(ep)
    _tfr, m_tfr = npc.time_frequency_morlet(
        ep, freqs=np.arange(6.0, 30.0, 3.0), n_cycles=2.0
    )
    report = npc.generate_methods([m_epochs, m_avg, m_tfr])
    text = report.text
    assert "epoched" in text
    assert "evoked response (ERP" in text
    assert "Morlet wavelets" in text
