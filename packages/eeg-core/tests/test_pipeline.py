"""End-to-end and per-step tests for the eeg-core pipeline.

Scientific correctness is the product, so these assert real invariants:
reproducibility (two runs are identical), physically sane ranges (relative power
in [0, 1] and summing to 1, the 1/f trend), and that every step carries
reproducibility metadata.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import neuropilot_eeg_core as npc
from neuropilot_eeg_core.metadata import StepMetadata

EXPECTED_N_CHANNELS = 64
EXPECTED_SFREQ = 160.0


# --------------------------------------------------------------------------- #
# load_recording
# --------------------------------------------------------------------------- #
def test_load_recording_basic(sample_edf: Path) -> None:
    raw, meta = npc.load_recording(sample_edf)
    assert len(raw.ch_names) == EXPECTED_N_CHANNELS
    assert raw.info["sfreq"] == EXPECTED_SFREQ
    assert isinstance(meta, StepMetadata)
    assert meta.step == "load_recording"
    assert meta.info["n_channels"] == EXPECTED_N_CHANNELS
    assert meta.info["sfreq_hz"] == EXPECTED_SFREQ
    # Montage applied -> every channel got a position.
    assert meta.info["channels_with_positions"] == EXPECTED_N_CHANNELS
    assert "mne" in meta.library_versions


def test_load_recording_cleans_channel_names(sample_edf: Path) -> None:
    raw, _ = npc.load_recording(sample_edf)
    # PhysioNet labels like "Fc5." should have trailing dots stripped.
    assert all(not c.endswith(".") for c in raw.ch_names)


def test_load_recording_missing_file() -> None:
    with pytest.raises(FileNotFoundError):
        npc.load_recording("/no/such/file.edf")


def test_load_recording_unsupported_format(tmp_path: Path) -> None:
    bogus = tmp_path / "data.xyz"
    bogus.write_text("not eeg")
    with pytest.raises(ValueError, match="Unsupported EEG format"):
        npc.load_recording(bogus)


# --------------------------------------------------------------------------- #
# preprocess
# --------------------------------------------------------------------------- #
def test_preprocess_does_not_mutate_input(sample_edf: Path) -> None:
    raw, _ = npc.load_recording(sample_edf)
    data_before = raw.get_data().copy()
    _clean, _meta = npc.preprocess(raw, notch_freqs=60)
    # Original raw must be untouched (we operate on a copy).
    assert np.array_equal(raw.get_data(), data_before)


def test_preprocess_metadata(sample_edf: Path) -> None:
    raw, _ = npc.load_recording(sample_edf)
    clean, meta = npc.preprocess(raw, notch_freqs=60)
    assert meta.step == "preprocess"
    assert meta.info["reference_applied"] == "average"
    assert meta.info["notch_applied_hz"] == [60.0]
    assert isinstance(meta.info["bad_channels"], list)
    # bad channels (if any) are recorded in raw.info too
    assert set(meta.info["bad_channels"]).issubset(set(clean.info["bads"]))


# --------------------------------------------------------------------------- #
# band power
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def band_power(sample_edf: Path):
    raw, _ = npc.load_recording(sample_edf)
    raw, _ = npc.preprocess(raw, notch_freqs=60)
    bp, meta = npc.compute_band_power(raw)
    return bp, meta


def test_band_power_shape(band_power) -> None:
    bp, _ = band_power
    assert bp.absolute.shape == (EXPECTED_N_CHANNELS, len(npc.DEFAULT_BANDS))
    assert bp.relative.shape == bp.absolute.shape
    assert bp.band_names == list(npc.DEFAULT_BANDS)


def test_band_power_values_are_finite_and_positive(band_power) -> None:
    bp, _ = band_power
    assert np.all(np.isfinite(bp.absolute))
    assert np.all(bp.absolute >= 0)
    assert np.all(bp.absolute.sum(axis=1) > 0)  # every channel has some power


def test_relative_power_in_unit_interval_and_sums_to_one(band_power) -> None:
    bp, _ = band_power
    assert np.all(bp.relative >= 0) and np.all(bp.relative <= 1)
    np.testing.assert_allclose(bp.relative.sum(axis=1), 1.0, atol=1e-9)


def test_band_power_physiological_1_over_f_trend(band_power) -> None:
    """Broadband resting EEG follows a 1/f trend: low bands carry more power."""
    bp, _ = band_power
    delta = bp.values("delta", "relative").mean()
    gamma = bp.values("gamma", "relative").mean()
    assert delta > gamma


def test_band_power_metadata_has_versions_and_citations(band_power) -> None:
    _, meta = band_power
    assert meta.step == "compute_band_power"
    assert "mne" in meta.library_versions
    assert {"welch", "scipy"}.issubset(set(meta.citations))


# --------------------------------------------------------------------------- #
# reproducibility — the core promise
# --------------------------------------------------------------------------- #
def test_pipeline_is_deterministic(sample_edf: Path) -> None:
    def run() -> np.ndarray:
        raw, _ = npc.load_recording(sample_edf)
        raw, _ = npc.preprocess(raw, notch_freqs=60)
        bp, _ = npc.compute_band_power(raw)
        return bp.absolute

    first = run()
    second = run()
    # Same input + same params -> bit-for-bit identical output.
    np.testing.assert_array_equal(first, second)


# --------------------------------------------------------------------------- #
# topomap
# --------------------------------------------------------------------------- #
def test_plot_topomap_saves_png(sample_edf: Path, tmp_path: Path) -> None:
    raw, _ = npc.load_recording(sample_edf)
    raw, pre_meta = npc.preprocess(raw, notch_freqs=60)
    bp, _ = npc.compute_band_power(raw)
    out = tmp_path / "alpha.png"
    fig, meta = npc.plot_topomap(bp, raw.info, band="alpha", out_path=out)
    assert out.exists() and out.stat().st_size > 0
    # bad channels are excluded from the figure by default
    n_bads = pre_meta.info["n_bad_channels"]
    assert meta.info["n_channels_plotted"] == EXPECTED_N_CHANNELS - n_bads


def test_plot_topomap_requires_positions(sample_edf: Path) -> None:
    raw, _ = npc.load_recording(sample_edf, montage=None)  # no positions
    raw, _ = npc.preprocess(raw)
    bp, _ = npc.compute_band_power(raw)
    with pytest.raises(ValueError, match="positions"):
        npc.plot_topomap(bp, raw.info, band="alpha")


# --------------------------------------------------------------------------- #
# methods generation
# --------------------------------------------------------------------------- #
def test_resample_changes_sfreq(sample_edf: Path) -> None:
    raw, _ = npc.load_recording(sample_edf)
    out, meta = npc.resample(raw, sfreq=100.0)
    assert out.info["sfreq"] == 100.0
    assert raw.info["sfreq"] == EXPECTED_SFREQ  # input untouched (copy)
    assert meta.info["original_sfreq_hz"] == EXPECTED_SFREQ
    assert meta.info["new_sfreq_hz"] == 100.0


def test_interpolate_bad_channels(sample_edf: Path) -> None:
    raw, _ = npc.load_recording(sample_edf)
    raw, _ = npc.preprocess(raw, notch_freqs=60)
    bads = list(raw.info["bads"])
    assert bads, "expected the sample to have flagged bad channels"
    interp, meta = npc.interpolate_bad_channels(raw)
    assert meta.info["n_interpolated"] == len(bads)
    assert set(meta.info["interpolated_channels"]) == set(bads)
    assert interp.info["bads"] == []  # reset after interpolation


def test_individual_alpha_frequency(sample_edf: Path) -> None:
    raw, _ = npc.load_recording(sample_edf)
    raw, _ = npc.preprocess(raw, notch_freqs=60)
    iaf, meta = npc.individual_alpha_frequency(raw)
    assert iaf.peak_hz is not None
    assert 7.0 <= iaf.peak_hz <= 13.0
    assert 7.0 <= iaf.cog_hz <= 13.0
    assert meta.step == "individual_alpha_frequency"
    assert "iaf" in meta.citations


def test_plot_psd_saves_figure(sample_edf: Path, tmp_path: Path) -> None:
    raw, _ = npc.load_recording(sample_edf)
    raw, _ = npc.preprocess(raw, notch_freqs=60)
    psd, _ = npc.compute_psd(raw)
    out = tmp_path / "psd.png"
    _fig, meta = npc.plot_psd(psd, out_path=out)
    assert out.exists() and out.stat().st_size > 0
    assert meta.step == "plot_psd"


def test_unsupported_format_lists_new_readers(tmp_path: Path) -> None:
    bogus = tmp_path / "data.xyz"
    bogus.write_text("nope")
    with pytest.raises(ValueError, match="Unsupported EEG format") as exc:
        npc.load_recording(bogus)
    # BrainVision / EEGLAB / FIF are now advertised as supported.
    msg = str(exc.value)
    assert ".vhdr" in msg and ".set" in msg and ".fif" in msg


def test_quality_report_summarizes_pipeline(sample_edf: Path) -> None:
    raw, m1 = npc.load_recording(sample_edf)
    raw, m2 = npc.resample(raw, sfreq=128.0)
    raw, m3 = npc.preprocess(raw, notch_freqs=60)
    raw, m4 = npc.interpolate_bad_channels(raw)
    report = npc.quality_report([m1, m2, m3, m4])
    assert report["recording"]["n_channels"] == EXPECTED_N_CHANNELS
    assert report["resampled_to_hz"] == 128.0
    assert report["preprocessing"]["reference"] == "average"
    assert isinstance(report["interpolated_channels"], list)


def test_generate_methods_reflects_pipeline(sample_edf: Path) -> None:
    raw, m1 = npc.load_recording(sample_edf)
    raw, m2 = npc.preprocess(raw, notch_freqs=60)
    bp, m3 = npc.compute_band_power(raw)
    report = npc.generate_methods([m1, m2, m3], extra_citations=["physionet"])

    text = report.text
    assert "MNE-Python" in text
    assert "Welch" in text
    assert "alpha (8-13 Hz)" in text
    assert "Research Use Only" in text
    # citations resolved and de-duplicated; dataset citation included
    keys = {c.key for c in report.citations}
    assert {"mne", "welch", "scipy", "physionet"}.issubset(keys)
    assert report.references_text().startswith("[1]")
