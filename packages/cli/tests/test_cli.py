"""Tests for the `neuropilot` CLI, run in-process via Typer's CliRunner."""

from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from neuropilot_cli.main import app

runner = CliRunner()


def test_version() -> None:
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert "neuropilot" in result.output


def test_help_lists_commands() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "run" in result.output
    assert "info" in result.output


def test_info_command(sample_edf: Path) -> None:
    result = runner.invoke(app, ["info", str(sample_edf)])
    assert result.exit_code == 0
    assert "Channels" in result.output


def test_run_produces_all_artifacts(sample_edf: Path, tmp_path: Path) -> None:
    result = runner.invoke(
        app,
        [
            "run",
            str(sample_edf),
            "--analysis",
            "band_power",
            "--out",
            str(tmp_path),
            "--notch",
            "60",
        ],
    )
    assert result.exit_code == 0, result.output

    assert (tmp_path / "band_power.csv").exists()
    assert (tmp_path / "methods.txt").exists()
    assert (tmp_path / "run_metadata.json").exists()
    # one topomap per band by default
    for band in ("delta", "theta", "alpha", "beta", "gamma"):
        assert (tmp_path / f"topomap_{band}_relative.png").exists()

    meta = json.loads((tmp_path / "run_metadata.json").read_text())
    assert meta["analysis"] == "band_power"
    assert [s["step"] for s in meta["steps"]][:3] == [
        "load_recording",
        "preprocess",
        "compute_band_power",
    ]
    assert len(meta["band_power"]) == 64  # one row per channel
    assert "Research Use Only" in meta["methods"]


def test_run_single_band(sample_edf: Path, tmp_path: Path) -> None:
    result = runner.invoke(
        app, ["run", str(sample_edf), "--band", "alpha", "--out", str(tmp_path)]
    )
    assert result.exit_code == 0, result.output
    assert (tmp_path / "topomap_alpha_relative.png").exists()
    assert not (tmp_path / "topomap_delta_relative.png").exists()


def test_run_missing_file_exit_2() -> None:
    result = runner.invoke(app, ["run", "/no/such/file.edf"])
    assert result.exit_code == 2


def test_run_unknown_band_exit_2(sample_edf: Path, tmp_path: Path) -> None:
    result = runner.invoke(
        app, ["run", str(sample_edf), "--band", "bogus", "--out", str(tmp_path)]
    )
    assert result.exit_code == 2
