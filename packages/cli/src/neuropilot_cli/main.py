"""NeuroPilot command-line interface (``neuropilot``).

Research Use Only. Thin, honest wrapper over ``neuropilot-eeg-core``: it runs the
real MNE pipeline and writes reproducible artifacts (band-power CSV, topomap
figures, the Methods paragraph, and a full reproducibility JSON). No numbers are
invented — everything comes from executing the engine.
"""

from __future__ import annotations

import json
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any

import typer
from rich.console import Console
from rich.table import Table

from . import __version__

app = typer.Typer(
    name="neuropilot",
    help="NeuroPilot — analyze EEG from the terminal (Research Use Only).",
    add_completion=False,
    no_args_is_help=True,
)

stdout = Console()
stderr = Console(stderr=True)

# Exit codes: 0 ok, 1 unexpected error, 2 user/input error.
EXIT_OK = 0
EXIT_ERROR = 1
EXIT_USAGE = 2


class Analysis(StrEnum):
    """Available analyses (more arrive in later phases)."""

    band_power = "band_power"


class FigFormat(StrEnum):
    png = "png"
    svg = "svg"


def _version_callback(value: bool) -> None:
    if value:
        stdout.print(f"neuropilot {__version__}")
        raise typer.Exit(EXIT_OK)


def _json_default(obj: Any) -> Any:
    """Make NumPy scalars/arrays JSON-serializable."""
    if hasattr(obj, "item"):
        return obj.item()
    if hasattr(obj, "tolist"):
        return obj.tolist()
    return str(obj)


@app.callback()
def main(
    version: Annotated[
        bool,
        typer.Option(
            "--version", callback=_version_callback, is_eager=True, help="Show version."
        ),
    ] = False,
) -> None:
    """NeuroPilot CLI."""


@app.command()
def run(
    file: Annotated[
        Path, typer.Argument(help="Path to an EEG recording (.edf / .bdf).")
    ],
    analysis: Annotated[
        Analysis, typer.Option("--analysis", "-a", help="Analysis to run.")
    ] = Analysis.band_power,
    out: Annotated[Path, typer.Option("--out", "-o", help="Output directory.")] = Path(
        "results"
    ),
    notch: Annotated[
        float | None,
        typer.Option("--notch", help="Line-noise frequency to notch (e.g. 50 or 60)."),
    ] = None,
    l_freq: Annotated[
        float, typer.Option("--l-freq", help="High-pass edge (Hz).")
    ] = 1.0,
    h_freq: Annotated[
        float, typer.Option("--h-freq", help="Low-pass edge (Hz).")
    ] = 40.0,
    reference: Annotated[
        str, typer.Option("--reference", help="EEG reference ('average' or a channel).")
    ] = "average",
    band: Annotated[
        str,
        typer.Option("--band", help="Band to plot: a band name or 'all'."),
    ] = "all",
    fig_format: Annotated[
        FigFormat, typer.Option("--format", help="Figure format.")
    ] = FigFormat.png,
) -> None:
    """Run an analysis on an EEG file and save figures + CSV + Methods.

    Example:

        neuropilot run recording.edf --analysis band_power --out ./results
    """
    # Imported here so `--help` / `--version` stay fast and don't require MNE.
    import neuropilot_eeg_core as npc

    if not file.exists():
        stderr.print(f"[bold red]Error:[/] file not found: {file}")
        raise typer.Exit(EXIT_USAGE)

    out.mkdir(parents=True, exist_ok=True)
    stdout.print(
        f"[bold]NeuroPilot[/] — {analysis.value} " "[dim](Research Use Only)[/]"
    )

    try:
        raw, m_load = npc.load_recording(file)
        stdout.print(
            f"Loaded [cyan]{file.name}[/]: {m_load.info['n_channels']} channels, "
            f"{m_load.info['sfreq_hz']:g} Hz, {m_load.info['duration_s']:g} s"
        )

        raw, m_pre = npc.preprocess(
            raw,
            l_freq=l_freq,
            h_freq=h_freq,
            notch_freqs=notch,
            reference=reference,
        )
        bads = m_pre.info["bad_channels"]
        stdout.print(
            f"Preprocessed: band-pass {l_freq:g}-{h_freq:g} Hz"
            + (f", notch {notch:g} Hz" if notch else "")
            + f", {reference} ref, "
            + (
                f"{len(bads)} bad channel(s): {', '.join(bads)}"
                if bads
                else "0 bad channels"
            )
        )

        bp, m_bp = npc.compute_band_power(raw)
    except FileNotFoundError as exc:
        stderr.print(f"[bold red]Error:[/] {exc}")
        raise typer.Exit(EXIT_USAGE) from exc
    except ValueError as exc:
        stderr.print(f"[bold red]Error:[/] {exc}")
        raise typer.Exit(EXIT_USAGE) from exc

    # --- band power CSV ---
    import csv

    records = bp.as_records()
    csv_path = out / "band_power.csv"
    with csv_path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    # --- topomap figure(s) ---
    import matplotlib.pyplot as plt

    bands_to_plot = bp.band_names if band == "all" else [band]
    fig_metas = []
    written_figs: list[Path] = []
    for bname in bands_to_plot:
        if bname not in bp.band_names:
            stderr.print(
                f"[bold red]Error:[/] unknown band '{bname}'. "
                f"Available: {', '.join(bp.band_names)} (or 'all')."
            )
            raise typer.Exit(EXIT_USAGE)
        png = out / f"topomap_{bname}_relative.{fig_format.value}"
        fig, m_fig = npc.plot_topomap(
            bp, raw.info, band=bname, kind="relative", out_path=png
        )
        plt.close(fig)
        fig_metas.append(m_fig)
        written_figs.append(png)

    # --- Methods paragraph ---
    history = [m_load, m_pre, m_bp, *fig_metas]
    report = npc.generate_methods(history)
    methods_path = out / "methods.txt"
    methods_path.write_text(report.full_report() + "\n")

    # --- reproducibility JSON ---
    run_meta = {
        "analysis": analysis.value,
        "input_file": file.name,
        "steps": [m.to_dict() for m in history],
        "band_power": records,
        "methods": report.text,
        "references": [c.formatted() for c in report.citations],
    }
    json_path = out / "run_metadata.json"
    json_path.write_text(json.dumps(run_meta, indent=2, default=_json_default) + "\n")

    # --- console summary ---
    _print_band_table(bp)
    stdout.print("\n[bold]Wrote:[/]")
    for path in [csv_path, *written_figs, methods_path, json_path]:
        stdout.print(f"  {path}")
    stdout.print("[green]Done.[/]")


@app.command()
def info(
    file: Annotated[Path, typer.Argument(help="Path to an EEG recording.")],
) -> None:
    """Show recording metadata (channels, sampling rate, duration) without analyzing."""
    import neuropilot_eeg_core as npc

    if not file.exists():
        stderr.print(f"[bold red]Error:[/] file not found: {file}")
        raise typer.Exit(EXIT_USAGE)
    try:
        _raw, meta = npc.load_recording(file)
    except (FileNotFoundError, ValueError) as exc:
        stderr.print(f"[bold red]Error:[/] {exc}")
        raise typer.Exit(EXIT_USAGE) from exc

    table = Table(title=f"{file.name} (Research Use Only)")
    table.add_column("Property")
    table.add_column("Value", justify="right")
    table.add_row("Channels", str(meta.info["n_channels"]))
    table.add_row("Sampling rate (Hz)", f"{meta.info['sfreq_hz']:g}")
    table.add_row("Duration (s)", f"{meta.info['duration_s']:g}")
    table.add_row("Channels with positions", str(meta.info["channels_with_positions"]))
    stdout.print(table)


def _print_band_table(bp: Any) -> None:
    table = Table(title="Mean relative band power (across channels)")
    table.add_column("Band")
    table.add_column("Hz", justify="right")
    table.add_column("Mean relative", justify="right")
    for name in bp.band_names:
        fmin, fmax = bp.bands[name]
        mean_rel = float(bp.values(name, "relative").mean())
        table.add_row(name, f"{fmin:g}-{fmax:g}", f"{mean_rel:.3f}")
    stdout.print(table)


if __name__ == "__main__":
    app()
