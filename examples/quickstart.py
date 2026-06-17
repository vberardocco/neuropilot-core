"""NeuroPilot eeg-core quickstart — run the full pipeline on the sample EDF.

Research Use Only. From the repo root:

    python examples/quickstart.py

Writes a band-power CSV, an alpha topomap PNG, and a Methods paragraph to
``results/quickstart/`` (all regenerable; not committed).

Note: in Fase 2 this becomes the proper `neuropilot` CLI; this script is the
plain-Python demonstration that the engine works end to end from a terminal.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import neuropilot_eeg_core as npc

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_EDF = REPO_ROOT / "examples" / "eegbci" / "S001R01.edf"


def main(argv: list[str]) -> int:
    edf = Path(argv[1]) if len(argv) > 1 else SAMPLE_EDF
    out_dir = Path(argv[2]) if len(argv) > 2 else REPO_ROOT / "results" / "quickstart"
    out_dir.mkdir(parents=True, exist_ok=True)

    if not edf.exists():
        print(f"ERROR: sample EDF not found at {edf}", file=sys.stderr)
        return 2

    print(f"Loading {edf.name} ...")
    raw, m_load = npc.load_recording(edf)
    print(
        f"  {m_load.info['n_channels']} channels, "
        f"{m_load.info['sfreq_hz']} Hz, {m_load.info['duration_s']} s"
    )

    # PhysioNet EEGBCI is US mains -> notch at 60 Hz.
    raw, m_pre = npc.preprocess(raw, notch_freqs=60)
    print(f"  bad channels: {m_pre.info['bad_channels'] or 'none'}")

    bp, m_bp = npc.compute_band_power(raw)

    # --- band power CSV ---
    csv_path = out_dir / "band_power.csv"
    records = bp.as_records()
    with csv_path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)
    print(f"  wrote {csv_path.relative_to(REPO_ROOT)}")

    # --- alpha topomap PNG ---
    png_path = out_dir / "alpha_topomap.png"
    _, m_fig = npc.plot_topomap(bp, raw.info, band="alpha", out_path=png_path)
    print(f"  wrote {png_path.relative_to(REPO_ROOT)}")

    # --- Methods paragraph ---
    report = npc.generate_methods(
        [m_load, m_pre, m_bp, m_fig], extra_citations=["physionet", "eegbci"]
    )
    methods_path = out_dir / "methods.txt"
    methods_path.write_text(report.full_report() + "\n")
    print(f"  wrote {methods_path.relative_to(REPO_ROOT)}\n")

    print("=== METHODS ===")
    print(report.text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
