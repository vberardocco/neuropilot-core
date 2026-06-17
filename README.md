<!-- markdownlint-disable -->
<div align="center">

# 🧠 NeuroPilot — core

**The open-source engine behind [NeuroPilot](https://neuropilot-web.vercel.app):
an AI copilot for EEG research.** This repository holds the reusable EEG analysis
engine (`neuropilot-eeg-core`, built on [MNE-Python](https://mne.tools)) and the
`neuropilot` command-line tool. Every analysis returns publishable figures, the
**reproducible Python code**, and a **"Methods"** paragraph with parameters, library
versions, and citations.

[![CI](https://github.com/vberardocco/neuropilot-core/actions/workflows/ci.yml/badge.svg)](https://github.com/vberardocco/neuropilot-core/actions/workflows/ci.yml)
&nbsp;![Python 3.11](https://img.shields.io/badge/python-3.11-blue)
&nbsp;![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-green)

[**▶ Live demo**](https://neuropilot-web.vercel.app) · [User guide](docs/user-guide.md) · [EEG metrics reference](docs/eeg-metrics.md)

> ⚠️ **Research Use Only (RUO).** Not a medical device. No diagnostic or clinical claims.

</div>

---

## Why it's different

- **Real execution, never hallucinated numbers.** This engine runs actual MNE/SciPy
  code; every figure and metric is a real output. The full product layers an LLM on
  top that only *chooses* which of these tools to run — the numbers always come from
  here.
- **Reproducible by design.** Each function returns `(result, metadata)` capturing
  parameters + library versions, so runs are deterministic and the Methods paragraph
  is generated from what actually executed.

<div align="center">
<table>
<tr>
<td align="center"><img src="docs/img/alpha_topomap.png" width="300"><br><sub>Alpha-band topography</sub></td>
<td align="center"><img src="docs/img/psd.png" width="340"><br><sub>Power spectral density</sub></td>
</tr>
</table>
<sub>Real outputs from the bundled PhysioNet sample.</sub>
</div>

## What's in here

- **`packages/eeg-core`** — the engine: load EDF/BDF/FIF, filtering, resampling, robust
  bad-channel detection + interpolation, re-referencing, **ICA artifact removal**,
  Welch PSD + band power, **individual alpha frequency**, topomaps, **epoching + ERP
  averaging**, **Morlet time-frequency**, Methods generation + QC report.
- **`packages/cli`** — `neuropilot run …`, a terminal wrapper that saves CSV + figures
  + Methods + a reproducibility JSON.
- **`examples`** — a small, license-clean PhysioNet sample + a quickstart.
- **`docs`** — user guide and an EEG metrics reference with scientific citations.

> The web copilot, backend, and account/billing layer are part of the full product
> (source-available, not in this repo). Try them at the
> [live demo](https://neuropilot-web.vercel.app).

## Install & quick start

```bash
# recommended: uv (https://docs.astral.sh/uv/)
uv venv && uv pip install -e packages/eeg-core -e packages/cli

# CLI — analyze a recording end to end (no Python needed)
neuropilot run examples/eegbci/S001R01.edf --out ./results --notch 60
#  -> band_power.csv, topomaps (PNG), methods.txt, run_metadata.json
```

```python
# Library
import neuropilot_eeg_core as npc

raw, m1 = npc.load_recording("examples/eegbci/S001R01.edf")
raw, m2 = npc.preprocess(raw, notch_freqs=60)
bp, m3 = npc.compute_band_power(raw)
fig, m4 = npc.plot_topomap(bp, raw.info, band="alpha", out_path="alpha.png")
print(npc.generate_methods([m1, m2, m3, m4]).full_report())
```

## Develop & test

```bash
uv sync
uv run pytest          # deterministic tests on the bundled sample
uvx ruff check . && uvx black --check .
```

See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

**Apache-2.0** (see [LICENSE](LICENSE)).

## Research Use Only

For research and education only. Not a medical device; not for diagnosis, treatment,
or any decision about an individual patient.
