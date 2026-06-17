# `neuropilot-cli`

Command-line interface for NeuroPilot EEG analysis. **Research Use Only** — not a
medical device, no diagnostic or clinical claims.

A thin, honest wrapper over [`neuropilot-eeg-core`](../eeg-core): it runs the real
MNE pipeline and writes **reproducible** artifacts. No numbers are invented —
everything comes from executing the engine.

## Install

```bash
# from the repo root, with uv (recommended)
uv pip install -e packages/eeg-core -e packages/cli
# this exposes the `neuropilot` command
```

## Usage

Analyze an EEG file end to end — no Python required:

```bash
neuropilot run recording.edf --analysis band_power --out ./results --notch 60
```

Try it on the bundled sample:

```bash
neuropilot run examples/eegbci/S001R01.edf --out ./results --notch 60
```

This writes to `./results/`:

| File | Contents |
| --- | --- |
| `band_power.csv` | Absolute (V²) and relative band power per channel |
| `topomap_<band>_relative.png` | One scalp topomap per band (delta…gamma) |
| `methods.txt` | Auto-generated "Methods" paragraph + citations |
| `run_metadata.json` | Full reproducibility record: params, library versions, citations, values |

Inspect a recording without analyzing it:

```bash
neuropilot info recording.edf
```

### Options for `run`

| Option | Default | Meaning |
| --- | --- | --- |
| `--analysis, -a` | `band_power` | Analysis to run |
| `--out, -o` | `results` | Output directory |
| `--notch` | _(none)_ | Line-noise notch (e.g. `50` EU, `60` US) |
| `--l-freq` / `--h-freq` | `1.0` / `40.0` | Band-pass edges (Hz) |
| `--reference` | `average` | EEG reference |
| `--band` | `all` | Band to plot (a band name or `all`) |
| `--format` | `png` | Figure format (`png` or `svg`) |

### Exit codes

`0` success · `2` input/usage error (missing file, unknown band) · `1` unexpected error.

## License

Apache-2.0 (open source).
