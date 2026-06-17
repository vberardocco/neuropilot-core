# Contributing to neuropilot-core

Thanks for your interest! This repo holds the open-source EEG engine
(`neuropilot-eeg-core`) and CLI (`neuropilot`). **Research Use Only.**

## Setup

```bash
uv venv
uv pip install -e packages/eeg-core -e packages/cli pytest
```

## Before opening a PR

```bash
uv run pytest          # tests must pass (deterministic, on the bundled sample)
uvx ruff check .       # lint
uvx black --check .    # formatting
```

CI runs the same checks on every push and pull request.

## Guidelines

- **Scientific correctness is the product.** New analysis functions should run real
  MNE/SciPy code, return `(result, metadata)` (parameters + library versions), add a
  Methods sentence, and cite the relevant reference.
- Keep functions composable and add a focused test on the sample recording.
- No diagnostic/clinical claims (Research Use Only).

## Reporting issues

Open a GitHub issue with the recording type, the steps, and the full error/traceback.
Please don't attach real patient data.
