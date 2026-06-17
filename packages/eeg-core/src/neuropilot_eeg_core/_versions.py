"""Capture library versions so every analysis step is reproducible.

The exact versions of the scientific libraries are recorded in each step's
metadata. This is what lets NeuroPilot say "this number came from MNE x.y on
NumPy a.b" in the generated Methods paragraph.
"""

from __future__ import annotations

import importlib.metadata
import platform

# Libraries whose versions matter for reproducing a numerical result.
_TRACKED: tuple[str, ...] = ("mne", "numpy", "scipy", "matplotlib")


def library_versions(*names: str) -> dict[str, str]:
    """Return ``{library: version}`` for the given names (defaults to the tracked set).

    Always includes the Python version under the ``"python"`` key.
    """
    names = names or _TRACKED
    versions: dict[str, str] = {"python": platform.python_version()}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            try:
                module = __import__(name)
                versions[name] = getattr(module, "__version__", "unknown")
            except Exception:  # noqa: BLE001 - version capture must never crash a run
                versions[name] = "unknown"
    return versions
