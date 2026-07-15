"""Matplotlib bootstrap.

Import this module *before* importing ``matplotlib.pyplot`` anywhere in the
package. It sets ``MPLCONFIGDIR`` to a writable location inside the output
directory and forces the non-interactive ``Agg`` backend, then re-exports
``plt`` for convenience.
"""

from __future__ import annotations

import os
from pathlib import Path

_MPL_CONFIG_DIR = Path("collate_pa_real_outputs") / ".matplotlib"
_MPL_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_MPL_CONFIG_DIR))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402  (must follow backend selection)

__all__ = ["plt", "matplotlib"]
