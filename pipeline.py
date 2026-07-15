"""Thin entrypoint shim.

The COLLATE-PA pipeline now lives in the ``collate_pa`` package. This file is
kept so the historical ``python pipeline.py`` command continues to work; it just
delegates to :func:`collate_pa.pipeline.main`.
"""

from collate_pa.pipeline import main

if __name__ == "__main__":
    main()
