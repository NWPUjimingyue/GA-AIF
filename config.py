"""Locations used by every script of the repository.

All experiment, figure and demo scripts read and write files through these
paths, so the repository can be moved freely. The results directory can be
redirected with the environment variable ``GAAIF_RESULTS``, for example to a
larger disk (the full pipeline writes about 550 MB).
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = Path(os.environ.get("GAAIF_RESULTS", ROOT / "results"))   # generated data and results
ASSETS = ROOT / "assets"                                              # small pretrained files for the demo
PAPER = Path(os.environ.get("GAAIF_PAPER", ROOT / "paper"))            # LaTeX sources of the manuscript
PAPER_FIGS = PAPER / "figs"                                           # vector figures included by the paper
PREVIEW = ROOT / "figures" / "preview"                                # PNG previews of the figures


def results(*parts):
    """Path inside the results directory; creates the parent directory."""
    p = RESULTS.joinpath(*parts)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p
