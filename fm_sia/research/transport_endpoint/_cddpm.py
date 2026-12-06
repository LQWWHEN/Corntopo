"""Resolve the maintained runtime when the research scripts are invoked directly."""

from pathlib import Path
import sys

CDDPM = Path(__file__).resolve().parents[2] / 'cddpm'
sys.path.insert(0, str(CDDPM))
