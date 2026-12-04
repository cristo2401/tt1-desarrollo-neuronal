from pathlib import Path

from galaxy35r1.common import ART as ORIGINAL_ART
from galaxy35r1.common import ROOT as R1ROOT
from galaxy35r1.common import put, verify_freeze

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "artifacts"

__all__ = ["ART", "ORIGINAL_ART", "R1ROOT", "ROOT", "put", "verify_freeze"]
