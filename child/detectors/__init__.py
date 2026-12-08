"""Registry of the base OOD detectors."""

from child.detectors.base import Detector, score_loader
from child.detectors.cache import load_cached_oodd
from child.detectors.posthoc import ASH, CADRef, Energy, LogitGap, MaxLogit, MSP, ReAct
from child.detectors.tta import OnlineRTL

DETECTORS = {
    cls.name: cls for cls in
    (MaxLogit, MSP, Energy, LogitGap, ReAct, ASH, CADRef, OnlineRTL)
}

#: scores that are read from pre-computed caches instead of a forward pass
CACHED_SCORES = ("OODD",)

SCORE_CHOICES = tuple(DETECTORS) + CACHED_SCORES


def build_detector(name):
    """Instantiate the detector registered under ``name``."""
    if name not in DETECTORS:
        raise ValueError(f"Unknown detector '{name}', available: {sorted(DETECTORS)}")
    return DETECTORS[name]()


__all__ = [
    "ASH", "CADRef", "CACHED_SCORES", "DETECTORS", "Detector", "Energy", "LogitGap",
    "MaxLogit", "MSP", "OnlineRTL", "ReAct", "SCORE_CHOICES", "build_detector",
    "load_cached_oodd", "score_loader",
]
