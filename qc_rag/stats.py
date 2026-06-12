"""
QC-RAG Stats Tracker
====================
Tracks accept / reject signals per (brand, source) pair and exposes
adaptive similarity thresholds so the system grows smarter over time.

Storage: QC-RAG-Stats.json, saved next to the reference CSV.
"""

import json
import os
from typing import Dict, Tuple

# How much to shift the threshold on each accept / reject
_ACCEPT_NUDGE = -0.005   # lower threshold → be more willing to reuse
_REJECT_NUDGE = +0.010   # raise threshold → be more conservative

# Absolute clamp range
_THRESHOLD_MIN = 0.55
_THRESHOLD_MAX = 0.85

# Weight-decay factor applied to old counts so recent behaviour matters more
_DECAY = 0.92


def stats_path(reference_path: str) -> str:
    directory = os.path.dirname(os.path.abspath(reference_path))
    return os.path.join(directory, "QC-RAG-Stats.json")


class StatsTracker:
    """
    Tracks annotation quality signals per key and adapts RAG thresholds.

    The internal data structure is:
        {
          "thresholds": {"brand::source": 0.67, ...},
          "counts": {"brand::source": {"accepts": N, "rejects": M}, ...}
        }
    """

    def __init__(self, reference_path: str) -> None:
        self.path = stats_path(reference_path)
        self._thresholds: Dict[str, float] = {}
        self._counts: Dict[str, Dict[str, float]] = {}
        self._load()

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def record_accept(self, brand: str, source: str) -> None:
        """Call when the user clicks 'Accept & Learn'."""
        key = self._key(brand, source)
        self._counts.setdefault(key, {"accepts": 0.0, "rejects": 0.0})
        self._counts[key]["accepts"] = (
            self._counts[key]["accepts"] * _DECAY + 1.0
        )
        self._adjust(key, _ACCEPT_NUDGE)
        self._save()

    def record_reject(self, brand: str, source: str) -> None:
        """Call when the user clicks 'Reject & Correct'."""
        key = self._key(brand, source)
        self._counts.setdefault(key, {"accepts": 0.0, "rejects": 0.0})
        self._counts[key]["rejects"] = (
            self._counts[key]["rejects"] * _DECAY + 1.0
        )
        self._adjust(key, _REJECT_NUDGE)
        self._save()

    def adaptive_threshold(
        self,
        brand: str,
        source: str,
        base: float = 0.670,
    ) -> float:
        """Return an adapted similarity threshold for this (brand, source) pair."""
        key = self._key(brand, source)
        return self._thresholds.get(key, base)

    def summary(self) -> Dict[str, object]:
        """Return a human-readable summary dict for the health endpoint."""
        return {
            "thresholds": dict(self._thresholds),
            "counts": {k: dict(v) for k, v in self._counts.items()},
        }

    # ------------------------------------------------------------------ #
    # Internal helpers
    # ------------------------------------------------------------------ #

    @staticmethod
    def _key(brand: str, source: str) -> str:
        return f"{brand or '__all__'}::{source or '__any__'}"

    def _adjust(self, key: str, delta: float) -> None:
        current = self._thresholds.get(key, 0.670)
        self._thresholds[key] = max(
            _THRESHOLD_MIN, min(_THRESHOLD_MAX, current + delta)
        )

    def _load(self) -> None:
        if not os.path.exists(self.path):
            return
        try:
            with open(self.path, encoding="utf-8") as fh:
                data = json.load(fh)
            self._thresholds = {str(k): float(v) for k, v in data.get("thresholds", {}).items()}
            self._counts = {
                str(k): {str(ck): float(cv) for ck, cv in v.items()}
                for k, v in data.get("counts", {}).items()
            }
        except Exception:
            self._thresholds = {}
            self._counts = {}

    def _save(self) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        tmp = self.path + ".tmp"
        try:
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(
                    {"thresholds": self._thresholds, "counts": self._counts},
                    fh,
                    ensure_ascii=False,
                    indent=2,
                )
            os.replace(tmp, self.path)
        except Exception:
            if os.path.exists(tmp):
                os.unlink(tmp)
