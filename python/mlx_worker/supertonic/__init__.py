"""Supertonic 3 text-to-speech on MLX.

Adapted from ``supertonic-3-mlx`` (Copyright 2026 Olivier Dupont, Apache-2.0,
see ``LICENSE.supertonic-3-mlx``) and corrected against the network graph
published by Supertone. ADR 0019 lists the differences.
"""

from __future__ import annotations

from .engine import SupertonicEngine, load_supertonic_engine

__all__ = ["SupertonicEngine", "load_supertonic_engine"]
