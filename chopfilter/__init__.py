"""chopfilter: small, no-lookahead chop filters (ADX, Choppiness Index, Bollinger width)
for gating trading-strategy entries."""
from .filters import ChopFilter, gate_entries, gate_position, indicator, is_choppy
from .indicators import (
    adx,
    bb_width,
    bb_width_percentile,
    choppiness_index,
    true_range,
    wilder_smooth,
)

__version__ = "0.1.0"

__all__ = [
    "ChopFilter",
    "is_choppy",
    "indicator",
    "gate_entries",
    "gate_position",
    "adx",
    "choppiness_index",
    "bb_width",
    "bb_width_percentile",
    "true_range",
    "wilder_smooth",
    "__version__",
]
