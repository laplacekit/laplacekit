"""The old home of `KFAC`, `KronStat` and `Fisher`, kept for imports from 1.4 and before.

They live in `laplacekit.kfac` now, and KFAC runs on hessiankit. This module is
removed in 2.0.
"""

from laplacekit.kfac import KFAC, Fisher, KronStat

__all__ = ["KFAC", "Fisher", "KronStat"]
