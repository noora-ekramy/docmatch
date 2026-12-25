from __future__ import annotations

import math


def wilson(right: int, n: int, z: float = 1.96) -> tuple[float, float] | None:
    """95% interval for a share; unlike right/n it doesn't claim certainty at 100%."""
    if not n:
        return None
    p = right / n
    middle = p + z * z / (2 * n)
    spread = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    scale = 1 + z * z / n
    return max(0.0, (middle - spread) / scale), min(1.0, (middle + spread) / scale)
