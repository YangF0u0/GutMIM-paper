from __future__ import annotations
import math
from typing import Mapping
import numpy as np

def relative_share_response(full: Mapping[str, float], retained: Mapping[str, float], target: str, retained_members: list[str]) -> tuple[float, float, float, str]:
    """Compute d = (u - v) / (u + v) after reclosing over retained members R."""
    if target not in retained_members:
        return (math.nan, math.nan, math.nan, 'target_not_in_retained_members')
    full_values = np.asarray([full.get(code, math.nan) for code in retained_members], dtype=float)
    retained_values = np.asarray([retained.get(code, math.nan) for code in retained_members], dtype=float)
    if not np.isfinite(full_values).all() or not np.isfinite(retained_values).all():
        return (math.nan, math.nan, math.nan, 'nonfinite_retained_prediction')
    if (full_values < 0).any() or (retained_values < 0).any():
        return (math.nan, math.nan, math.nan, 'negative_retained_prediction')
    full_denominator = float(full_values.sum())
    retained_denominator = float(retained_values.sum())
    if not math.isfinite(full_denominator) or full_denominator <= 0:
        return (math.nan, math.nan, math.nan, 'invalid_full_reclosure_denominator')
    if not math.isfinite(retained_denominator) or retained_denominator <= 0:
        return (math.nan, math.nan, math.nan, 'invalid_retained_reclosure_denominator')
    u = float(full[target]) / full_denominator
    v = float(retained[target]) / retained_denominator
    total = u + v
    if not math.isfinite(total) or total <= 0:
        return (u, v, math.nan, 'both_reclosed_target_shares_zero')
    score = (u - v) / total
    if not math.isfinite(score):
        return (u, v, math.nan, 'nonfinite_relative_share_response')
    return (u, v, score, '')
