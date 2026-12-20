#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""icir / lgbm 共用的因子列表解析与截面标准化。"""

from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np

from FactorPreprocess.cs import zscore as cross_section_z

FactorLeg = Tuple[str, float]

DEFAULT_LOOKBACK = 60
DEFAULT_HORIZON = 5


def parse_factor_list(text: str) -> List[FactorLeg]:
    """解析 'a,b,-c' → [('a',1),('b',1),('c',-1)]。"""
    raw = str(text or "").strip()
    if not raw:
        raise ValueError("需要至少一个因子，例如 --factor a,b,c")
    legs: List[FactorLeg] = []
    seen = set()
    for token in raw.split(","):
        item = token.strip()
        if not item:
            continue
        sign = 1.0
        if item.startswith("-"):
            sign = -1.0
            item = item[1:].strip()
        elif item.startswith("+"):
            item = item[1:].strip()
        if not item:
            raise ValueError(f"无效因子项: {token!r}")
        if item in seen:
            raise ValueError(f"重复因子: {item}")
        seen.add(item)
        legs.append((item, sign))
    if not legs:
        raise ValueError("需要至少一个因子，例如 --factor a,b,c")
    return legs


def equal_weight_scores(
    panels: Sequence[np.ndarray],
    signs: Sequence[float],
    universe: np.ndarray,
) -> np.ndarray:
    """各因子截面 z 后等权 nanmean。"""
    if not panels:
        return np.full(universe.shape, np.nan, dtype=np.float64)
    count = np.zeros(universe.shape, dtype=np.int32)
    total = np.zeros(universe.shape, dtype=np.float64)
    for panel, sign in zip(panels, signs):
        z = cross_section_z(np.asarray(panel, dtype=np.float64) * float(sign), universe)
        valid = np.isfinite(z)
        count += valid
        np.add(total, z, where=valid, out=total)
    score = np.full(universe.shape, np.nan, dtype=np.float64)
    ok = count > 0
    score[ok] = total[ok] / count[ok]
    return score


def top_indices(values, eligible, count):
    """Select within the day's eligible symbols, independent of never-eligible columns."""
    candidates = np.flatnonzero(eligible)
    k = min(count, len(candidates))
    if k <= 0:
        return candidates[:0]
    return candidates[np.argpartition(values[candidates], -k)[-k:]]
