#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""从一次全库评估的 summary 里数过线因子。门槛只在这里，不改评估结果。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

# 按绝对值筛选，三项方向必须一致。
# RankIC / RankIC IR 用绝对值：负向因子同样过线，名字前加负号。
# RankIC IR 是日频均值/样本标准差，没有年化。
DEFAULT_IC_MIN = 0.02
DEFAULT_ICIR_MIN = 0.20
DEFAULT_MONO_MIN = 0.80

IC_COLUMN = "rank_ic_mean"
ICIR_COLUMN = "rank_ic_ir"
MONO_COLUMN = "mono_score"


@dataclass(frozen=True)
class GateCounts:
    n_factors: int
    n_ic: int
    n_icir: int
    n_mono: int
    n_pass: int
    names: tuple


def pick_newest(
    items: Sequence[Mapping[str, Any]],
    run_id: Optional[str] = None,
    *,
    horizon: int,
    universe: str,
    adjust: str,
    as_of: Optional[str] = None,
    end: Optional[str] = None,
) -> Mapping[str, Any]:
    """按主标签实际可用日期检查评估池，禁止用未来的全库评估做历史初筛。"""
    cutoff = pd.Timestamp(as_of) if as_of else None
    limit = pd.Timestamp(end) if end else None
    ready = []
    for item in items:
        if run_id is not None and item.get("run_id") != run_id:
            continue
        if item.get("horizon") != horizon or item.get("universe") != universe:
            continue
        if item.get("adjust") != adjust or not {"factor_shape", "rank_ic"}.issubset(item.get("metrics") or []):
            continue
        last = pd.to_datetime(item.get("primary_label_end"), errors="coerce")
        signal = pd.to_datetime(item.get("end"), errors="coerce")
        if pd.isna(last) or pd.isna(signal) or last < signal:
            continue
        if (cutoff is not None and last > cutoff) or (limit is not None and signal > limit):
            continue
        if _has_summary(item):
            ready.append(item)
    if not ready:
        raise FileNotFoundError(
            f"没有兼容的全库评估 {run_id or ''}（{universe}, horizon={horizon}, "
            f"adjust={adjust}, 行情截至 {as_of or '最新'}）。请重跑含 factor_shape 的评估，"
            "或用 --no-eval-pool 跳过初筛"
        )
    return max(ready, key=lambda item: str(item.get("computed_at") or ""))


def screen_frame(
    frame: pd.DataFrame,
    *,
    ic_min: float = DEFAULT_IC_MIN,
    icir_min: float = DEFAULT_ICIR_MIN,
    mono_min: float = DEFAULT_MONO_MIN,
) -> GateCounts:
    missing = [name for name in (IC_COLUMN, ICIR_COLUMN, MONO_COLUMN, "factor_name") if name not in frame.columns]
    if missing:
        raise ValueError("评估 summary 缺少列: " + ", ".join(missing))
    ic = pd.to_numeric(frame[IC_COLUMN], errors="coerce")
    icir = pd.to_numeric(frame[ICIR_COLUMN], errors="coerce")
    mono = pd.to_numeric(frame[MONO_COLUMN], errors="coerce")
    if any(not np.isfinite(v) or v < 0 for v in (ic_min, icir_min, mono_min)):
        raise ValueError("初筛阈值必须是非负有限数")
    ok_ic = np.isfinite(ic) & (ic.abs() >= ic_min)
    ok_icir = np.isfinite(icir) & (icir.abs() >= icir_min)
    ok_mono = np.isfinite(mono) & (mono.abs() >= mono_min)
    aligned = (np.sign(ic) == np.sign(icir)) & (np.sign(ic) == np.sign(mono)) & (ic != 0)
    passed = frame.loc[ok_ic & ok_icir & ok_mono & aligned, ["factor_name", IC_COLUMN]].copy()
    passed["_abs_icir"] = icir.loc[passed.index].abs()
    passed = passed.sort_values("_abs_icir", ascending=False)
    names = tuple(
        _signed_name(str(name), float(value))
        for name, value in zip(passed["factor_name"], passed[IC_COLUMN])
    )
    return GateCounts(
        n_factors=int(len(frame)),
        n_ic=int(ok_ic.sum()),
        n_icir=int(ok_icir.sum()),
        n_mono=int(ok_mono.sum()),
        n_pass=int(len(names)),
        names=names,
    )


def unsigned_names(names: Sequence[str]) -> list:
    """去掉评估方向前缀，留给组合搜索自己选正负。"""
    out = []
    seen = set()
    for token in names:
        text = str(token).strip()
        if text.startswith("-"):
            text = text[1:]
        if not text or text in seen:
            continue
        seen.add(text)
        out.append(text)
    return out


def load_passing_names(
    run_id: Optional[str] = None,
    *,
    horizon: int,
    universe: str,
    adjust: str,
    as_of: Optional[str] = None,
    end: Optional[str] = None,
    ic_min: float = DEFAULT_IC_MIN,
    icir_min: float = DEFAULT_ICIR_MIN,
    mono_min: float = DEFAULT_MONO_MIN,
):
    """返回 (评估元信息, 过线因子名)。方向不锁死。"""
    from FactorEvaluates.batch.batch_result_writer import read_table
    from FactorEvaluates.query.datasets import list_datasets

    chosen = pick_newest(
        list_datasets(), run_id, horizon=horizon, universe=universe, adjust=adjust,
        as_of=as_of, end=end,
    )
    frame = read_table(Path(chosen["path"]) / "summary" / "summary.parquet")
    counts = screen_frame(frame, ic_min=ic_min, icir_min=icir_min, mono_min=mono_min)
    return chosen, unsigned_names(counts.names)


def _signed_name(name: str, ic: float) -> str:
    if ic < 0:
        return f"-{name}"
    return name


def _has_summary(item: Mapping[str, Any]) -> bool:
    path = item.get("path")
    if not path:
        return False
    return (Path(path) / "summary" / "summary.parquet").is_file()
