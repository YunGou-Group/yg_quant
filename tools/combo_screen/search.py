#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""从费后多头种子池随机抽一个起点，再按残差费后 RankIC 贪心加因子。

默认一次只长一条组合。起点从种子池里有放回抽取，其余因子的尝试顺序随机。
因子先做截面去极值和等权 z-score。候选因子再对当前组合里的全部已有因子一起做
截面回归，残差的费后 RankIC 过线才加入。设置了 ICIR 门槛时，残差 ICIR 也要过线。
加入后立刻进入后续候选所面对的组合。
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Dict, Mapping, Optional, Sequence

import numpy as np

from trading_costs import BUY_RATE, ROUND_TRIP_BPS

from .metrics import both_after_cost_means, long_book, preprocess_factor, residualize_on


@dataclass(frozen=True)
class ScreenConfig:
    n_quantiles: int = 10
    min_per_bin: int = 10
    min_obs: int = 20
    min_ic_days: int = 20
    min_return_days: int = 20
    cost_bps: float = ROUND_TRIP_BPS
    buy_rate: float = BUY_RATE
    seed_min: float = 0.0
    ic_min: float = 0.0
    icir_min: Optional[float] = None
    rounds: int = 1
    seed: int = 0

    def __post_init__(self) -> None:
        if int(self.n_quantiles) < 2:
            raise ValueError("分层组数至少为 2")
        if int(self.min_per_bin) < 1:
            raise ValueError("每组最少股票数至少为 1")
        if int(self.min_obs) < 3:
            raise ValueError("RankIC 最少股票数至少为 3")
        if int(self.min_ic_days) < 1 or int(self.min_return_days) < 1:
            raise ValueError("有效天数至少为 1")
        if int(self.rounds) < 1:
            raise ValueError("探索轮数至少为 1")
        if any(not np.isfinite(rate) or rate < 0 for rate in (self.cost_bps, self.buy_rate)):
            raise ValueError("费率必须是非负有限数")
        if not np.isfinite(self.seed_min) or not np.isfinite(self.ic_min):
            raise ValueError("收益门槛和 IC 门槛必须是有限数")
        if self.icir_min is not None and not np.isfinite(self.icir_min):
            raise ValueError("ICIR 门槛必须是有限数")


@dataclass
class Admission:
    name: str
    residual_ic: float


@dataclass
class RoundResult:
    start: str
    seed_return: float
    names: list
    signs: list = field(default_factory=list)
    admissions: list = field(default_factory=list)


@dataclass
class SearchResult:
    seeds: Dict[str, float]
    rounds: list
    seed_signs: Dict[str, float] = field(default_factory=dict)


def format_factor_leg(name: str, sign: float) -> str:
    """策略命令行里的一项。反向因子写成 ``-name``。"""
    text = str(name).strip()
    if float(sign) < 0:
        return f"-{text}"
    return text


def seed_pool(
    panels: Mapping[str, np.ndarray],
    forward: np.ndarray,
    cfg: ScreenConfig,
) -> tuple[Dict[str, float], Dict[str, float]]:
    """费后多头收益严格高于 seed_min 的因子，以及它该用的符号。

    正向、反向都算一遍多头。收益更高的那个方向留下；打成平手时用正向。
    """
    found: Dict[str, float] = {}
    signs: Dict[str, float] = {}
    for name, panel in panels.items():
        value, sign = long_orientation(panel, forward, cfg)
        if np.isfinite(value) and value > float(cfg.seed_min):
            found[str(name)] = float(value)
            signs[str(name)] = float(sign)
    return found, signs


def long_orientation(panel: np.ndarray, forward: np.ndarray, cfg: ScreenConfig) -> tuple[float, float]:
    """返回收益更好的方向 ``(费后多头, 符号)``。两边都没有有效收益时符号为 +1。

    比较的是去极值并 z-score 之后的因子。反向就是这份标准化结果取负。
    """
    values = preprocess_factor(panel)
    pos = _mean_long(values, forward, cfg)
    neg = _mean_long(-values, forward, cfg)
    if np.isfinite(pos) and (not np.isfinite(neg) or float(pos) >= float(neg)):
        return float(pos), 1.0
    if np.isfinite(neg):
        return float(neg), -1.0
    return float("nan"), 1.0


def _mean_long(panel: np.ndarray, forward: np.ndarray, cfg: ScreenConfig) -> float:
    book = long_book(
        panel,
        forward,
        n_quantiles=cfg.n_quantiles,
        min_per_bin=cfg.min_per_bin,
        cost_bps=cfg.cost_bps,
        buy_rate=cfg.buy_rate,
    )
    return book.mean_net(cfg.min_return_days)


def grow_combination(
    start: str,
    order: Sequence[str],
    panels: Mapping[str, np.ndarray],
    forward: np.ndarray,
    cfg: ScreenConfig,
    *,
    seed_return: float = float("nan"),
) -> RoundResult:
    """按给定顺序尝试加因子。``order`` 里已在组合中的名字会跳过。"""
    if start not in panels:
        raise KeyError(f"起点因子不在池中: {start}")
    _value, start_sign = long_orientation(panels[start], forward, cfg)

    def read(name: str):
        try:
            return panels[name]
        except KeyError as exc:
            raise KeyError(f"候选因子不在池中: {name}") from exc

    return _grow_streaming(
        start,
        order,
        read,
        forward,
        cfg,
        seed_return=seed_return,
        start_sign=start_sign,
    )


def search_combinations(
    panels: Mapping[str, np.ndarray],
    forward: np.ndarray,
    cfg: ScreenConfig,
    rng: Optional[np.random.Generator] = None,
) -> SearchResult:
    """随机探索。种子池为空时不产生组合。默认一轮，只长一条。"""
    if not panels:
        raise ValueError("因子池为空")

    def read(name: str):
        try:
            return panels[name]
        except KeyError as exc:
            raise KeyError(f"候选因子不在池中: {name}") from exc

    return explore([str(name) for name in panels], read, forward, cfg, rng=rng)


def explore(
    names: Sequence[str],
    read,
    forward: np.ndarray,
    cfg: ScreenConfig,
    rng: Optional[np.random.Generator] = None,
    *,
    drop_empty: bool = False,
    dropped: Optional[list] = None,
    progress=None,
    workers: int = 1,
) -> SearchResult:
    """从 ``read`` 逐个取因子。空因子可跳过，组合里的因子才保留。

    种子打分彼此独立，``workers`` 大于 1 时用线程并行。生长时也按这个线程数
    同时试一批候选；这一批都对着同一个组合。按原顺序提交，一旦有因子加入，
    后面还没提交的候选作废，对着新组合重算。
    """
    if not names:
        raise ValueError("因子池为空")
    fwd = np.asarray(forward, dtype=np.float64)
    if fwd.ndim != 2:
        raise ValueError("远期收益必须是 (日期, 股票)")
    seeds: Dict[str, float] = {}
    seed_signs: Dict[str, float] = {}
    kept: list = []
    total = len(names)
    ordered = [str(name) for name in names]

    def score(name: str):
        panel = np.asarray(read(name))
        if panel.shape != fwd.shape:
            raise ValueError(f"因子 {name} 形状 {panel.shape} 与远期收益 {fwd.shape} 不一致")
        if drop_empty and not np.isfinite(panel).any():
            return name, True, float("nan"), 1.0
        value, sign = long_orientation(panel, fwd, cfg)
        if not np.isfinite(value):
            value = float("nan")
        return name, False, float(value), float(sign)

    def accept(index: int, name: str, empty: bool, value: float, sign: float) -> None:
        if empty:
            if dropped is not None:
                dropped.append(name)
        else:
            kept.append(name)
            if np.isfinite(value) and value > float(cfg.seed_min):
                seeds[name] = float(value)
                seed_signs[name] = float(sign)
        if progress is not None:
            progress("seed", index, total)

    pool_size = max(1, int(workers))
    if pool_size > 1 and total > 1:
        with ThreadPoolExecutor(max_workers=pool_size) as pool:
            for index, (name, empty, value, sign) in enumerate(pool.map(score, ordered), start=1):
                accept(index, name, empty, value, sign)
    else:
        for index, name in enumerate(ordered, start=1):
            accept(index, *score(name))
    if not seeds:
        return SearchResult(seeds={}, rounds=[], seed_signs={})
    draw = rng if rng is not None else np.random.default_rng(int(cfg.seed))
    seed_names = list(seeds)
    rounds = []
    for _ in range(int(cfg.rounds)):
        start = str(draw.choice(seed_names))
        order = [name for name in kept if name != start]
        draw.shuffle(order)
        rounds.append(
            _grow_streaming(
                start,
                order,
                read,
                fwd,
                cfg,
                seed_return=seeds[start],
                progress=progress,
                start_sign=seed_signs[start],
                workers=workers,
            )
        )
    return SearchResult(seeds=seeds, rounds=rounds, seed_signs=seed_signs)


def _grow_streaming(
    start: str,
    order: Sequence[str],
    read,
    forward: np.ndarray,
    cfg: ScreenConfig,
    *,
    seed_return: float,
    progress=None,
    start_sign: float = 1.0,
    workers: int = 1,
) -> RoundResult:
    """只把已经加入组合的因子留在内存里，存的是带符号的方向。"""
    raw_start = preprocess_factor(read(start))
    raw_start *= float(start_sign)
    held = {str(start): raw_start}
    combo = [str(start)]
    signs = [float(start_sign)]
    admissions = []
    pending = [str(name) for name in order]
    total = len(pending)
    pool_size = max(1, int(workers))

    def commit(index: int, name: str, raw, chosen) -> bool:
        if name not in held and chosen is not None:
            sign, residual_ic = chosen
            raw *= float(sign)
            held[name] = raw
            combo.append(name)
            signs.append(float(sign))
            admissions.append(Admission(name=name, residual_ic=float(residual_ic)))
            admitted = True
        else:
            admitted = False
        if progress is not None:
            progress("grow", index, total)
        return admitted

    if pool_size == 1 or total <= 1:
        for index, name in enumerate(pending, start=1):
            if name in held:
                commit(index, name, None, None)
                continue
            raw = preprocess_factor(read(name))
            chosen = _choose_direction(raw, combo, held, forward, cfg)
            commit(index, name, raw, chosen)
    else:
        with ThreadPoolExecutor(max_workers=pool_size) as pool:
            cursor = 0
            while cursor < total:
                width = min(pool_size, total - cursor)
                batch = pending[cursor : cursor + width]
                combo_now = tuple(combo)
                held_now = dict(held)
                evaluated = list(
                    pool.map(
                        _score_against,
                        batch,
                        [combo_now] * width,
                        [held_now] * width,
                        [read] * width,
                        [forward] * width,
                        [cfg] * width,
                    )
                )
                for offset, (raw, chosen) in enumerate(evaluated):
                    if commit(cursor + offset + 1, batch[offset], raw, chosen):
                        cursor += offset + 1
                        break
                else:
                    cursor += width
                del evaluated, raw
    return RoundResult(
        start=str(start),
        seed_return=float(seed_return),
        names=combo,
        signs=signs,
        admissions=admissions,
    )


def _score_against(name, combo, held, read, forward, cfg):
    """对一份固定的组合给候选打分。组合在这批计算期间不变。"""
    raw = preprocess_factor(read(name))
    return raw, _choose_direction(raw, combo, held, forward, cfg)


def _choose_direction(
    raw: np.ndarray,
    combo: Sequence[str],
    held: Mapping[str, np.ndarray],
    forward: np.ndarray,
    cfg: ScreenConfig,
) -> Optional[tuple]:
    """选一个符号，使对当前组合整体的残差费后 RankIC 过线。

    配置了 ``icir_min`` 时，同一条残差的 ICIR 也要严格高于该值。
    """
    kwargs = dict(
        n_quantiles=cfg.n_quantiles,
        min_per_bin=cfg.min_per_bin,
        min_obs=cfg.min_obs,
        min_days=cfg.min_ic_days,
        ic_min=cfg.ic_min,
        icir_min=cfg.icir_min,
        cost_bps=cfg.cost_bps,
        buy_rate=cfg.buy_rate,
    )
    resid = residualize_on(raw, [held[str(name)] for name in combo])
    (pos_ok, pos_mean), (neg_ok, neg_mean) = both_after_cost_means(resid, forward, **kwargs)
    if pos_ok and (not neg_ok or float(pos_mean) >= float(neg_mean)):
        return 1.0, float(pos_mean)
    if neg_ok:
        return -1.0, float(neg_mean)
    return None

