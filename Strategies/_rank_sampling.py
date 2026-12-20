"""Cross-sectional LambdaRank sampling, independent of date selection and tree bagging.

抽样看收益排名，标签分档另算。两者都在完整截面上决定，再把标签带到被抽中的行。
"""
from dataclasses import dataclass

import numpy as np

from StrategyEngine.strategy import cli_field

SAMPLING_MODES = ("full", "stratified", "tails", "head")
LABEL_SCHEMES = ("uniform", "head", "binary")
# 512 名额：前 5%、5%～10%、10%～20%、20%～80%、后 20%。
_HEAD_EDGES = (0.0, 0.05, 0.10, 0.20, 0.80, 1.0)
_HEAD_QUOTA = (128, 96, 96, 128, 64)
# 某档人数不够时，空出名额先补给更靠近头部的档，再补给最差的一档。
_HEAD_REFILL = (0, 1, 2, 4, 3)


@dataclass(frozen=True)
class RankOptions:
    sampling: str = "full"
    cap: int = 512
    jobs: int = 4
    label: str = "uniform"

    def __post_init__(self):
        if self.sampling not in SAMPLING_MODES:
            raise ValueError("rank_sampling 必须为 full、stratified、tails 或 head")
        if self.label not in LABEL_SCHEMES:
            raise ValueError("rank_label 必须为 uniform、head 或 binary")
        if self.cap < 5 or self.jobs < 1:
            raise ValueError("group_cap 至少为 5，n_jobs 必须为正整数")

    @classmethod
    def from_args(cls, args):
        def get(key, default):
            value = getattr(args, key, None)
            return default if value is None else value

        options = cls(
            get("rank_sampling", "full"),
            int(get("group_cap", 512)),
            int(get("n_jobs", 4)),
            get("rank_label", "uniform"),
        )
        # Record resolved defaults in the backtest snapshot.
        args.rank_sampling, args.group_cap, args.n_jobs = options.sampling, options.cap, options.jobs
        args.rank_label = options.label
        return options

    @staticmethod
    def fields():
        return [
            cli_field("rank_sampling", "截面抽样 full / stratified / tails / head", "str", default="full"),
            cli_field("rank_label", "标签分档 uniform / head / binary", "str", default="uniform"),
            cli_field("group_cap", "抽样时每个交易日的股票数上限", "int", default=512),
            cli_field("n_jobs", "LightGBM 线程数", "int", default=4),
        ]

    @property
    def limit(self):
        return 0 if self.sampling == "full" else self.cap


def _best_first(y):
    """收益从高到低的稳定下标。"""
    return np.argsort(np.asarray(y), kind="mergesort")[::-1]


def _edges(n, points):
    cuts = [int(np.floor(float(point) * n)) for point in points]
    cuts[0] = 0
    cuts[-1] = n
    for i in range(1, len(cuts)):
        if cuts[i] < cuts[i - 1]:
            cuts[i] = cuts[i - 1]
    return cuts


def relevance(y, scheme="uniform", n_grades=5):
    """完整截面上的训练标签。scheme 不改变收益排名，只改变档位边界。"""
    y = np.asarray(y)
    n = len(y)
    if scheme not in LABEL_SCHEMES:
        raise ValueError(f"未知标签分档 {scheme}")
    if not n:
        return np.empty(0, dtype=np.int32)
    best = _best_first(y)
    grades = np.zeros(n, dtype=np.int32)
    if scheme == "uniform":
        # 最差到最好等人数分成 n_grades 档，最高档是 n_grades-1。
        worst_first = best[::-1]
        grades[worst_first] = np.arange(n) * int(n_grades) // n
        return grades
    if scheme == "binary":
        top = _edges(n, (0.0, 0.05, 1.0))[1]
        grades[best[:top]] = 1
        return grades
    cuts = _edges(n, (0.0, 0.02, 0.05, 0.10, 0.20, 1.0))
    for grade, start, stop in zip((4, 3, 2, 1), cuts, cuts[1:]):
        grades[best[start:stop]] = grade
    return grades


def _head_quotas(max_n):
    base = np.asarray(_HEAD_QUOTA, dtype=np.float64)
    if int(max_n) == int(base.sum()):
        return base.astype(np.int64)
    raw = base * (int(max_n) / base.sum())
    quotas = np.floor(raw).astype(np.int64)
    left = int(max_n) - int(quotas.sum())
    order = np.argsort(-(raw - quotas), kind="mergesort")
    quotas[order[:left]] += 1
    return quotas


def _head_keep(y, max_n, rng):
    best = _best_first(y)
    cuts = _edges(len(best), _HEAD_EDGES)
    bands = [best[cuts[i]:cuts[i + 1]] for i in range(len(cuts) - 1)]
    quotas = _head_quotas(max_n)
    chosen = []
    spare = []
    leftover = 0
    for band, quota in zip(bands, quotas):
        quota = int(quota)
        if len(band) <= quota:
            chosen.append(band)
            leftover += quota - len(band)
            spare.append(band[:0])
        else:
            pick = rng.choice(band, quota, replace=False)
            chosen.append(pick)
            spare.append(np.setdiff1d(band, pick, assume_unique=False))
    for index in _HEAD_REFILL:
        if leftover <= 0:
            break
        rest = spare[index]
        if len(rest) == 0:
            continue
        take = min(leftover, len(rest))
        chosen.append(rest if take == len(rest) else rng.choice(rest, take, replace=False))
        leftover -= take
    if not chosen:
        return np.empty(0, dtype=np.int64)
    return np.concatenate(chosen)


def sample_group(x, y, max_n, rng, *, mode="tails", n_grades=5, preferred=None, label="uniform"):
    """先在完整截面上贴标签，再按收益排名抽样。返回行仍带着原截面的标签。"""
    grades = relevance(y, label, n_grades)
    n = len(grades)
    if not max_n or n <= max_n or mode == "full":
        return x, grades
    if mode == "stratified":
        bands = relevance(y, "uniform", n_grades)
        per, extra = divmod(int(max_n), int(n_grades))
        groups = [np.flatnonzero(bands == i) for i in range(int(n_grades))]
        sizes = np.array([len(group) for group in groups])
        counts = np.full(int(n_grades), per)
        if extra:
            counts[rng.choice(np.flatnonzero(sizes > per), extra, replace=False)] += 1
        keep = np.concatenate([rng.choice(group, k, replace=False) for group, k in zip(groups, counts)])
    elif mode == "tails":
        bands = relevance(y, "uniform", n_grades)
        keep = np.flatnonzero(np.isin(bands, preferred or (0, n_grades - 1)))
        if len(keep) > max_n:
            keep = rng.choice(keep, max_n, replace=False)
        elif len(keep) < max_n:
            rest = np.setdiff1d(np.arange(n), keep, assume_unique=True)
            keep = np.concatenate((keep, rng.choice(rest, max_n - len(keep), replace=False)))
    elif mode == "head":
        keep = _head_keep(y, int(max_n), rng)
    else:
        raise ValueError(f"未知抽样方式 {mode}")
    keep.sort()
    return x[keep], grades[keep]
