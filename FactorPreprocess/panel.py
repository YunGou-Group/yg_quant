"""按日期分块计算截面变换，保留原始缺失位置。"""

import numpy as np

_Z_STD = 1e-12


def preprocess_factor(factor: np.ndarray, *, sigma: float = 3.0) -> np.ndarray:
    """截面去极值后再做等权 z-score。不修改原面板。

    每个交易日只用有限值：先收到均值 ± sigma 倍标准差以内，再减均值、除以标准差。
    有效股票少于 3 只，或标准差过低时，当天整行记为缺失。
    """
    values = np.asarray(factor)
    if values.ndim != 2:
        raise ValueError("因子面板必须是 (日期, 股票)")
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("sigma 必须为正有限数")
    out = np.full(values.shape, np.nan, dtype=np.float64)
    # 日期行相互独立，限制各中间矩阵的大小。
    block = max(1, 1_000_000 // max(1, values.shape[1]))
    for start in range(0, len(values), block):
        part = slice(start, start + block)
        _standardize(np.asarray(values[part], dtype=np.float64), sigma, out[part])
    return out


def _standardize(values: np.ndarray, sigma: float, out: np.ndarray) -> None:
    finite = np.isfinite(values)
    count = finite.sum(axis=1)
    denom = np.maximum(count, 1).astype(np.float64)
    filled = np.where(finite, values, 0.0)
    mean = filled.sum(axis=1) / denom
    dev = np.where(finite, values - mean[:, None], 0.0)
    std = np.sqrt((dev * dev).sum(axis=1) / denom)
    span = float(sigma) * std
    clipped = np.clip(values, (mean - span)[:, None], (mean + span)[:, None])
    clipped = np.where(finite, clipped, 0.0)
    mean2 = clipped.sum(axis=1) / denom
    dev2 = np.where(finite, clipped - mean2[:, None], 0.0)
    std2 = np.sqrt((dev2 * dev2).sum(axis=1) / denom)
    usable = (count >= 3) & (std2 > _Z_STD)
    np.divide(
        clipped - mean2[:, None],
        std2[:, None],
        out=out,
        where=usable[:, None] & finite,
    )
