#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""风险暴露引擎：在当前股票池 mask 上组 X_T。

原料是 Bin 里的 9 个 style_*。多描述子因子在入库前已按聚宽权重合成；
这里再按聚宽规则做截面处理：2.5 倍标准差去极值，均值按市值加权、
标准差用等权标准差。NLSIZE 不落盘，用标准化 Size 的三次项对 Size
市值加权回归取残差。申万一级哑变量同样 mask 后现铺，丢掉出现最多的
一个行业做参照，避免和截距共线。

不做收益、不 shift open。截面处理依赖传入的 mask。
回归因子前先在当日样本上等权标准化，β 与因子量纲无关。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .regression import Design

RAW_STYLE_NAMES: Tuple[str, ...] = (
    "style_size",
    "style_beta",
    "style_momentum",
    "style_resvol",
    "style_liquidity",
    "style_btop",
    "style_ey",
    "style_growth",
    "style_leverage",
)
SIZE_NAME = "style_size"
NLSIZE_NAME = "nlsize"
INDUSTRY_PREFIX = "ind_"
STYLE_LABELS: Dict[str, str] = {
    "style_size": "Size",
    "nlsize": "NLSIZE",
    "style_beta": "Beta",
    "style_momentum": "Momentum",
    "style_resvol": "ResVol",
    "style_liquidity": "Liquidity",
    "style_btop": "BTOP",
    "style_ey": "EY",
    "style_growth": "Growth",
    "style_leverage": "Leverage",
}


def is_industry_col(name: str) -> bool:
    return str(name).startswith(INDUSTRY_PREFIX)


def industry_col(code: str) -> str:
    safe = "".join(ch if ch.isalnum() else "_" for ch in str(code))
    return f"{INDUSTRY_PREFIX}{safe}"


def encode_industries(codes, mask, labels):
    """-1 missing, 0 reference, 1..K correspond to industry_names in order."""
    flat = pd.Series(codes.to_numpy().ravel(), dtype=object).mask(~mask.ravel())
    ids, keys = pd.factorize(flat, sort=True)
    if not len(keys):
        return None, (), dict(labels), None
    ref = int(np.argmax(np.bincount(ids[ids >= 0])))
    order = [ref] + [i for i in range(len(keys)) if i != ref]
    mapping = np.full(len(keys) + 1, -1, dtype=np.int16)
    mapping[order] = np.arange(len(keys))
    names = tuple(industry_col(keys[i]) for i in order[1:])
    lookup = dict(labels)
    for code in keys:
        lookup[industry_col(code)] = labels.get(str(code), str(code))
    return mapping[ids].reshape(mask.shape), names, lookup, str(keys[ref])


def _as_date_index(index: pd.Index) -> pd.Index:
    return pd.Index(pd.to_datetime(index).strftime("%Y-%m-%d"))


def _as_str_index(index: pd.Index) -> pd.Index:
    return pd.Index([str(col) for col in index])


def _align(
    frame: pd.DataFrame, index: pd.Index, columns: pd.Index
) -> pd.DataFrame:
    target_index = pd.Index(index)
    target_columns = pd.Index(columns)
    if frame.index.equals(target_index) and frame.columns.equals(target_columns):
        return frame
    src_index = _as_date_index(frame.index)
    src_columns = _as_str_index(frame.columns)
    values = frame.to_numpy(copy=False)
    if src_index.equals(target_index) and src_columns.equals(target_columns):
        return pd.DataFrame(values, index=target_index, columns=target_columns)
    located = pd.DataFrame(values, index=src_index, columns=src_columns)
    return located.reindex(index=target_index, columns=target_columns)


def _finite_mask(arr: np.ndarray) -> np.ndarray:
    return np.isfinite(arr)


def _winsorize_sigma_rows(arr: np.ndarray, sigma: float, min_obs: int = 10) -> np.ndarray:
    """把超出截面等权均值 ± sigma 倍标准差的值收到边界上。"""
    out = arr.copy()
    finite = np.isfinite(out)
    count = finite.sum(axis=1)
    ok = count >= int(min_obs)
    if not ok.any():
        return out
    masked = np.where(finite, out, np.nan)
    mu = np.full(out.shape[0], np.nan)
    sd = np.full(out.shape[0], np.nan)
    mu[ok] = np.nanmean(masked[ok], axis=1)
    sd[ok] = np.nanstd(masked[ok], axis=1)
    bounded = np.isfinite(sd) & (sd > 1e-12)
    use = ok & bounded
    if not use.any():
        return out
    lo = mu - float(sigma) * sd
    hi = mu + float(sigma) * sd
    clipped = np.clip(out, lo[:, None], hi[:, None])
    out[use] = clipped[use]
    return out


def transform_style_arrays(
    raw: Mapping[str, np.ndarray],
    mask: np.ndarray,
    *,
    winsor_sigma: float = 2.5,
    min_obs: int = 20,
    weights: Optional[np.ndarray] = None,
    dtype=np.float64,
) -> Dict[str, np.ndarray]:
    """按日期分块，截面计算始终用 float64，批量存储时可指定 float32。"""
    if SIZE_NAME not in raw:
        raise ValueError("transform_style_arrays 需要 style_size")
    names = [k for k in RAW_STYLE_NAMES if raw.get(k) is not None]
    output = {k: np.empty(mask.shape, dtype=dtype) for k in [*names, NLSIZE_NAME]}
    for start in range(0, len(mask), 128):
        block = slice(start, start + 128)
        values = _style_block({k: raw[k][block] for k in names}, mask[block],
                              winsor_sigma, min_obs, None if weights is None else weights[block])
        for key, arr in values.items():
            output[key][block] = arr
    return output


def _style_block(raw, mask, winsor_sigma, min_obs, weights):
    mask_arr = np.asarray(mask, dtype=bool)
    size = np.asarray(raw[SIZE_NAME], dtype=np.float64)
    if size.shape != mask_arr.shape:
        raise ValueError(f"style_size {size.shape} 与 mask {mask_arr.shape} 不一致")
    if weights is None:
        weights = np.exp(np.clip(size, -40.0, 40.0))
    weights = np.where(mask_arr & np.isfinite(size), weights, np.nan)
    out: Dict[str, np.ndarray] = {}
    for name in RAW_STYLE_NAMES:
        frame = raw.get(name)
        if frame is None:
            continue
        arr = np.asarray(frame, dtype=np.float64)
        if arr.shape != mask_arr.shape:
            raise ValueError(f"{name} {arr.shape} 与 mask {mask_arr.shape} 不一致")
        arr = np.where(mask_arr, arr, np.nan)
        arr = _winsorize_sigma_rows(arr, float(winsor_sigma), min_obs=int(min_obs))
        out[name] = _jq_standardize(arr, weights, min_obs=int(min_obs))
    if SIZE_NAME not in out:
        raise ValueError("transform_style_arrays 标准化后没有 style_size")
    size_z = out[SIZE_NAME]
    cubed = size_z ** 3
    nlsize = _residualize_on_one(cubed, size_z, weights)
    nlsize = np.where(mask_arr, nlsize, np.nan)
    out[NLSIZE_NAME] = _jq_standardize(nlsize, weights, min_obs=int(min_obs))
    return out


def standardize_raw_styles(
    raw: np.ndarray,
    *,
    size_col: int = 0,
    winsor_sigma: float = 2.5,
    min_obs: int = 20,
) -> np.ndarray:
    """当日股票池上的聚宽截面标准化，与 ``ExposureEngine.build`` 风格列一致。

    入库 ``style_size`` 仍是 ln(总市值)；其余风格在入库时已合成/正交，但都还没
    按评估池再标准化。这里对传入的已掩码截面做：2.5σ 去极值，减市值加权均值，
    除以等权标准差。权重用 ``exp(style_size)``。
    """
    arr = np.asarray(raw, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"raw 须为 (股票, 风格)，收到 {arr.shape}")
    n_stocks, n_styles = arr.shape
    if n_stocks == 0 or n_styles == 0:
        return arr.copy()
    col = int(size_col)
    if 0 <= col < n_styles:
        size = arr[:, col]
        weights = np.exp(np.clip(size, -40.0, 40.0))
        weights = np.where(np.isfinite(size), weights, np.nan)
    else:
        weights = np.ones(n_stocks, dtype=np.float64)
    weight_row = np.asarray(weights, dtype=np.float64)[None, :]
    out = np.full((n_stocks, n_styles), np.nan, dtype=np.float64)
    for j in range(n_styles):
        panel = np.asarray(arr[:, j], dtype=np.float64)[None, :].copy()
        panel = _winsorize_sigma_rows(panel, float(winsor_sigma), min_obs=int(min_obs))
        out[:, j] = _jq_standardize(panel, weight_row, min_obs=int(min_obs))[0]
    return out


def _jq_standardize(arr: np.ndarray, weights: np.ndarray, min_obs: int = 10) -> np.ndarray:
    """聚宽标准化：减去市值加权均值，除以等权标准差。"""
    finite = np.isfinite(arr)
    w = np.where(finite & np.isfinite(weights) & (weights > 0), weights, 0.0)
    sw = w.sum(axis=1, keepdims=True)
    sw = np.where(sw > 0, sw, np.nan)
    mu = np.sum(np.where(finite, arr, 0.0) * w, axis=1, keepdims=True) / sw
    count = finite.sum(axis=1)
    plain = np.where(finite, arr, np.nan)
    eq_mu = np.full(arr.shape[0], np.nan)
    var = np.full(arr.shape[0], np.nan)
    has = count > 0
    if has.any():
        eq_mu[has] = np.nanmean(plain[has], axis=1)
        centered = plain[has] - eq_mu[has, None]
        var[has] = np.nanmean(centered ** 2, axis=1)
    eq_mu = eq_mu[:, None]
    var = var[:, None]
    sd = np.sqrt(var)
    sd = np.where((count >= int(min_obs))[:, None] & np.isfinite(sd) & (sd > 1e-12), sd, np.nan)
    return (arr - mu) / sd


def _row_weights(values: np.ndarray, weights: Optional[np.ndarray]) -> np.ndarray:
    finite = _finite_mask(values)
    if weights is None:
        w = finite.astype(np.float64)
    else:
        w = np.where(finite & np.isfinite(weights) & (weights > 0), weights, 0.0)
    total = w.sum(axis=1, keepdims=True)
    total = np.where(total > 0, total, np.nan)
    return w / total


def _zscore_sample(values: np.ndarray) -> Optional[np.ndarray]:
    """等权 z-score；方差过小则无法标准化，返回 None。"""
    mu = float(np.mean(values))
    sd = float(np.std(values))
    if not np.isfinite(sd) or sd <= 1e-12:
        return None
    return (values - mu) / sd


def _residualize_on_one(
    y: np.ndarray, x: np.ndarray, weights: Optional[np.ndarray]
) -> np.ndarray:
    """Row-wise y = a + b x + e, equal or cap weights. Returns e."""
    valid = _finite_mask(y) & _finite_mask(x)
    work_y = np.where(valid, y, np.nan)
    work_x = np.where(valid, x, np.nan)
    w = _row_weights(work_x, None if weights is None else np.where(valid, weights, np.nan))
    mx = np.nansum(np.where(np.isfinite(work_x), work_x * w, 0.0), axis=1, keepdims=True)
    my = np.nansum(np.where(np.isfinite(work_y), work_y * w, 0.0), axis=1, keepdims=True)
    xc = np.where(np.isfinite(work_x), work_x - mx, np.nan)
    yc = np.where(np.isfinite(work_y), work_y - my, np.nan)
    cov = np.nansum(np.where(np.isfinite(xc) & np.isfinite(yc), xc * yc * w, 0.0), axis=1, keepdims=True)
    var = np.nansum(np.where(np.isfinite(xc), (xc ** 2) * w, 0.0), axis=1, keepdims=True)
    b = np.divide(cov, var, out=np.full_like(cov, np.nan), where=var > 1e-18)
    a = my - b * mx
    return y - a - b * x


@dataclass
class ExposureMatrix:
    """date × symbol panels; ``names`` is OLS 列顺序（含 nlsize）。"""

    panels: Dict[str, pd.DataFrame]
    names: Tuple[str, ...]
    weighted: bool
    winsor_p: float
    weights: Optional[pd.DataFrame] = None
    industry_names: Tuple[str, ...] = ()
    industry_labels: Dict[str, str] = field(default_factory=dict)
    industry_ref: Optional[str] = None
    industry_ids: Optional[pd.DataFrame] = None

    def designs(self):
        # Keep date × stock panels separate. Only the current day is stacked.
        cols = [self.panels[name].to_numpy(copy=False) for name in self.names if name in self.panels]
        ids = self.industry_ids.to_numpy(copy=False) if self.industry_ids is not None else None
        if not cols:
            return
        ones = np.ones(cols[0].shape[1])
        for t in range(len(cols[0])):
            x = np.column_stack([ones, *(col[t] for col in cols)])
            yield Design(x, ids[t], len(self.industry_names)) if ids is not None else Design(x)

    def align(self, index: pd.Index, columns: pd.Index) -> "ExposureMatrix":
        target_index = pd.Index(index)
        target_columns = pd.Index(columns)

        def _same(frame: Optional[pd.DataFrame]) -> bool:
            return frame is None or (
                frame.index.equals(target_index)
                and frame.columns.equals(target_columns)
            )

        if all(_same(frame) for frame in self.panels.values()) and _same(self.weights) and _same(self.industry_ids):
            return self
        panels = {
            name: _align(frame, target_index, target_columns)
            for name, frame in self.panels.items()
        }
        weight_frame = (
            _align(self.weights, target_index, target_columns)
            if self.weights is not None
            else None
        )
        return ExposureMatrix(
            panels=panels,
            names=self.names,
            weighted=self.weighted,
            winsor_p=self.winsor_p,
            weights=weight_frame,
            industry_names=self.industry_names,
            industry_labels=dict(self.industry_labels),
            industry_ref=self.industry_ref,
            industry_ids=(_align(self.industry_ids, target_index, target_columns)
                          .fillna(-1).astype(np.int16) if self.industry_ids is not None else None),
        )


class ExposureEngine:
    def __init__(self, winsor_sigma: float = 2.5, min_obs: int = 20):
        if float(winsor_sigma) <= 0:
            raise ValueError(f"winsor_sigma 应大于 0，收到 {winsor_sigma!r}")
        self.winsor_sigma = float(winsor_sigma)
        # ExposureMatrix 沿用该字段保存去极值倍数。
        self.winsor_p = self.winsor_sigma
        self.min_obs = int(min_obs)

    def build(
        self,
        raw_styles: Mapping[str, pd.DataFrame],
        mask: pd.DataFrame,
        weights: Optional[pd.DataFrame] = None,
        industry_codes: Optional[pd.DataFrame] = None,
        industry_labels: Optional[Mapping[str, str]] = None,
        *, compact: bool = False,
    ) -> ExposureMatrix:
        if SIZE_NAME not in raw_styles:
            raise ValueError("ExposureEngine 需要 style_size 才能计算 NLSIZE")
        mask_n = mask.copy()
        mask_n.index = pd.to_datetime(mask_n.index).strftime("%Y-%m-%d")
        mask_n.columns = [str(c) for c in mask_n.columns]
        dates = mask_n.index
        symbols = mask_n.columns
        mask_arr = mask_n.fillna(False).astype(bool).to_numpy()

        raw = {key: _align(frame, dates, symbols).to_numpy(copy=False)
               for key, frame in raw_styles.items() if frame is not None and not frame.empty}
        size = raw[SIZE_NAME].astype(np.float64, copy=False)
        weight_arr = (np.exp(np.clip(size, -40., 40.)) if weights is None
                      else _align(weights, dates, symbols).to_numpy(dtype=np.float64))
        weight_arr = np.where(mask_arr & np.isfinite(size), weight_arr, np.nan)
        styles = transform_style_arrays(raw, mask_arr, weights=weight_arr,
                                        winsor_sigma=self.winsor_sigma, min_obs=self.min_obs)
        z_panels = {name: pd.DataFrame(arr, index=dates, columns=symbols)
                    for name, arr in styles.items()}
        names = [SIZE_NAME, NLSIZE_NAME, *[key for key in RAW_STYLE_NAMES[1:] if key in styles]]
        industry_names = ()
        label_map = dict(industry_labels or {})
        ref_code = ids_frame = None
        if industry_codes is not None and not industry_codes.empty:
            ids, industry_names, label_map, ref_code = encode_industries(
                _align(industry_codes, dates, symbols), mask_arr, label_map
            )
            names.extend(industry_names)
            if ids is not None:
                if compact:
                    ids_frame = pd.DataFrame(ids, index=dates, columns=symbols)
                else:
                    for j, name in enumerate(industry_names, 1):
                        z_panels[name] = pd.DataFrame(np.where(ids >= 0, ids == j, np.nan),
                                                      index=dates, columns=symbols)

        return ExposureMatrix(
            panels=z_panels,
            names=tuple(names),
            weighted=True,
            industry_ids=ids_frame,
            winsor_p=self.winsor_p,
            weights=pd.DataFrame(weight_arr, index=dates, columns=symbols),
            industry_names=tuple(industry_names),
            industry_labels=label_map,
            industry_ref=ref_code,
        )

    def residualize(
        self,
        factor: pd.DataFrame,
        exposures: ExposureMatrix,
        mask: Optional[pd.DataFrame] = None,
        min_obs: Optional[int] = None,
    ) -> pd.DataFrame:
        resid, _ = self.regress(factor, exposures, mask=mask, min_obs=min_obs)
        return resid

    def regress(
        self,
        factor: pd.DataFrame,
        exposures: ExposureMatrix,
        mask: Optional[pd.DataFrame] = None,
        min_obs: Optional[int] = None,
        *, standardized: Optional[dict] = None,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """截面 OLS：z(F) = a + Xβ + e。

        每天在进入回归的股票上对因子做等权 z-score，再对已标准化的 X_T 回归。
        β 基于全池风格单位。可选的 standardized 另按实际回归样本的风格标准差调整。
        """
        dates = _as_date_index(factor.index)
        symbols = _as_str_index(factor.columns)
        factor_n = _align(factor, dates, symbols)
        aligned = exposures.align(dates, symbols)
        y = np.asarray(factor_n.to_numpy(dtype=np.float64, copy=False))
        if mask is None:
            m = np.isfinite(y)
        else:
            mask_arr = np.asarray(_align(mask, dates, symbols).to_numpy(copy=False))
            if mask_arr.dtype == bool:
                m = mask_arr
            else:
                m = np.isfinite(mask_arr) & (mask_arr != 0)
            m = m & np.isfinite(y)
        beta_names = ["intercept", *aligned.names]
        beta_mat = np.full((len(y), len(beta_names)), np.nan)
        out = np.full(y.shape, np.nan)
        adjusted = np.full_like(beta_mat, np.nan) if standardized is not None else None
        for t, design in enumerate(aligned.designs()):
            signal = np.where(m[t], y[t], np.nan)[:, None]
            beta, residual = self.regress_matrix_day(
                signal, design, min_obs=self.min_obs if min_obs is None else min_obs,
                standardized=None if adjusted is None else adjusted[t, :, None],
            )
            beta_mat[t] = beta[:, 0]
            out[t] = residual[:, 0]
        if standardized is not None:
            for j, name in enumerate(beta_names[1:], 1):
                if not is_industry_col(name):
                    standardized[name] = pd.Series(adjusted[:, j], index=dates)
        resid_df = pd.DataFrame(out, index=dates, columns=symbols)
        beta_df = pd.DataFrame(beta_mat, index=dates, columns=beta_names)
        return resid_df, beta_df

    @staticmethod
    def regress_matrix_day(
        y: np.ndarray,
        x: np.ndarray | Design,
        min_obs: int = 20,
        *, standardized: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """一天多因子 OLS。y (n_stocks, n_factors)，x (n_stocks, k) 已含有效行的设计阵。
        返回 beta (k, n_factors) 与残差 (n_stocks, n_factors)，无效行为 NaN。"""
        n, p = y.shape
        design = x if isinstance(x, Design) else Design(x)
        k = design.width
        beta = np.full((k, p), np.nan, dtype=np.float64)
        resid = np.full((n, p), np.nan, dtype=np.float64)
        x_ok = design.valid_rows()
        if not x_ok.any():
            return beta, resid

        # 每列各自的有效行。把缺失值填 0 再回归，会让缺失股票贡献一个
        # 「正好等于均值」的假观测，并产出 -fitted 的假残差。
        y_ok = np.isfinite(y) & x_ok[:, None]
        counts = y_ok.sum(axis=0)

        cnt = np.maximum(counts, 1)
        mu = np.where(y_ok, y, 0.0).sum(axis=0) / cnt
        dev = np.where(y_ok, y - mu, 0.0)
        sd = np.sqrt((dev * dev).sum(axis=0) / cnt)

        usable = (counts >= min_obs) & (sd > 1e-12)
        if not usable.any():
            return beta, resid
        yz = np.where(y_ok, dev / np.where(sd > 1e-12, sd, 1.0), np.nan)

        # 相同缺失模式的列合并求解，避免把未观测的因子值当作零。
        groups: Dict[bytes, List[int]] = {}
        for j in np.flatnonzero(usable):
            groups.setdefault(y_ok[:, j].tobytes(), []).append(int(j))
        for key, idx in groups.items():
            rows = np.frombuffer(key, dtype=bool)
            active = design.take(rows)
            yg = yz[np.ix_(rows, idx)]
            fit = active.solve(yg, min_obs)
            if fit.valid:
                beta[:, idx] = fit.coefficients
                if standardized is not None:
                    # Use exactly the stocks available for this signal, excluding the intercept.
                    width = active.x.shape[1]
                    scale = active.x[:, 1:].std(axis=0)
                    standardized[1:width, idx] = fit.coefficients[1:width] * scale[:, None]
                resid[np.ix_(rows, idx)] = yg - active.predict(fit.coefficients)
        return beta, resid
