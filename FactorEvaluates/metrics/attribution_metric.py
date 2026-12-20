#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""按标准化因子隐含权重分解远期收益。"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from ..base_metric import BaseMetric
from ..context import BatchEvalContext, EvalContext
from RiskModel.exposure import STYLE_LABELS, ExposureMatrix, is_industry_col
from RiskModel.regression import Design
from RiskModel.attribution import attribute_signals
from RiskModel.style_returns import StyleReturnEngine
from ..field_doc import FieldDoc
from ..metric_result import MetricResult
from ..param_spec import HORIZON_PARAM, UNIVERSE_PARAM, ParamSpec

WEIGHT_PARAM = ParamSpec("style_weighting", "enum", "风格收益回归权重", "market_cap",
                         choices=("market_cap", "equal"))

MIN_OBS_PARAM = ParamSpec(
    name="min_obs",
    type="int",
    label="每日最少有效股票数",
    default=20,
    min=3,
    max=500,
    scope="metric",
)

BETA_WINDOW_PARAM = ParamSpec(
    name="beta_window",
    type="int",
    label="暴露均线窗口（交易日）",
    default=20,
    min=2,
    max=120,
    scope="metric",
)


class AttributionMetric(BaseMetric):
    name = "attribution"
    dimension = "风格归因"
    description = "用标准化信号的隐含组合权重分解远期收益。累计值包含重叠窗口，不代表净值。"
    cost = "panel"
    produces = ("style_returns",)
    requires = ()
    engine_requires = ("style_exposures",)

    def params(self) -> Sequence[ParamSpec]:
        return (HORIZON_PARAM, UNIVERSE_PARAM, MIN_OBS_PARAM, BETA_WINDOW_PARAM, WEIGHT_PARAM)

    def fields(self) -> Sequence[FieldDoc]:
        docs = [
            FieldDoc("mean_attr_coverage", "样本", "平均归因覆盖率", "共同有效股票数占信号及收益有效股票数的比例"),
            FieldDoc("mean_attr_count", "样本", "日均覆盖股票数", "同时具有信号、收益和完整模型暴露的股票数"),
            FieldDoc("cum_attr_style", "风格归因", "累计风格贡献", "仅含风格，不含行业"),
            FieldDoc("cum_sample_effect", "风格归因", "累计样本差异", "原信号收益减共同样本收益"),
            FieldDoc("mean_residual", "风格归因", "平均特异贡献", "每个有效评估日的特异贡献均值"),
            FieldDoc("residual_std", "风格归因", "特异贡献波动", "有效评估日的样本标准差"),
            FieldDoc("residual_corr", "风格归因", "特异贡献相关性", "特异贡献与原信号收益的相关系数"),
            FieldDoc(
                "n_days",
                "样本",
                "有效天数",
                "共同样本归因有效的交易日数",
            ),
            FieldDoc(
                "n_styles",
                "参数",
                "风格列数",
                "进入 r=Xf 回归的风格列数（含 NLSIZE，不含行业）",
            ),
            FieldDoc(
                "n_industries",
                "样本",
                "行业哑变量",
                "申万一级进入 r=Xf 的列数",
            ),
            FieldDoc(
                "cum_attr_industry",
                "风格归因",
                "累计行业归因",
                "行业净权重乘行业收益后加总",
            ),
            FieldDoc(
                "horizon",
                "参数",
                "持有期 N",
                "与本次评估共用的远期收益窗口；N>1 时 f_t 重叠",
            ),
            FieldDoc(
                "cum_factor",
                "风格归因",
                "累计因子收益",
                "因子组合收益 λ_t 之和；λ 是 r 对 z(因子) 的当日斜率",
            ),
            FieldDoc(
                "cum_explained",
                "风格归因",
                "累计模型解释收益",
                "风格贡献与行业贡献之和",
            ),
            FieldDoc(
                "cum_residual",
                "风格归因",
                "累计特异贡献",
                "隐含组合权重乘股票特异收益的累计值",
            ),
            FieldDoc(
                "residual_share",
                "风格归因",
                "累计未解释收益比率",
                "累计特异贡献 / 累计因子收益；分母接近零时不稳定，可超过 100%",
            ),
        ]
        for key, label in STYLE_LABELS.items():
            docs.append(
                FieldDoc(
                    f"mean_f_{key}",
                    "风格收益",
                    f"f {label}均值",
                    f"评估窗内{label}风格收益的平均；正=市场在奖这条腿",
                )
            )
            docs.append(
                FieldDoc(
                    f"ma_last_f_{key}",
                    "风格收益",
                    f"maf {label}末值",
                    f"{label}风格收益均线最新值；变号表示风格刚切换",
                )
            )
            docs.append(
                FieldDoc(
                    f"cum_f_{key}",
                    "风格收益",
                    f"累计 f {label}",
                    f"{label}风格收益 f_t 的累计；市场这条腿一共奖/罚了多少，不含本因子暴露",
                )
            )
            docs.append(
                FieldDoc(
                    f"cum_attr_{key}",
                    "风格归因",
                    f"累计归因 {label}",
                    f"组合暴露 × f_{label} 的累计；这个因子因{label}赚或亏了多少",
                )
            )
        return tuple(docs)

    def compute_matrix(self, batch_ctx: BatchEvalContext, params: Mapping[str, Any]) -> dict:
        data = batch_ctx.intermediates
        x = data.get("x_t")
        r = batch_ctx.masked_returns()
        if x is None or r is None:
            return {}
        design = x if isinstance(x, Design) else Design(x)
        weights = data.get("market_weights")
        if batch_ctx.mask is not None and len(design.x) != len(r):
            design = design.take(batch_ctx.mask)
            if weights is not None:
                weights = weights[batch_ctx.mask]
        return _day(design, data["x_names"], batch_ctx.masked_factors(), r, params,
                    weights, data.get("market_fit"))

    def compute_crossday(self, arrays, params):
        if "covered_return" not in arrays:
            return {}
        window = int(params.get("beta_window", 20))
        valid = np.isfinite(arrays["covered_return"])
        out = {}
        for key, values in arrays.items():
            if key in CUMULATIVE or key in STYLE_LEGS:
                name = CUMULATIVE.get(key, f"cum_{key}")
                out[name] = _cumulative(np.where(valid, values, np.nan))
            elif key in MARKET_KEYS:
                frame = pd.DataFrame(values)
                out[f"ma_{key}"] = frame.rolling(window, min_periods=window).mean().to_numpy()
                out[f"cum_{key}"] = _cumulative(values)
        return out

    def compute(self, ctx: EvalContext, params: Mapping[str, Any]) -> MetricResult:
        exposures = ctx.intermediates.get("style_exposures")
        if not isinstance(exposures, ExposureMatrix):
            raise ValueError("attribution 需要 style_exposures")
        signal = ctx.masked_factor()
        index = pd.Index(pd.to_datetime(signal.index).strftime("%Y-%m-%d"))
        model = exposures.align(index, signal.columns)
        names = ["intercept", *model.names]
        r = ctx.masked_fwd_ret().to_numpy(dtype=float)
        y = signal.to_numpy(dtype=float)
        weights = model.weights.to_numpy() if model.weights is not None else None
        engine = _engine(params)
        records, fits = [], []
        for i, design in enumerate(model.designs()):
            w = None if weights is None else weights[i]
            fit = engine.fit_day(design, r[i], w)
            fits.append(fit.coefficients)
            row = _day(design, names, y[i, :, None], r[i], params, w, fit)
            records.append({k: v[0] for k, v in row.items()})
        ctx.intermediates["style_returns"] = pd.DataFrame(fits, index=index, columns=names)
        frame = pd.DataFrame(records, index=index)
        arrays = {k: frame[[k]].to_numpy() for k in frame}
        arrays.update(self.compute_crossday(arrays, params))
        series = {k: pd.Series(a[:, 0], index=index) for k, a in arrays.items()}
        valid = frame["covered_return"].notna()
        clean = frame.loc[valid]
        styles = [c for c in model.names if not is_industry_col(c)]
        scalars = {
            "n_days": int(valid.sum()), "n_styles": len(styles),
            "n_industries": len(model.names) - len(styles), "horizon": ctx.horizon,
            "beta_window": int(params.get("beta_window", 20)),
            "style_weighting": engine.weighting,
            "mean_attr_coverage": frame.attr_coverage.mean(),
            "mean_attr_count": frame.attr_count.mean(),
            "residual_std": clean.residual.std(),
            "residual_corr": (clean.residual.corr(clean.factor_return)
                              if clean.residual.std() > 0 and clean.factor_return.std() > 0 else np.nan),
        }
        for key in CUMULATIVE.keys() | (STYLE_LEGS & set(frame)):
            scalars[f"mean_{key}"] = clean[key].mean()
            scalars[CUMULATIVE.get(key, f"cum_{key}")] = clean[key].sum(min_count=1)
        total = scalars["cum_factor"]
        scalars["residual_share"] = scalars["cum_residual"] / total if abs(total) > 1e-12 else np.nan
        for col in styles:
            f = series[f"f_{col}"]
            ma = series[f"ma_f_{col}"].dropna()
            scalars[f"mean_f_{col}"] = f.mean()
            scalars[f"cum_f_{col}"] = f.sum(min_count=1)
            scalars[f"ma_last_f_{col}"] = ma.iloc[-1] if len(ma) else np.nan
        return MetricResult(scalars=scalars, series=series)


CUMULATIVE = {
    "factor_return": "cum_factor", "explained": "cum_explained",
    "residual": "cum_residual", "attr_industry": "cum_attr_industry",
    "sample_effect": "cum_sample_effect", "attr_style": "cum_attr_style",
}
STYLE_LEGS = {f"attr_{name}" for name in STYLE_LABELS}
MARKET_KEYS = {f"f_{name}" for name in STYLE_LABELS}


def _cumulative(values):
    ok = np.isfinite(values)
    return np.where(ok, np.nancumsum(values, axis=0, dtype=np.float64), np.nan)


def _engine(params):
    floor = int(params.get("model_min_obs", params.get("min_obs", 20)))
    return StyleReturnEngine(floor, params.get("style_weighting", "market_cap"))


def _day(design, names, signals, returns, params, weights=None, fit=None):
    if fit is None:
        engine = _engine(params)
        fit = engine.fit_day(design, returns, weights)
    floor = int(params.get("model_min_obs", params.get("min_obs", 20)))
    raw, parts, count, coverage = attribute_signals(design, returns, signals, fit, floor)
    out = {
        "factor_return": raw, "covered_return": parts.total,
        "sample_effect": raw - parts.total, "residual": parts.specific,
        "attr_count": count, "attr_coverage": coverage, "attr_error": parts.error,
    }
    style = np.zeros_like(raw)
    industry = np.zeros_like(raw)
    for i, name in enumerate(names):
        if name == "intercept":
            continue
        if is_industry_col(name):
            industry += parts.contributions[i]
        else:
            key = f"attr_{name}"
            out[key] = parts.contributions[i]
            style += out[key]
    out["attr_industry"] = np.where(np.isfinite(parts.total), industry, np.nan)
    out["attr_style"] = np.where(np.isfinite(parts.total), style, np.nan)
    out["explained"] = out["attr_style"] + out["attr_industry"]
    out.update({key: np.full(raw.shape, value) for key, value in market_values(names, fit).items()})
    return out


def market_values(names, fit):
    values = {f"f_{k}": fit.coefficients[i] for i, k in enumerate(names)
              if k != "intercept" and not is_industry_col(k)}
    values.update(model_rank=fit.rank, model_count=fit.count, model_columns=fit.columns)
    return values
