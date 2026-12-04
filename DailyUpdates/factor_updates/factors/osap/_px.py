#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""价量类 OSAP 信号。月频信号在月末形成，再沿交易日向前填充。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ._common import merge_asof_by_code

_TREND_WINDOWS = (3, 5, 10, 20, 50, 100, 200)


def month_ends(index: pd.Index) -> pd.Series:
    stamp = pd.to_datetime(index)
    period = stamp.to_period("M")
    return stamp.to_series(index=index).groupby(period).max()


def monthly_return(pct: pd.DataFrame) -> pd.DataFrame:
    period = pd.to_datetime(pct.index).to_period("M")
    logged = np.log1p(pct / 100.0)
    summed = logged.groupby(period).sum()
    ends = month_ends(pct.index)
    summed.index = pd.to_datetime(ends.reindex(summed.index).to_numpy())
    return np.expm1(summed)


def monthly_last(wide: pd.DataFrame) -> pd.DataFrame:
    period = pd.to_datetime(wide.index).to_period("M")
    last = wide.groupby(period).last()
    ends = month_ends(wide.index)
    last.index = pd.to_datetime(ends.reindex(last.index).to_numpy())
    return last


def on_calendar(monthly: pd.DataFrame, index: pd.Index) -> pd.DataFrame:
    daily_index = pd.to_datetime(index)
    work = monthly.copy()
    work.index = pd.to_datetime(work.index)
    combined = work.index.union(daily_index)
    return work.reindex(combined).sort_index().ffill().reindex(daily_index)


def trailing_return(monthly: pd.DataFrame, start_lag: int, end_lag: int) -> pd.DataFrame:
    width = start_lag - end_lag + 1
    logged = np.log1p(monthly).shift(end_lag).rolling(width, min_periods=width).sum()
    return np.expm1(logged)


def compound(monthly: pd.DataFrame, months: int) -> pd.DataFrame:
    return np.expm1(np.log1p(monthly).rolling(months, min_periods=months).sum())


def market_return(ret: pd.DataFrame, mv: pd.DataFrame) -> pd.Series:
    weight = mv.where((mv > 0) & ret.notna())
    den = weight.sum(axis=1)
    return (ret * weight).sum(axis=1) / den.where(den > 0)


def daily_styles(ret: pd.DataFrame, mv: pd.DataFrame, bm: pd.DataFrame) -> pd.DataFrame:
    """市值加权市场、规模和账面市值比的日收益。组合在当日截面里取中位数拆分。"""
    mkt = market_return(ret, mv)
    smb = pd.Series(np.nan, index=ret.index, dtype=np.float64)
    hml = pd.Series(np.nan, index=ret.index, dtype=np.float64)
    ret_np = ret.to_numpy(dtype=np.float64)
    mv_np = mv.to_numpy(dtype=np.float64)
    bm_np = bm.to_numpy(dtype=np.float64)
    for i in range(len(ret)):
        row = ret_np[i]
        size = mv_np[i]
        book = bm_np[i]
        finite = np.isfinite(row) & np.isfinite(size) & (size > 0)
        if finite.sum() < 4:
            continue
        med = np.nanmedian(size[finite])
        small = finite & (size <= med)
        big = finite & (size > med)
        smb.iloc[i] = np.nanmean(row[small]) - np.nanmean(row[big])
        valued = finite & np.isfinite(book) & (book > 0)
        if valued.sum() < 4:
            continue
        med_b = np.nanmedian(book[valued])
        high = valued & (book >= med_b)
        low = valued & (book < med_b)
        hml.iloc[i] = np.nanmean(row[high]) - np.nanmean(row[low])
    return pd.DataFrame({"mkt": mkt, "smb": smb, "hml": hml})


def book_to_market(pb: pd.DataFrame) -> pd.DataFrame:
    return (1.0 / pb).where(pb > 0)


def earnings_to_price(pe: pd.DataFrame) -> pd.DataFrame:
    return (1.0 / pe).where(pe > 0)


def sales_to_price(ps: pd.DataFrame) -> pd.DataFrame:
    return (1.0 / ps).where(ps > 0)


def payout_yield(dv: pd.DataFrame) -> pd.DataFrame:
    sample = np.abs(dv.to_numpy(dtype=np.float64))
    med = np.nanmedian(sample) if sample.size else np.nan
    scale = 100.0 if np.isfinite(med) and med > 0.2 else 1.0
    return dv / scale


def high_52(close: pd.DataFrame, high: pd.DataFrame) -> pd.DataFrame:
    peak = high.rolling(252, min_periods=200).max()
    return (close / peak).where(peak > 0)


def firm_age(index: pd.Index, columns: pd.Index, listed: pd.Series) -> pd.DataFrame:
    dates = pd.to_datetime(index).to_numpy(dtype="datetime64[ns]")
    births = pd.to_datetime(listed.reindex(columns), errors="coerce").to_numpy(
        dtype="datetime64[ns]"
    )
    age = (dates[:, None] - births[None, :]) / np.timedelta64(1, "D") / 30.4375
    out = pd.DataFrame(age, index=pd.to_datetime(index), columns=columns)
    return out.where(np.isfinite(out.to_numpy(dtype=np.float64)))


def industry_momentum(
    monthly: pd.DataFrame,
    mv: pd.DataFrame,
    members: pd.DataFrame,
) -> pd.DataFrame:
    signal = trailing_return(monthly, 6, 1)
    weights = monthly_last(mv)
    if members is None or members.empty:
        return signal * np.nan
    assigned = _industry_on_dates(signal.index, signal.columns, members)
    out = pd.DataFrame(np.nan, index=signal.index, columns=signal.columns)
    for stamp in signal.index:
        industry = assigned.loc[stamp]
        ret = signal.loc[stamp]
        weight = weights.loc[stamp] if stamp in weights.index else None
        if weight is None:
            continue
        frame = pd.DataFrame({"ind": industry, "ret": ret, "w": weight})
        frame = frame.loc[frame["ret"].notna() & frame["w"].gt(0) & frame["ind"].ne("")]
        if frame.empty:
            continue
        total = frame.groupby("ind")["w"].transform("sum")
        grouped = (frame["ret"] * frame["w"] / total).groupby(frame["ind"]).sum()
        out.loc[stamp] = industry.map(grouped)
    return out


def _industry_on_dates(
    dates: pd.Index, columns: pd.Index, members: pd.DataFrame
) -> pd.DataFrame:
    grid = pd.MultiIndex.from_product(
        [pd.to_datetime(dates), list(columns)], names=["stamp", "ts_code"]
    )
    left = grid.to_frame(index=False)
    right = members.copy()
    if "ts_code" not in right.columns and "symbol" in right.columns:
        right = right.rename(columns={"symbol": "ts_code"})
    right["ts_code"] = right["ts_code"].astype(str)
    right["in_date"] = pd.to_datetime(right["in_date"], errors="coerce")
    if "out_date" not in right.columns:
        right["out_date"] = pd.NaT
    right["out_date"] = pd.to_datetime(right["out_date"], errors="coerce")
    merged = merge_asof_by_code(
        left,
        right[["ts_code", "industry", "in_date", "out_date"]],
        "stamp",
        "in_date",
    )
    if merged.empty:
        return pd.DataFrame("", index=pd.to_datetime(dates), columns=columns)
    expired = merged["out_date"].notna() & (merged["out_date"] < merged["stamp"])
    merged.loc[expired, "industry"] = ""
    merged["industry"] = merged["industry"].fillna("").astype(str).replace("nan", "")
    table = merged.pivot(index="stamp", columns="ts_code", values="industry")
    return table.reindex(index=pd.to_datetime(dates), columns=columns).fillna("")


def intangible(monthly: pd.DataFrame, ratio: pd.DataFrame) -> pd.DataFrame:
    """五年收益对五年前对数估值和估值变化的横截面残差。"""
    level = monthly_last(ratio)
    level = level.reindex(monthly.index)
    five = compound(monthly, 60)
    log_now = np.log(level.where(level > 0))
    log_then = log_now.shift(60)
    change = log_now - log_then + np.log1p(monthly).rolling(60, min_periods=60).sum()
    out = pd.DataFrame(np.nan, index=monthly.index, columns=monthly.columns)
    y_all = five
    for stamp in monthly.index:
        y = y_all.loc[stamp]
        x1 = log_then.loc[stamp]
        x2 = change.loc[stamp]
        mask = y.notna() & x1.notna() & x2.notna() & np.isfinite(y) & np.isfinite(x1) & np.isfinite(x2)
        if int(mask.sum()) < 8:
            continue
        yy = y.loc[mask].to_numpy(dtype=np.float64)
        xx = np.column_stack(
            [
                np.ones(int(mask.sum())),
                x1.loc[mask].to_numpy(dtype=np.float64),
                x2.loc[mask].to_numpy(dtype=np.float64),
            ]
        )
        beta, *_ = np.linalg.lstsq(xx, yy, rcond=None)
        out.loc[stamp, mask] = yy - xx @ beta
    return out


def _month_styles(index: pd.Index, styles: pd.DataFrame) -> pd.DataFrame:
    period = pd.to_datetime(styles.index).to_period("M")
    summed = np.log1p(styles).groupby(period).sum()
    ends = month_ends(styles.index)
    summed.index = pd.to_datetime(ends.reindex(summed.index).to_numpy())
    monthly = np.expm1(summed).reindex(index)
    monthly.insert(0, "const", 1.0)
    return monthly[["const", "mkt", "smb", "hml"]]


def residual_momentum(monthly: pd.DataFrame, styles: pd.DataFrame) -> pd.DataFrame:
    factors = _month_styles(monthly.index, styles)
    y = monthly.to_numpy(dtype=np.float64)
    x = factors.to_numpy(dtype=np.float64)
    n = len(monthly)
    resid = np.full_like(y, np.nan)
    for end in range(36, n + 1):
        sl = slice(end - 36, end)
        block = x[sl]
        target = y[sl]
        good = np.isfinite(block).all(axis=1)
        if good.sum() < 24:
            continue
        beta = _panel_beta(block[good], target[good], min_obs=24)
        last = end - 1
        if np.isfinite(x[last]).all():
            fitted = x[last] @ beta
            resid[last] = np.where(np.isfinite(beta).all(axis=0), y[last] - fitted, np.nan)
    residual = pd.DataFrame(resid, index=monthly.index, columns=monthly.columns)
    mean = residual.shift(1).rolling(11, min_periods=8).mean()
    scale = residual.shift(1).rolling(11, min_periods=8).std()
    return mean / scale


def return_skew_3f(ret: pd.DataFrame, styles: pd.DataFrame) -> pd.DataFrame:
    period = pd.to_datetime(ret.index).to_period("M")
    out = pd.DataFrame(np.nan, index=ret.index, columns=ret.columns)
    design = styles.reindex(ret.index)
    for _, labels in ret.groupby(period).groups.items():
        if len(labels) < 15:
            continue
        y = ret.loc[labels].to_numpy(dtype=np.float64)
        raw = design.loc[labels, ["mkt", "smb", "hml"]].to_numpy(dtype=np.float64)
        good = np.isfinite(raw).all(axis=1)
        if good.sum() < 15:
            continue
        x = np.column_stack([np.ones(int(good.sum())), raw[good]])
        target = y[good]
        beta = _panel_beta(x, target, min_obs=15)
        resid = target - x @ beta
        m2 = np.nanmean(resid**2, axis=0)
        m3 = np.nanmean(resid**3, axis=0)
        skew = m3 / np.power(m2, 1.5)
        skew = np.where(np.isfinite(skew), skew, np.nan)
        out.loc[labels[-1], :] = skew
    return out


def coskewness(monthly: pd.DataFrame, market: pd.Series) -> pd.DataFrame:
    out = pd.DataFrame(np.nan, index=monthly.index, columns=monthly.columns)
    values = monthly.to_numpy(dtype=np.float64)
    mkt = market.reindex(monthly.index).to_numpy(dtype=np.float64)
    for end in range(60, len(monthly) + 1):
        sl = slice(end - 60, end)
        window = values[sl]
        factor = mkt[sl]
        if np.isfinite(factor).sum() < 36:
            continue
        centered_m = factor - np.nanmean(factor)
        centered = window - np.nanmean(window, axis=0)
        num = np.nanmean(centered * (centered_m[:, None] ** 2), axis=0)
        den = np.nanstd(centered, axis=0) * (np.nanstd(centered_m) ** 2)
        out.iloc[end - 1] = np.where(den > 0, num / den, np.nan)
    return out


def price_delay(ret: pd.DataFrame, market: pd.Series) -> pd.DataFrame:
    out = pd.DataFrame(np.nan, index=ret.index, columns=ret.columns)
    mkt = market.reindex(ret.index)
    period = pd.to_datetime(ret.index).to_period("M")
    ends = ret.groupby(period).tail(1).index
    values = ret.to_numpy(dtype=np.float64)
    factor = mkt.to_numpy(dtype=np.float64)
    positions = {stamp: i for i, stamp in enumerate(ret.index)}
    for stamp in ends:
        end = positions[stamp]
        start = end - 251
        if start < 4:
            continue
        y = values[start : end + 1]
        f = factor[start : end + 1]
        lagged = [f]
        for lag in range(1, 5):
            lagged.append(factor[start - lag : end + 1 - lag])
        full = np.column_stack([np.ones(len(f)), *lagged])
        plain = np.column_stack([np.ones(len(f)), f])
        good = np.isfinite(full).all(axis=1)
        if good.sum() < 120:
            continue
        out.loc[stamp] = _delay_ratio(full[good], plain[good], y[good])
    return out


def _panel_beta(design: np.ndarray, target: np.ndarray, min_obs: int) -> np.ndarray:
    """每列收益对同一组因子回归。该列里的缺失日不进入回归。"""
    design = np.asarray(design, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if target.ndim == 1:
        target = target.reshape(-1, 1)
    n_obs, n_coef = design.shape
    n_cols = target.shape[1]
    beta = np.full((n_coef, n_cols), np.nan, dtype=np.float64)
    if n_obs == 0 or n_cols == 0:
        return beta
    finite = np.isfinite(target)
    counts = finite.sum(axis=0)
    need = max(int(min_obs), n_coef)
    complete = counts == n_obs
    if n_obs >= need and complete.any():
        beta[:, complete] = _solve_finite(design, target[:, complete])
    for col in np.flatnonzero((counts >= need) & ~complete):
        rows = finite[:, col]
        beta[:, col] = _solve_finite(design[rows], target[rows, col : col + 1])[:, 0]
    return beta


def _solve_finite(design: np.ndarray, target: np.ndarray) -> np.ndarray:
    target = np.asarray(target, dtype=np.float64)
    if target.ndim == 1:
        target = target.reshape(-1, 1)
    n_coef = design.shape[1]
    n_cols = target.shape[1]
    failed = np.full((n_coef, n_cols), np.nan, dtype=np.float64)
    if design.shape[0] < n_coef or n_cols == 0:
        return failed
    try:
        coef, *_ = np.linalg.lstsq(
            np.ascontiguousarray(design),
            np.ascontiguousarray(target),
            rcond=None,
        )
        return coef
    except np.linalg.LinAlgError:
        if n_cols == 1:
            return failed
        for col in range(n_cols):
            failed[:, col] = _solve_finite(design, target[:, col : col + 1])[:, 0]
        return failed


def _delay_ratio(full: np.ndarray, plain: np.ndarray, target: np.ndarray) -> np.ndarray:
    def r2(design: np.ndarray) -> np.ndarray:
        beta = _panel_beta(design, target, min_obs=120)
        fitted = design @ beta
        sse = np.nansum((target - fitted) ** 2, axis=0)
        counts = np.isfinite(target).sum(axis=0)
        means = np.divide(
            np.nansum(target, axis=0),
            counts,
            out=np.zeros(counts.shape, dtype=np.float64),
            where=counts > 0,
        )
        sst = np.nansum((target - means) ** 2, axis=0)
        ok = np.isfinite(beta).all(axis=0) & (sst > 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            score = 1.0 - sse / sst
        return np.where(ok & np.isfinite(score), score, np.nan)

    full_r = r2(full)
    plain_r = r2(plain)
    with np.errstate(divide="ignore", invalid="ignore"):
        delay = 1.0 - plain_r / full_r
    return np.where((full_r > 0) & np.isfinite(delay), delay, np.nan)


def trend_factor(close: pd.DataFrame, monthly: pd.DataFrame) -> pd.DataFrame:
    period = pd.to_datetime(close.index).to_period("M")
    signals = []
    for window in _TREND_WINDOWS:
        ratio = close / close.rolling(window, min_periods=window).mean() - 1.0
        last = ratio.groupby(period).last()
        ends = month_ends(close.index)
        last.index = pd.to_datetime(ends.reindex(last.index).to_numpy())
        signals.append(last.reindex(monthly.index))
    out = pd.DataFrame(np.nan, index=monthly.index, columns=monthly.columns)
    y = monthly
    for i, stamp in enumerate(monthly.index):
        if i < 2:
            continue
        prev = monthly.index[i - 1]
        older = monthly.index[i - 2]
        current = [item.loc[prev] for item in signals]
        lagged = [item.loc[older] for item in signals]
        target = y.loc[prev]
        mask = target.notna()
        for series in lagged:
            mask = mask & series.notna()
        if int(mask.sum()) < len(_TREND_WINDOWS) + 5:
            continue
        xx = np.column_stack(
            [np.ones(int(mask.sum()))]
            + [series.loc[mask].to_numpy(dtype=np.float64) for series in lagged]
        )
        yy = target.loc[mask].to_numpy(dtype=np.float64)
        try:
            beta, *_ = np.linalg.lstsq(xx, yy, rcond=None)
        except np.linalg.LinAlgError:
            continue
        live = pd.Series(True, index=monthly.columns)
        for series in current:
            live = live & series.notna()
        if not live.any():
            continue
        now = np.column_stack(
            [np.ones(int(live.sum()))]
            + [series.loc[live].to_numpy(dtype=np.float64) for series in current]
        )
        out.loc[stamp, live] = now @ beta
    return out
