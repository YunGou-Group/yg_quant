"""Diagnostics on non-overlapping realized contributions from actual fills."""
import numpy as np
import pandas as pd

from StrategyEngine.backtest.specific import summarize_specific


def diagnostics(frame):
    stats = summarize_specific(frame)
    if not stats["specific_days"]:
        raise ValueError("没有被风险模型覆盖的交易日")
    rows = frame.iloc[1:]
    net = rows.specific_gross.fillna(0) - rows.specific_cost
    yearly = net.groupby(net.index.str[:4]).sum()
    rolling = net.rolling(252).sum().dropna()
    gross = stats["specific_gross"]
    cost = stats["specific_cost"]
    traded = rows.turnover.sum()
    curve = net.cumsum()
    stats.update(
        net_drawdown=float((curve - curve.cummax().clip(lower=0)).min()),
        positive_year_ratio=float((yearly > 0).mean()),
        rolling_positive_ratio=float((rolling > 0).mean()) if len(rolling) else np.nan,
        cost_consumption=cost/gross if gross > 0 else np.inf,
        break_even_bps=gross/traded*1e4 if traded else np.nan,
        net_per_turnover_bps=net.sum()/traded*1e4 if traded else np.nan,
        turnover_mean=float(rows.turnover.mean()),
        stress_net=gross-1.5*cost, excluding_best=net.sum()-yearly.max(),
        year_concentration=yearly.max()/net.sum() if net.sum() > 0 else np.nan,
        **{"net_"+k: v for k, v in yearly.items()},
    )
    return stats


def passes(stats):
    return (stats["specific_valid_rate"] >= .95 and stats["specific_coverage"] >= .95
            and (stats["net_specific_ir"] or 0) >= .8 and stats["positive_year_ratio"] >= .7
            and stats["rolling_positive_ratio"] >= .65 and stats["cost_consumption"] <= .5
            and stats["stress_net"] > 0 and stats["excluding_best"] > 0)


def initial_screen(residual, coverage, split, horizon):
    """Direction is frozen before the split, including an entry-lag purge."""
    dev = residual.loc[residual.index < split].iloc[:-(horizon+1)]
    if len(dev) < 252 or len(set(dev.index.str[:4])) < 2:
        raise ValueError("开发期至少需要两个年份和 252 个交易日")
    direction = np.sign(dev.mean())
    yearly = dev.groupby(dev.index.str[:4]).mean() * direction
    out = pd.DataFrame(dict(direction=direction, valid=dev.notna().mean(),
                            coverage=coverage.reindex_like(dev).mean(),
                            positive_years=(yearly > 0).mean()))
    out["candidate"] = (out.valid >= .8) & (out.coverage >= .9) & (out.positive_years == 1)
    return out


def redundancy(books):
    """Compare return streams and sparse actual position / trade sets."""
    net = pd.DataFrame({k: v[0] for k, v in books.items()})
    cols = ["left", "right", "specific_corr", "holding_jaccard", "trade_jaccard", "delta_ir"]
    pairs = []
    def similarity(a, b):
        common = len(a & b)
        return common/max(1, len(a)+len(b)-common)
    def ir(x):
        return x.mean()/x.std()*np.sqrt(252) if x.std() > 0 else np.nan
    for i, left in enumerate(net):
        for right in net.columns[i+1:]:
            a, b = books[left], books[right]
            pairs.append((left, right, net[left].corr(net[right]),
                          similarity(a[1], b[1]), similarity(a[2], b[2]),
                          ir((net[left]+net[right])/2)-ir(net[left])))
    return pd.DataFrame(pairs, columns=cols)


def profile(signal, mask, labels, benchmark, period, n):
    """Gross diagnostics only. Select on signals before inspecting outcome coverage."""
    samples = []
    for t in range(0, len(labels), period):
        candidates = np.flatnonzero(mask[t] & np.isfinite(signal[t]))
        if len(candidates) < max(100, n):
            continue
        order = candidates[np.argsort(-signal[t, candidates], kind="stable")]
        y = labels[t]
        ok = np.isfinite(y)
        if benchmark[t, ok].sum() < .9:
            continue
        active = y - np.sum(benchmark[t, ok]*y[ok])
        def mean(idx):
            obs = active[idx]
            return np.nanmean(obs) if np.isfinite(obs).mean() >= .9 else np.nan
        groups = np.array_split(order, 10)
        samples.append(dict(top_n=mean(order[:n]), top_5pct=mean(order[:len(order)//20]),
                            exclude_bottom_20pct=mean(order[:len(order)*4//5]),
                            **{f"Q{10-j}": mean(group) for j, group in enumerate(groups)}))
    if not samples:
        return {"observations": 0}
    frame = pd.DataFrame(samples)
    return dict(observations=len(frame), **frame.mean().to_dict(),
                top_n_valid=int(frame.top_n.count()),
                top_n_hit=float((frame.top_n.dropna() > 0).mean()),
                bottom_loss=float((frame.Q1.dropna() < 0).mean()))
