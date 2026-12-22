"""Strict long-only specific-return screening from an existing batch evaluation."""
import argparse
from copy import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd

from DataStore import FactorPanelLoader
from FactorEvaluates.specific_book import diagnostics, initial_screen, passes, redundancy, profile
from RiskModel.specific import mature_labels
from Strategies.topk import FactorTopK
from StrategyEngine import Engine, PanelStore
from Universes.catalog import default_benchmark


def run_book(panel, signal, start, stop, n, period, cash, capture=False):
    # Shallow slices share the immutable market/risk inputs, never portfolio state.
    p = copy(panel)
    p.dates = panel.dates[start:stop]
    p.active_index = 0
    p.active_start = p.dates[0]
    p.market = {key: arr[start:stop] for key, arr in panel.market.items()}
    p.mask = panel.mask[start:stop]
    p.factors = {"signal": signal[start:stop]}
    return Engine(p, initial_cash=cash, dense=False, capture=capture).run(
        FactorTopK("signal", n=n, rebalance=str(period)))


def profiles(panel, loader, first, cut, period, n):
    labels = mature_labels(*(panel.market[k][:cut] for k in
                             ("specific_cc", "specific_day", "specific_night")), period)
    for name, direction in first.direction.items():
        if not np.isfinite(direction) or not direction:
            continue
        raw = loader.load(name, start_date=panel.dates[0], end_date=panel.dates[cut-1])
        raw.index = pd.to_datetime(raw.index).strftime("%Y-%m-%d")
        signal = raw.reindex(index=panel.dates[:cut], columns=panel.symbols).to_numpy()*direction
        stats = profile(signal, panel.mask, labels, panel.market["risk_benchmark"], period, n)
        yield dict(factor=("-" if direction < 0 else "") + name, **stats)


def screen(run, out, split, n=50, period=None, cash=1_000_000, benchmark=None, phases=5, profile_only=False):
    run, out = Path(run), Path(out)
    meta = json.loads((run / "meta/run.json").read_text(encoding="utf-8"))
    horizon = int(meta["horizon"])
    period = horizon if period is None else period
    if min(n, period, cash, phases) <= 0:
        raise ValueError("持仓数、调仓周期、资金和起点数必须为正")
    benchmark = benchmark or default_benchmark(meta["universe"])
    if not benchmark:
        raise ValueError("请指定有历史成分权重的基准")
    first = initial_screen(pd.read_parquet(run / "daily/residual.parquet"),
                           pd.read_parquet(run / "daily/attr_coverage.parquet"), split, horizon)
    panel = PanelStore.load(start=meta["start"], end=meta["end"], universe=meta["universe"],
                            specific_benchmark=benchmark)
    cut = np.searchsorted(panel.dates, split)
    if len(panel.dates)-cut < 2:
        raise ValueError("验证期过短")
    out.mkdir(parents=True, exist_ok=False)
    first.to_csv(out / "preselection.csv", index_label="factor")
    config = dict(run=str(run), split=split, n=n, period=period, cash=cash, benchmark=benchmark,
                  phases=min(phases,period), universe=meta["universe"], horizon=horizon,
                  market_generation=panel.source_info["market_generation"])
    (out / "settings.json").write_text(json.dumps(config, indent=2), encoding="utf8")
    loader = FactorPanelLoader()
    if profile_only:
        data = pd.DataFrame(profiles(panel, loader, first, cut, period, n))
        data.to_csv(out / "profiles.csv", index=False)
        return data
    books, results, validation = {}, [], []
    candidates = first[first.candidate].direction
    for i, (name, sign) in enumerate(candidates.items(), 1):
        raw = loader.load(name, start_date=panel.dates[0], end_date=panel.dates[-1])
        raw.index = pd.to_datetime(raw.index).strftime("%Y-%m-%d")
        signal = raw.reindex(index=panel.dates, columns=panel.symbols).to_numpy() * sign
        coverage = (np.isfinite(signal[:cut]) & panel.mask[:cut]).sum()/max(1, panel.mask[:cut].sum())
        factor = ("-" if sign < 0 else "") + name
        dev = run_book(panel, signal, 0, cut, n, period, cash)
        stats = diagnostics(dev.equity())
        good = passes(stats) and coverage >= .85
        row = dict(factor=factor, signal_coverage=coverage, **stats, selected=False)
        if good:
            hits = [stats["net_specific"] > 0]
            for offset in np.arange(1, min(period, phases))*period//min(period, phases):
                alt = run_book(panel, signal, offset, cut, n, period, cash)
                hits.append(diagnostics(alt.equity())["net_specific"] > 0)
            row["phase_hit"] = np.mean(hits)
            row["selected"] = row["phase_hit"] >= .8
        results.append(row)
        pd.DataFrame(results).to_csv(out / "development.csv", index=False)
        if row["selected"]:
            dev = run_book(panel, signal, 0, cut, n, period, cash, True)
            holdings = set(zip(dev.positions.date, dev.positions.symbol))
            trades = {(t["date"], t["symbol"], t["side"]) for t in dev.trade_rows if t["filled"]}
            books[factor] = dev.equity().net_specific, holdings, trades
            val = run_book(panel, signal, cut, len(panel.dates), n, period, cash)
            validation.append(dict(factor=factor, **diagnostics(val.equity())))
        print(f"[{i}/{len(candidates)}] {factor} net={stats['net_specific']:.2%} selected={row['selected']}", flush=True)
    redundancy(books).to_csv(out / "redundancy.csv", index=False)
    pd.DataFrame(validation, columns=None if validation else ["factor"]).to_csv(out / "validation.csv", index=False)
    (out / "selected.json").write_text(json.dumps(list(books)), encoding="utf8")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--split", required=True, help="验证期首日 YYYY-MM-DD")
    parser.add_argument("--n", type=int, default=50)
    parser.add_argument("--period", type=int)
    parser.add_argument("--cash", type=float, default=1_000_000)
    parser.add_argument("--benchmark")
    parser.add_argument("--profile-only", action="store_true", help="开发期费前分层、头部和尾部诊断")
    parser.add_argument("--phases", type=int, default=5)
    screen(**vars(parser.parse_args()))
