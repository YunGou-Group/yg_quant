#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""组合筛选的合成数据测试。不读行情库。"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tools.combo_screen.load import (
    LoadedScreen,
    align_panels,
    drop_empty,
    filter_names,
    label_window,
    load_screen,
    match_factor_name,
)
from tools.combo_screen.metrics import (
    after_cost_rank_ic,
    cost_adjusted_forward,
    daily_ic_icir,
    daily_quantiles,
    daily_rank_ic,
    has_after_cost_ic,
    long_book,
    preprocess_factor,
    residualize,
    residualize_on,
    usable_factor,
)
from tools.combo_screen.search import (
    ScreenConfig,
    SearchResult,
    explore,
    grow_combination,
    search_combinations,
    seed_pool,
)
from tools.combo_screen.__main__ import build_parser, combination_lines, config_from_args, main
from tools.combo_screen.search import format_factor_leg
from tools.combo_screen.metrics import both_after_cost_means
from DataStore.factor_scatter import build_plan, expand_payload
from DailyUpdates.storage.bin_storage import Column
from FactorEvaluates.matrix_utils import rank_ic_pairwise
from FactorEvaluates.matrix_utils import assign_quantiles

_REPO = Path(__file__).resolve().parents[2]


def _z(values: np.ndarray) -> np.ndarray:
    out = np.asarray(values, dtype=np.float64)
    out = out - out.mean()
    return out / out.std()


def _tile(row: np.ndarray, n_dates: int) -> np.ndarray:
    return np.tile(np.asarray(row, dtype=np.float64), (n_dates, 1))


def _world():
    """s 与 u 截面正交。远期收益同时含这两条腿。"""
    n_dates, n_stocks = 24, 20
    raw_s = np.linspace(-1.0, 1.0, n_stocks)
    raw_u = raw_s ** 2
    raw_u = raw_u - raw_u.mean()
    zs, zu = _z(raw_s), _z(raw_u)
    forward = _tile(0.02 * zs + 0.02 * zu, n_dates)
    panels = {
        "s": _tile(zs, n_dates),
        "u": _tile(zu, n_dates),
        "copy_s": _tile(1.0e6 * zs + 9.0, n_dates),
        "copy_u": _tile(50.0 * zu + 3.0, n_dates),
        "flat": np.full((n_dates, n_stocks), 100.0),
        "down": _tile(-zs, n_dates),
        "both": _tile(zs + zu, n_dates),
    }
    return panels, forward


def _cfg(**kwargs) -> ScreenConfig:
    base = dict(
        n_quantiles=4,
        min_per_bin=5,
        min_obs=10,
        min_ic_days=10,
        min_return_days=10,
        cost_bps=11.2,
        buy_rate=0.00031,
        seed_min=0.0,
        ic_min=0.0,
        rounds=1,
        seed=0,
    )
    base.update(kwargs)
    return ScreenConfig(**base)


def _ic_kwargs(cfg: ScreenConfig) -> dict:
    return dict(
        n_quantiles=cfg.n_quantiles,
        min_per_bin=cfg.min_per_bin,
        min_obs=cfg.min_obs,
        min_days=cfg.min_ic_days,
        ic_min=cfg.ic_min,
        cost_bps=cfg.cost_bps,
        buy_rate=cfg.buy_rate,
    )


class _SeqRng:
    def __init__(self, picks):
        self._picks = list(picks)
        self.shuffles = 0

    def choice(self, names):
        del names
        return self._picks.pop(0)

    def shuffle(self, order):
        order.sort()
        self.shuffles += 1


def test_quantiles_follow_eval_bins_and_skip_short_rows():
    row = np.array([1.0, 3.0, np.nan, 2.0, 4.0])
    labels = daily_quantiles(row[None, :], 2)
    valid = np.isfinite(row)
    expect = assign_quantiles(row[valid], 2)
    assert np.array_equal(labels[0, valid], expect)
    assert labels[0, ~valid] == 0
    short = np.array([[1.0, np.nan, np.nan]])
    assert np.all(daily_quantiles(short, 2) == 0)


def test_preprocess_winsorizes_then_zscores_without_mutating():
    row = np.concatenate([np.linspace(-0.2, 0.2, 30), np.array([10.0, np.nan])])
    panel = np.vstack([row, row])
    original = panel.copy()
    out = preprocess_factor(panel)
    assert np.array_equal(panel, original, equal_nan=True)
    finite = np.isfinite(row)
    mu = row[finite].mean()
    sd = row[finite].std()
    clipped = np.clip(row, mu - 3.0 * sd, mu + 3.0 * sd)
    clipped = clipped[finite]
    assert clipped.max() == pytest.approx(mu + 3.0 * sd)
    assert clipped.max() < 10.0
    expect = (clipped - clipped.mean()) / clipped.std()
    assert np.allclose(out[0, finite], expect)
    assert not np.isfinite(out[:, ~finite]).any()
    assert abs(out[0, finite].mean()) < 1e-10
    assert out[0, finite].std() == pytest.approx(1.0)
    raw_z = (row[finite] - mu) / sd
    assert out[0, finite].max() < raw_z.max()

    flat = np.full((2, 5), 4.0)
    flat[0, 0] = np.nan
    assert not np.isfinite(preprocess_factor(flat)).any()
    with pytest.raises(ValueError):
        preprocess_factor(np.array([1.0, 2.0, 3.0]))

    panels, _forward = _world()
    prepared_s = preprocess_factor(panels["s"])
    assert np.allclose(preprocess_factor(panels["copy_s"]), prepared_s)
    assert np.allclose(preprocess_factor(panels["down"]), -prepared_s)
    assert np.array_equal(panels["s"], _world()[0]["s"])


def test_usable_factor_blanks_flat_rows_only():
    varying = np.array([[1.0, 2.0, 3.0, 4.0], [5.0, 1.0, np.nan, 9.0]])
    kept = usable_factor(varying)
    assert np.allclose(kept[0], varying[0])
    flat = np.full((2, 4), 1.0e6)
    flat[1, 3] = np.nan
    assert not np.isfinite(usable_factor(flat)).any()
    tiny = np.array([[1.0, np.nan, 2.0]])
    assert not np.isfinite(usable_factor(tiny)).any()
    with pytest.raises(ValueError):
        usable_factor(np.array([1.0, 2.0, 3.0]))


def test_residual_removes_linear_copy_and_keeps_orthogonal_leg():
    panels, _forward = _world()
    original = panels["copy_s"].copy()
    incumbent = panels["s"].copy()
    resid = residualize(panels["copy_s"], panels["s"])
    assert not np.isfinite(resid).any()
    assert np.array_equal(panels["copy_s"], original)
    assert np.array_equal(panels["s"], incumbent)

    kept = residualize(panels["both"], panels["s"])
    day = kept[0]
    finite = np.isfinite(day)
    assert abs(np.corrcoef(day[finite], panels["u"][0, finite])[0, 1]) > 0.99
    assert abs(np.corrcoef(day[finite], panels["s"][0, finite])[0, 1]) < 1e-8

    constant_x = np.full_like(panels["s"], 3.0)
    demeaned = residualize(panels["s"], constant_x)
    assert np.nanmax(np.abs(demeaned)) > 0

    with pytest.raises(ValueError):
        residualize(panels["s"], panels["s"][:, :5])


def test_joint_residual_removes_the_span_of_the_combo():
    panels, _forward = _world()
    spanned = residualize_on(panels["both"], [panels["s"], panels["u"]])
    assert not np.isfinite(spanned).any()

    single = residualize_on(panels["both"], [panels["s"]])
    assert np.allclose(single, residualize(panels["both"], panels["s"]), equal_nan=True)

    duplicated = residualize_on(panels["u"], [panels["s"], panels["copy_s"]])
    reference = residualize(panels["u"], panels["s"])
    assert np.allclose(duplicated, reference, equal_nan=True)

    rng = np.random.default_rng(0)
    noise = rng.normal(size=panels["s"].shape[1])
    span = np.column_stack([np.ones(noise.size), panels["s"][0], panels["u"][0]])
    noise_coef, *_ = np.linalg.lstsq(span, noise, rcond=None)
    ortho = noise - span @ noise_coef
    y = _tile(0.2 * panels["s"][0] + ortho, panels["s"].shape[0]).copy()
    y[:, 0] = np.nan
    x1 = panels["s"].copy()
    x1[:, 1] = np.nan
    got = residualize_on(y, [x1, panels["u"]])
    for day in range(y.shape[0]):
        mask = np.isfinite(y[day]) & np.isfinite(x1[day]) & np.isfinite(panels["u"][day])
        design = np.column_stack(
            [np.ones(int(mask.sum())), x1[day, mask], panels["u"][day, mask]]
        )
        coef, *_ = np.linalg.lstsq(design, y[day, mask], rcond=None)
        expect = y[day].copy()
        expect[:] = np.nan
        expect[mask] = y[day, mask] - design @ coef
        assert np.allclose(got[day], expect, equal_nan=True, atol=1e-8)

    with pytest.raises(ValueError, match="已有因子"):
        residualize_on(panels["s"], [])
    with pytest.raises(ValueError):
        residualize_on(panels["s"], [panels["u"], panels["s"][:, :5]])


def test_long_book_charges_buy_then_turnover_and_matches_adjusted_mean():
    factor = np.array(
        [
            [1.0, 2.0, 3.0, 4.0],
            [1.0, 2.0, 4.0, 3.0],
            [4.0, 3.0, 2.0, 1.0],
        ]
    )
    forward = np.array(
        [
            [0.01, 0.02, 0.03, 0.04],
            [0.02, 0.01, 0.05, 0.04],
            [0.08, 0.07, 0.02, 0.01],
        ]
    )
    buy_rate = 0.02
    cost_bps = 100.0
    book = long_book(
        factor,
        forward,
        n_quantiles=2,
        min_per_bin=2,
        cost_bps=cost_bps,
        buy_rate=buy_rate,
    )
    labels = daily_quantiles(factor, 2)
    top = [labels[t] == 2 for t in range(3)]
    assert book.gross[0] == pytest.approx(forward[0, top[0]].mean())
    assert book.net[0] == pytest.approx(book.gross[0] - buy_rate)
    assert not np.isfinite(book.turnover[0])
    assert book.turnover[1] == pytest.approx(0.0)
    assert book.net[1] == pytest.approx(book.gross[1])
    turnover = 1.0 - np.sum(top[2] & top[1]) / np.sum(top[2])
    assert book.turnover[2] == pytest.approx(turnover)
    assert turnover == pytest.approx(1.0)
    assert book.net[2] == pytest.approx(book.gross[2] - turnover * cost_bps / 10_000.0)

    adjusted = cost_adjusted_forward(
        factor,
        forward,
        n_quantiles=2,
        min_per_bin=2,
        cost_bps=cost_bps,
        buy_rate=buy_rate,
    )
    for t in range(3):
        assert adjusted[t, top[t]].mean() == pytest.approx(book.net[t])
    assert np.allclose(adjusted[1], forward[1])

    untouched = cost_adjusted_forward(
        factor,
        forward,
        n_quantiles=2,
        min_per_bin=3,
        cost_bps=cost_bps,
        buy_rate=buy_rate,
    )
    assert np.allclose(untouched, forward)
    empty = long_book(
        factor,
        forward,
        n_quantiles=2,
        min_per_bin=3,
        cost_bps=cost_bps,
        buy_rate=buy_rate,
    )
    assert not np.isfinite(empty.net).any()
    assert np.isnan(empty.mean_net(1))


def test_zero_cost_rank_ic_matches_gross_and_positive_factor_stays_positive():
    panels, forward = _world()
    cfg = _cfg(cost_bps=0.0, buy_rate=0.0)
    gross = daily_rank_ic(panels["s"], forward, min_obs=cfg.min_obs)
    net = after_cost_rank_ic(
        panels["s"],
        forward,
        n_quantiles=cfg.n_quantiles,
        min_per_bin=cfg.min_per_bin,
        min_obs=cfg.min_obs,
        cost_bps=0.0,
        buy_rate=0.0,
    )
    assert np.allclose(gross, net)
    assert float(net.mean()) > 0.5
    charged = after_cost_rank_ic(
        panels["s"],
        forward,
        n_quantiles=cfg.n_quantiles,
        min_per_bin=cfg.min_per_bin,
        min_obs=cfg.min_obs,
        cost_bps=cfg.cost_bps,
        buy_rate=cfg.buy_rate,
    )
    assert charged[1:].mean() == pytest.approx(gross[1:].mean())
    ok, mean = has_after_cost_ic(panels["s"], forward, **_ic_kwargs(cfg))
    assert ok and mean > 0.5
    reject, _mean = has_after_cost_ic(
        panels["s"], forward, **{**_ic_kwargs(cfg), "min_days": 10_000}
    )
    assert not reject


def test_seed_pool_keeps_high_after_cost_long_books():
    panels, forward = _world()
    cfg = _cfg()
    seeds, signs = seed_pool(panels, forward, cfg)
    assert set(seeds) == {"s", "u", "copy_s", "copy_u", "both", "down"}
    assert signs["s"] == 1 and signs["down"] == -1
    assert seeds["copy_s"] == pytest.approx(seeds["s"])
    assert seeds["down"] == pytest.approx(seeds["s"])
    assert seeds["copy_u"] == pytest.approx(seeds["u"])
    assert "flat" not in seeds

    same, _same_signs = seed_pool(panels, forward, _cfg(seed_min=seeds["s"]))
    assert "s" not in same and "copy_s" not in same and "down" not in same
    still, _still_signs = seed_pool(panels, forward, _cfg(seed_min=seeds["u"] - 1e-8))
    assert "u" in still

    forward_s = _tile(panels["s"][0] * 0.02, forward.shape[0])
    only_s, only_signs = seed_pool(panels, forward_s, cfg)
    assert {"s", "copy_s", "both", "down"} <= set(only_s)
    assert "flat" not in only_s
    assert only_signs["down"] == -1
    assert only_signs["s"] == 1
    assert only_s["down"] == pytest.approx(only_s["s"])

    sparse = np.full_like(panels["s"], np.nan)
    sparse[:2] = panels["s"][:2]
    assert "sparse" not in seed_pool({**panels, "sparse": sparse}, forward, cfg)[0]
    assert "s" not in seed_pool(panels, forward, _cfg(min_per_bin=100))[0]


def test_admission_uses_joint_residual_and_rejects_copies():
    panels, forward = _world()
    cfg = _cfg()
    prepared_u = preprocess_factor(panels["u"])
    prepared_s = preprocess_factor(panels["s"])
    ok, mean = has_after_cost_ic(
        residualize(prepared_u, prepared_s), forward, **_ic_kwargs(cfg)
    )
    assert ok and mean > 0
    blocked, _mean = has_after_cost_ic(
        residualize(prepared_u, prepared_s),
        forward,
        **{**_ic_kwargs(cfg), "ic_min": mean},
    )
    assert not blocked
    allowed, _mean = has_after_cost_ic(
        residualize(prepared_u, prepared_s),
        forward,
        **{**_ic_kwargs(cfg), "ic_min": mean - 1e-8},
    )
    assert allowed

    copy_first = grow_combination("s", ["copy_u", "u"], panels, forward, cfg)
    assert copy_first.names == ["s", "copy_u"]
    signal_first = grow_combination("s", ["u", "copy_u"], panels, forward, cfg)
    assert signal_first.names == ["s", "u"]
    assert signal_first.signs == [1.0, 1.0]
    assert [item.name for item in signal_first.admissions] == ["u"]
    assert signal_first.admissions[0].residual_ic == pytest.approx(mean)

    mild = panels["s"] + 0.5 * panels["u"]
    extended = {**panels, "mild": mild}
    spanned = grow_combination("s", ["u", "mild"], extended, forward, cfg)
    assert spanned.names == ["s", "u"]

    mild_first = grow_combination("s", ["mild", "u"], extended, forward, cfg)
    assert mild_first.names == ["s", "mild"]
    assert mild_first.admissions[0].residual_ic > 0

    no_copy = grow_combination("s", ["copy_s", "u"], panels, forward, cfg)
    assert no_copy.names == ["s", "u"]

    with pytest.raises(KeyError):
        grow_combination("missing", ["s"], panels, forward, cfg)
    with pytest.raises(KeyError):
        grow_combination("s", ["missing"], panels, forward, cfg)


def test_search_draws_one_random_combo_without_mutating_panels():
    panels, forward = _world()
    cfg = _cfg(seed=7)
    before = {name: values.copy() for name, values in panels.items()}
    fwd = forward.copy()
    first = search_combinations(panels, forward, cfg)
    second = search_combinations(panels, forward, cfg)
    assert len(first.rounds) == 1
    assert first.rounds[0].names[0] == first.rounds[0].start
    assert first.rounds[0].start in first.seeds
    assert [item.names for item in first.rounds] == [item.names for item in second.rounds]
    for name, values in panels.items():
        assert np.array_equal(values, before[name])
    assert np.array_equal(forward, fwd)

    rng = _SeqRng(["s"])
    drawn = search_combinations(panels, forward, cfg, rng=rng)
    assert [item.start for item in drawn.rounds] == ["s"]
    assert rng.shuffles == 1
    assert drawn.rounds[0].names[0] == "s"
    assert drawn.rounds[0].signs[0] == 1
    assert drawn.rounds[0].seed_return == pytest.approx(drawn.seeds["s"])
    expect = grow_combination(
        "s",
        sorted(name for name in panels if name != "s"),
        panels,
        forward,
        cfg,
        seed_return=drawn.seeds["s"],
    )
    assert drawn.rounds[0].names == expect.names
    assert drawn.rounds[0].signs == expect.signs

    alone = {"s": panels["s"]}
    single = search_combinations(alone, forward, _cfg())
    assert single.rounds[0].names == ["s"]
    assert single.rounds[0].admissions == []

    quiet = search_combinations({"flat": panels["flat"]}, forward, cfg)
    assert quiet.seeds == {}
    assert quiet.rounds == []
    flipped = search_combinations(
        {"down": panels["down"], "flat": panels["flat"]}, forward, cfg
    )
    assert set(flipped.seeds) == {"down"}
    assert flipped.seed_signs["down"] == -1
    assert flipped.rounds[0].names == ["down"]
    assert combination_lines(flipped) == ["-down"]

    with pytest.raises(ValueError):
        search_combinations({}, forward, cfg)
    with pytest.raises(ValueError):
        search_combinations({"s": panels["s"][:, :4]}, forward, cfg)


def test_parallel_growth_matches_serial_admission_order():
    panels, forward = _world()
    names = list(panels)

    def read(name):
        return panels[name]

    cfg = _cfg(seed=3)
    serial = explore(names, read, forward, cfg, workers=1)
    parallel = explore(names, read, forward, cfg, workers=4)
    assert len(serial.rounds) == 1
    assert parallel.rounds[0].names == serial.rounds[0].names
    assert parallel.rounds[0].signs == serial.rounds[0].signs
    assert [item.residual_ic for item in parallel.rounds[0].admissions] == [
        item.residual_ic for item in serial.rounds[0].admissions
    ]
    assert len(parallel.rounds[0].names) > 1


def test_config_rejects_bad_thresholds():
    with pytest.raises(ValueError):
        _cfg(n_quantiles=1)
    with pytest.raises(ValueError):
        _cfg(min_per_bin=0)
    with pytest.raises(ValueError):
        _cfg(min_obs=2)
    with pytest.raises(ValueError):
        _cfg(min_return_days=0)
    with pytest.raises(ValueError, match="探索轮数"):
        _cfg(rounds=0)
    with pytest.raises(ValueError):
        _cfg(cost_bps=-1)
    with pytest.raises(ValueError):
        _cfg(ic_min=float("nan"))
    with pytest.raises(ValueError, match="ICIR"):
        _cfg(icir_min=float("nan"))


def test_name_filter_and_label_window():
    assert match_factor_name("alpha001", "alpha*")
    assert not match_factor_name("alpha001", "")
    assert not match_factor_name("alpha001", "beta*")
    names = filter_names(
        ["alpha001", "alpha002", "style_size"],
        only=["alpha*", "style_size"],
        exclude=["alpha002"],
    )
    assert names == ["alpha001", "style_size"]
    assert filter_names(["a", "b"]) == ["a", "b"]

    days = [f"2020-01-{day:02d}" for day in range(1, 11)]
    signal, load = label_window(days, "2020-01-04", 2)
    assert signal == "2020-01-04"
    assert load == "2020-01-07"
    snapped, _load = label_window(days, "2020-01-04 15:00", 1)
    assert snapped == "2020-01-04"
    end, load_end = label_window(["2020-01-03", "2020-01-01", "2020-01-01"], None, 5)
    assert end == "2020-01-03"
    assert load_end == "2020-01-03"
    with pytest.raises(ValueError):
        label_window([], None, 1)
    with pytest.raises(ValueError):
        label_window(days, "2019-01-01", 1)
    with pytest.raises(ValueError):
        label_window(days, None, 0)


def test_align_panels_masks_and_drops_empty():
    forward = pd.DataFrame(
        [[0.3, 0.4], [0.1, 0.2]],
        index=["2020-01-02", "2020-01-01"],
        columns=["B", "A"],
    )
    factor = pd.DataFrame([[1.0, 9.0]], index=["2020-01-01"], columns=["A", "C"])
    mask = pd.DataFrame(
        [[True, False], [True, True]],
        index=["2020-01-01", "2020-01-02"],
        columns=["A", "B"],
    )
    dates, symbols, panels, fwd = align_panels({"alpha": factor}, forward, mask)
    assert list(dates) == ["2020-01-01", "2020-01-02"]
    assert list(symbols) == ["B", "A"]
    assert np.isnan(fwd[0, 0]) and fwd[0, 1] == pytest.approx(0.2)
    assert np.isnan(panels["alpha"][0, 0]) and panels["alpha"][0, 1] == pytest.approx(1.0)
    assert not np.isfinite(panels["alpha"][1]).any()

    kept, dropped = drop_empty(
        {"alpha": panels["alpha"], "empty": np.full_like(fwd, np.nan)}
    )
    assert list(kept) == ["alpha"]
    assert dropped == ["empty"]
    with pytest.raises(ValueError):
        align_panels({}, pd.DataFrame(), None)


def test_load_screen_aligns_forward_without_a_database(monkeypatch):
    days = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2020-01-01", periods=12)]

    class Storage:
        def list_trade_dates(self, start_date=None, end_date=None):
            del end_date
            start = pd.Timestamp(start_date).strftime("%Y-%m-%d")
            return [day for day in days if day >= start]

    class Market:
        def __init__(self):
            self.storage = Storage()

        def load_field(self, field, start_date=None, end_date=None, adjust=None):
            assert field == "open"
            seen["adjust"] = adjust
            seen["end"] = pd.Timestamp(end_date).strftime("%Y-%m-%d")
            start = pd.Timestamp(start_date).strftime("%Y-%m-%d")
            end = pd.Timestamp(end_date).strftime("%Y-%m-%d")
            use = [day for day in days if start <= day <= end]
            values = np.arange(1, len(use) + 1, dtype=np.float64)
            frame = np.column_stack([values, values * 2.0])
            return pd.DataFrame(frame, index=use, columns=["SZ000001", "SZ000002"])

    class Loader:
        def __init__(self, factor_dir=None):
            del factor_dir

        def list_factors(self):
            return ["alpha001", "alpha002", "alpha_empty"]

        def load_many(self, names, start_date=None, end_date=None, symbols=None):
            idx = pd.Index(pd.bdate_range(start_date, end_date))
            out = {}
            for name in names:
                if name == "alpha_empty":
                    out[name] = pd.DataFrame(np.nan, index=idx, columns=list(symbols))
                else:
                    out[name] = pd.DataFrame(
                        np.arange(len(idx), dtype=np.float64)[:, None],
                        index=idx,
                        columns=[symbols[0]],
                    )
            return out

    def build_mask(name, dates, symbols, open_panel, storage, **kwargs):
        del name, open_panel, storage, kwargs
        return pd.DataFrame(True, index=list(dates), columns=list(symbols))

    seen = {}
    monkeypatch.setattr("DataStore.MarketPanelLoader", Market)
    monkeypatch.setattr("DataStore.factor_panel_loader.FactorPanelLoader", Loader)
    monkeypatch.setattr("Universes.catalog.build_mask", build_mask)

    loaded = load_screen(
        start="2020-01-01",
        end="2020-01-15",
        horizon=2,
        universe="all",
        only=["alpha*"],
        exclude=["alpha002"],
        adjust="hfq",
    )
    assert seen["adjust"] == "hfq"
    assert loaded.signal_end <= "2020-01-15"
    assert loaded.load_end >= loaded.signal_end
    assert set(loaded.panels) == {"alpha001"}
    assert loaded.dropped == ["alpha_empty"]
    assert loaded.forward.shape == loaded.panels["alpha001"].shape
    assert np.isfinite(loaded.forward).any()
    clipped = load_screen(
        start=days[0], end=days[-1], horizon=2, universe="all", as_of=days[7]
    )
    assert seen["end"] == clipped.load_end == days[7]
    assert clipped.signal_end == clipped.dates[-1] == days[4]
    assert np.isfinite(clipped.forward[-1]).all()

    with pytest.raises(ValueError, match="没有匹配到因子"):
        load_screen(
            start="2020-01-01",
            end=None,
            horizon=2,
            universe="all",
            only=["beta*"],
        )
    with pytest.raises(ValueError, match="horizon"):
        load_screen(start="2020-01-01", end=None, horizon=0, universe="all")


def test_cli_seed_defaults_to_time_and_keeps_explicit_value(monkeypatch):
    monkeypatch.setattr("tools.combo_screen.__main__.time.time_ns", lambda: 123456789)
    timed = config_from_args(build_parser().parse_args([]))
    assert timed.seed == 123456789
    fixed = config_from_args(build_parser().parse_args(["--seed", "7"]))
    assert fixed.seed == 7


def test_cli_prints_combinations(monkeypatch, capsys, tmp_path):
    panels, forward = _world()
    cfg = _cfg()
    result = search_combinations(panels, forward, cfg)
    lines = combination_lines(result)
    assert lines
    formatted = [
        ",".join(format_factor_leg(name, sign) for name, sign in zip(item.names, item.signs))
        for item in result.rounds
    ]
    assert lines == list(dict.fromkeys(formatted))

    class _Prepared:
        dates = pd.Index([f"2020-01-{day:02d}" for day in range(1, forward.shape[0] + 1)])
        symbols = pd.Index([f"S{i:02d}" for i in range(forward.shape[1])])
        names = list(panels)
        signal_end = "2020-01-24"
        load_end = "2020-01-31"

        def read(self, name):
            return panels[name]

    prepared = _Prepared()
    prepared.forward = forward
    monkeypatch.setattr("tools.combo_screen.__main__.prepare_screen", lambda **kwargs: prepared)
    code = main(
        [
            "--seed",
            "0",
            "--n-quantiles",
            "4",
            "--min-per-bin",
            "5",
            "--min-obs",
            "10",
            "--min-ic-days",
            "10",
            "--min-return-days",
            "10",
            "--no-eval-pool",
            "--out", str(tmp_path / "result.json"),
        ]
    )
    assert code == 0
    printed = [line for line in capsys.readouterr().out.splitlines() if line.strip()]
    assert printed == lines
    report = json.loads((tmp_path / "result.json").read_text(encoding="utf-8"))
    assert report["config"]["seed"] == 0
    assert report["load_end"] == prepared.load_end
    assert report["result"]["rounds"][0]["names"] == result.rounds[0].names

    monkeypatch.setattr(
        "tools.combo_screen.__main__.prepare_screen",
        lambda **kwargs: (_ for _ in ()).throw(AssertionError("不应装载行情")),
    )
    with pytest.raises(SystemExit, match="探索轮数"):
        main(["--rounds", "0"])

    monkeypatch.setattr(
        "tools.combo_screen.__main__.prepare_screen",
        lambda **kwargs: (_ for _ in ()).throw(RuntimeError("没有行情")),
    )
    with pytest.raises(SystemExit, match="没有行情"):
        main(["--no-eval-pool"])


def test_eval_pool_limits_names_before_loading(monkeypatch):
    seen = {}

    def _prepare(**kwargs):
        seen["only"] = list(kwargs["only"])
        seen["exclude"] = kwargs["exclude"]

        class _Prepared:
            dates = pd.Index(["2020-01-01"])
            symbols = pd.Index(["S00"])
            names = list(kwargs["only"])
            forward = np.zeros((1, 1))
            signal_end = "2020-01-01"
            load_end = "2020-01-02"

            def read(self, name):
                return np.zeros((1, 1))

        return _Prepared()

    monkeypatch.setattr("tools.combo_screen.__main__.prepare_screen", _prepare)
    monkeypatch.setattr(
        "tools.combo_screen.__main__.load_passing_names",
        lambda *args, **kwargs: ({"run_id": "eval1"}, ["alpha001", "style_size", "down"]),
    )
    monkeypatch.setattr(
        "tools.combo_screen.__main__.explore",
        lambda *args, **kwargs: SearchResult(seeds={}, rounds=[]),
    )
    code = main(["--only", "alpha*", "--seed", "0"])
    assert code == 0
    assert seen["only"] == ["alpha001"]
    assert seen["exclude"] is None

    monkeypatch.setattr(
        "tools.combo_screen.__main__.prepare_screen",
        lambda **kwargs: (_ for _ in ()).throw(AssertionError("空池不应装载行情")),
    )
    with pytest.raises(SystemExit, match="没有交集"):
        main(["--only", "missing*", "--seed", "0"])


def test_module_help_and_discovery():
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    proc = subprocess.run(
        [sys.executable, "-m", "tools.combo_screen", "--help"],
        cwd=_REPO,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        check=False,
    )
    assert proc.returncode == 0
    assert "费后" in proc.stdout
    assert "ICIR" in proc.stdout

    from StrategyEngine.catalog import by_name
    from FactorEvaluates.metric_discoverer import MetricDiscoverer

    assert "combo_screen" not in by_name()
    assert "combo_screen" not in {item.get_name() for item in MetricDiscoverer().metrics}


def test_icir_gate_uses_sample_std_and_rejects_unstable_residual():
    steady = np.array([0.2, 0.2, 0.2, 0.2])
    assert daily_ic_icir(steady) == float("inf")
    noisy = np.array([0.4, -0.2, 0.4, -0.2])
    assert daily_ic_icir(noisy) == pytest.approx(float(noisy.mean() / noisy.std(ddof=1)))
    assert daily_ic_icir(np.array([0.2, np.nan])) != daily_ic_icir(np.array([0.2, np.nan]))

    panels, forward = _world()
    cfg = _cfg()
    kwargs = _ic_kwargs(cfg)
    stable, _mean = has_after_cost_ic(panels["s"], forward, **kwargs, icir_min=5)
    assert stable

    flip = panels["u"].copy()
    flip[::4] *= -1
    residual = residualize(preprocess_factor(flip), preprocess_factor(panels["s"]))
    loose, mean = has_after_cost_ic(residual, forward, **kwargs, icir_min=0)
    assert loose and mean > 0
    series = after_cost_rank_ic(
        residual,
        forward,
        n_quantiles=cfg.n_quantiles,
        min_per_bin=cfg.min_per_bin,
        min_obs=cfg.min_obs,
        cost_bps=cfg.cost_bps,
        buy_rate=cfg.buy_rate,
    )
    icir = daily_ic_icir(series)
    assert np.isfinite(icir)
    blocked, _blocked_mean = has_after_cost_ic(residual, forward, **kwargs, icir_min=icir)
    assert not blocked
    allowed, _allowed_mean = has_after_cost_ic(
        residual, forward, **kwargs, icir_min=icir - 1e-8
    )
    assert allowed

    extended = {**panels, "flip": flip}
    assert grow_combination("s", ["flip"], extended, forward, _cfg(icir_min=0)).names == [
        "s",
        "flip",
    ]
    assert grow_combination("s", ["flip"], extended, forward, _cfg(icir_min=icir)).names == ["s"]


def test_negative_direction_is_prefixed_for_strategy_cli():
    panels, forward = _world()
    cfg = _cfg()
    grown = grow_combination("down", ["u", "flat"], panels, forward, cfg)
    assert grown.names == ["down", "u"]
    assert grown.signs == [-1.0, 1.0]
    assert format_factor_leg("down", -1) == "-down"
    assert combination_lines(type("R", (), {"rounds": [grown]})()) == ["-down,u"]

    from Strategies._factor_combo import parse_factor_list

    assert parse_factor_list("-down,u") == [("down", -1.0), ("u", 1.0)]
    positive, negative = both_after_cost_means(
        panels["down"], forward, **_ic_kwargs(cfg)
    )
    direct = has_after_cost_ic(-panels["down"], forward, **_ic_kwargs(cfg))
    assert negative[0] and negative[1] == pytest.approx(direct[1])
    assert positive[1] < 0


def test_daily_rank_ic_matches_pairwise_with_ties():
    rng = np.random.default_rng(1)
    factor = rng.normal(size=(6, 12))
    forward = rng.normal(size=(6, 12))
    forward[0, 3] = forward[0, 4] = 0.2
    forward[1, :4] = 0.0
    factor[2, 5] = np.nan
    forward[2, 6] = np.nan
    forward[3] = np.nan
    got = daily_rank_ic(factor, forward, min_obs=4)
    expect = np.array(
        [rank_ic_pairwise(factor[t], forward[t], min_obs=4)[0] for t in range(factor.shape[0])],
        dtype=np.float64,
    )
    assert np.allclose(got, expect, equal_nan=True)


def test_scatter_respects_listing_delist_and_output_order():
    columns = [
        Column(0, "A", "2020-01-01"),
        Column(1, "B", "2020-01-02"),
        Column(2, "C", "2020-01-01"),
    ]
    calendar = ["2020-01-01", "2020-01-02", "2020-01-03"]
    payload = np.array([1, 3, 4, 5, 6, 7, 8], dtype=np.float32)
    indptr = np.array([0, 2, 5, 7], dtype=np.int64)
    plan = build_plan(calendar, columns, {2: "2020-01-03"}, calendar, ["B", "A"])
    out = expand_payload(payload, indptr, plan, 3)
    assert out.dtype == np.float32
    assert np.isnan(out[0, 0]) and out[0, 1] == pytest.approx(1)
    assert out[1, 0] == pytest.approx(5) and out[1, 1] == pytest.approx(4)
    assert out[2, 0] == pytest.approx(8) and out[2, 1] == pytest.approx(7)
    plan.listed_counts = plan.listed_counts.copy()
    plan.listed_counts[1] = 99
    with pytest.raises(ValueError, match="行宽"):
        expand_payload(payload, indptr, plan, 3)


def test_pool_requires_finite_aligned_signs():
    from ._pool import screen_frame

    frame = pd.DataFrame({
        "factor_name": ["up", "down", "flip", "missing", "bad"],
        "rank_ic_mean": [.04, -.03, .05, np.nan, .06],
        "rank_ic_ir": [.4, -.3, .5, .4, np.inf],
        "mono_score": [.9, -.85, -.9, .8, .9],
    })
    assert screen_frame(frame).names == ("up", "-down")


def test_eval_pool_checks_label_end_and_compatibility(tmp_path):
    from ._pool import pick_newest

    (tmp_path / "summary").mkdir()
    (tmp_path / "summary" / "summary.parquet").touch()
    good = dict(path=str(tmp_path), run_id="good", horizon=5, universe="all", adjust="hfq",
                metrics=["factor_shape", "rank_ic"], end="2023-03-01", primary_label_end="2023-03-09",
                computed_at="2023-03-10")
    later = dict(good, run_id="later", computed_at="2023-03-11", primary_label_end="2023-03-10")
    settings = dict(horizon=5, universe="all", adjust="hfq", as_of="2023-03-09")
    assert pick_newest([good, later], **settings) == good
    with pytest.raises(FileNotFoundError):
        pick_newest([good, later], "later", **settings)
    for diff in [dict(horizon=20), dict(universe="hs300"), dict(adjust="none"),
                 dict(primary_label_end=None), dict(metrics=["rank_ic"])]:
        with pytest.raises(FileNotFoundError):
            pick_newest([dict(good, **diff)], **settings)


def test_projection_to_eval_to_combo_offline(tmp_path, monkeypatch):
    """用真实的投影、变长因子 bin 和评估 parquet 验证 CLI 的截止日。"""
    from DailyUpdates.storage import BinStorage, SQLiteStorage
    from DailyUpdates.storage.market_projection import MarketProjectionWriter
    from FactorEvaluates.batch.batch_eval_runner import BatchEvalRunner

    for var, path in {
        "DATA_DIR": tmp_path, "DB_PATH": tmp_path / "prices.db",
        "FACTOR_DIR": tmp_path / "factors", "MARKET_PROJECTION_DIR": tmp_path / "projection",
        "EVAL_DIR": tmp_path / "eval",
    }.items():
        monkeypatch.setenv("YG_QUANT_" + var, str(path))
    monkeypatch.setenv("YG_QUANT_PRICE_ADJUST", "hfq")
    db = SQLiteStorage(str(tmp_path / "prices.db"))
    dates = pd.bdate_range("2024-01-02", periods=40).strftime("%Y-%m-%d").tolist()
    codes = [f"SZ{i:06d}" for i in range(1, 31)]
    db.upsert_stock_basic(pd.DataFrame({
        "ts_code": [s[2:] + ".SZ" for s in codes], "name": codes,
        "list_date": "20200101", "list_status": "L",
    }))
    pre = pd.bdate_range("2023-06-01", "2023-12-29").strftime("%Y-%m-%d").tolist()
    db.upsert_trade_calendar(pre + dates)
    rng = np.random.default_rng(314)
    shape = (len(dates), len(codes))
    score = rng.normal(size=shape)
    returns = 0.01 * np.roll(score, 2, axis=0) + rng.normal(scale=.005, size=shape)
    prices = 20 * (1 + returns).cumprod(axis=0)
    axis = pd.MultiIndex.from_product([dates, codes], names=["trade_date", "ts_code"]).to_frame(index=False)
    db.upsert_market_data(axis.assign(open=prices.ravel(), close=prices.ravel(), adj_factor=1.0))
    MarketProjectionWriter(db, str(tmp_path / "projection")).rebuild(fields=["open", "close", "adj_factor"])
    store = BinStorage(str(tmp_path / "factors"))
    store.upsert_factor_data("predictor", axis.assign(factor_value=score.ravel()), price_adjust="hfq")
    result = BatchEvalRunner(n_workers=1).run({
        "run_id": "tiny", "start": dates[0], "end": dates[-5], "horizon": 1,
        "factors": ["predictor"], "metrics": ["rank_ic", "factor_shape"], "n_quantiles": 3,
    })
    assert result["meta"]["primary_label_end"] == dates[-3]
    report = tmp_path / "combo.json"
    args = ["--start", dates[0], "--eval-run", "tiny", "--seed", "12", "--horizon", "1",
            "--n-quantiles", "3", "--out", str(report)]
    with pytest.raises(SystemExit, match="兼容"):
        main(args + ["--end", dates[-4]])
    assert main(args + ["--end", dates[-3]]) == 0
    saved = json.loads(report.read_text(encoding="utf-8"))
    assert saved["signal_end"] == dates[-5]
    assert saved["evaluation"]["run_id"] == "tiny"
    assert saved["result"]["rounds"][0]["names"] == ["predictor"]


def test_chunk_boundaries_preserve_turnover_and_tied_reverse_ranks(monkeypatch):
    from . import metrics

    rng = np.random.default_rng(7)
    factor = rng.integers(0, 4, size=(25, 32)).astype(float)
    factor[::3, 5] = np.nan
    forward = rng.normal(scale=.01, size=factor.shape)
    cfg = _cfg()
    kwargs = _ic_kwargs(cfg)
    cost = {k: kwargs[k] for k in ("n_quantiles", "min_per_bin", "cost_bps", "buy_rate")}
    book = long_book(factor, forward, **cost)
    expected = [has_after_cost_ic(sign * factor, forward, **kwargs) for sign in (1, -1)]
    monkeypatch.setattr(metrics, "_BLOCK_CELLS", 64)
    chunked = long_book(factor, forward, **cost)
    np.testing.assert_allclose(chunked.turnover, book.turnover, equal_nan=True)
    np.testing.assert_allclose(chunked.net, book.net, equal_nan=True)
    np.testing.assert_allclose(both_after_cost_means(factor, forward, **kwargs), expected)


def test_cost_defaults_match_execution_and_evaluation():
    from FactorEvaluates.metrics.quantile_metric import DEFAULT_BUY_RATE, DEFAULT_ROUND_TRIP_BPS
    from StrategyEngine.run import cost_defaults
    from StrategyEngine.backtest.executor import OpenFillExecutor

    cli = config_from_args(build_parser().parse_args([]))
    assert cost_defaults()["slippage"] == OpenFillExecutor().slippage == 0.0009
    assert cli.cost_bps == DEFAULT_ROUND_TRIP_BPS == 25.0
    assert cli.buy_rate == DEFAULT_BUY_RATE == 0.001
