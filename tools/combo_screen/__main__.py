#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""python -m tools.combo_screen：费后多头种子 + 组合整体残差费后 RankIC 搜索。"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import List, Optional, Sequence

for _p in Path(__file__).resolve().parents:
    if (_p / "yg_quant_repo.py").is_file():
        if str(_p) not in sys.path:
            sys.path.insert(0, str(_p))
        break
else:
    raise RuntimeError("找不到 yg_quant 仓库根目录（缺少 yg_quant_repo.py）")
from yg_quant_repo import relaunch_as_module

relaunch_as_module("tools.combo_screen")

from DataStore import default_adjust
from tools.combo_screen.load import filter_names, prepare_screen
from tools.combo_screen.search import ScreenConfig, SearchResult, explore, format_factor_leg
from tools.combo_screen._pool import (
    DEFAULT_IC_MIN,
    DEFAULT_ICIR_MIN,
    DEFAULT_MONO_MIN,
    load_passing_names,
)

_LOG = logging.getLogger("combo_screen")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "从费后多头种子池随机抽一个起点。因子先做 3 倍标准差去极值和截面 z-score，"
            "再按对组合整体的残差费后 RankIC 贪心生长一条因子组合。"
            "默认只在最新兼容全库评估里 |RankIC|、|RankIC IR|、|秩单调性| 方向一致且同时过线的因子中探索。"
            "可用 --icir-min 再要求残差 ICIR 过线"
        )
    )
    parser.add_argument("--start", default="2016-01-01", help="信号起点")
    parser.add_argument("--end", help="信号终点，默认也限制可用行情。只保留已实现的标签")
    parser.add_argument("--as-of", help="行情及评估标签截止日，默认与 --end 相同，均省略则使用最新数据")
    parser.add_argument("--workers", type=int, default=1, help="并行搜索线程数，默认 1 以控制内存")
    parser.add_argument("--out", type=Path, help="另存 JSON，记录参数、评估来源和逐步入选结果")
    parser.add_argument("--horizon", type=int, default=5, help="远期收益持有交易日 N")
    parser.add_argument("--universe", default="all", help="股票池，与回测相同")
    parser.add_argument("--only", default=None, help="只使用这些因子，逗号分隔，支持 prefix*")
    parser.add_argument("--exclude", default=None, help="排除这些因子，逗号分隔，支持 prefix*")
    parser.add_argument(
        "--eval-pool",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="只用最新全库评估过线的因子；--no-eval-pool 改搜整个因子库",
    )
    parser.add_argument("--eval-run", default=None, help="指定评估 run_id；默认取 computed_at 最新的一次")
    parser.add_argument("--eval-ic-min", type=float, default=DEFAULT_IC_MIN, help="评估池 |RankIC| 下限，默认 0.02")
    parser.add_argument("--eval-icir-min", type=float, default=DEFAULT_ICIR_MIN, help="评估池 |RankIC IR| 下限，默认 0.20")
    parser.add_argument("--eval-mono-min", type=float, default=DEFAULT_MONO_MIN, help="评估池 |秩单调性| 下限，默认 0.80")
    parser.add_argument("--rounds", type=int, default=1, help="探索轮数，每轮一条组合")
    parser.add_argument("--seed", type=int, default=None, help="随机数种子，默认取当前时间")
    parser.add_argument("--n-quantiles", type=int, default=10, help="顶组所用的分层数")
    parser.add_argument("--min-per-bin", type=int, default=10, help="顶组最少股票数")
    parser.add_argument("--min-obs", type=int, default=20, help="单日 RankIC 最少股票数")
    parser.add_argument("--min-ic-days", type=int, default=20, help="费后 RankIC 最少有效日")
    parser.add_argument("--min-return-days", type=int, default=20, help="费后多头收益最少有效日")
    parser.add_argument("--cost-bps", type=float, default=ScreenConfig.cost_bps, help="换手对应的完整买卖费率，单位 bp")
    parser.add_argument("--buy-rate", type=float, default=ScreenConfig.buy_rate, help="首日买入费率")
    parser.add_argument("--seed-min", type=float, default=0.0, help="种子的费后多头收益必须严格高于该值")
    parser.add_argument(
        "--ic-min",
        type=float,
        default=0.0,
        help="对当前组合全体回归后的残差费后 RankIC 必须严格高于该值",
    )
    parser.add_argument(
        "--icir-min",
        type=float,
        default=None,
        help="残差费后 RankIC 的 ICIR（均值/样本标准差）必须严格高于该值；不传则不限制",
    )
    parser.add_argument("--adjust", default=None, help="开盘价复权，默认与 YG_QUANT_PRICE_ADJUST 一致")
    return parser


def config_from_args(args) -> ScreenConfig:
    seed = time.time_ns() if args.seed is None else int(args.seed)
    return ScreenConfig(
        n_quantiles=args.n_quantiles,
        min_per_bin=args.min_per_bin,
        min_obs=args.min_obs,
        min_ic_days=args.min_ic_days,
        min_return_days=args.min_return_days,
        cost_bps=args.cost_bps,
        buy_rate=args.buy_rate,
        seed_min=args.seed_min,
        ic_min=args.ic_min,
        icir_min=args.icir_min,
        rounds=args.rounds,
        seed=seed,
    )


def combination_lines(result: SearchResult) -> List[str]:
    """每条组合一行，可直接粘贴到 ``--factor``。反向因子带减号。"""
    seen = set()
    lines: List[str] = []
    for item in result.rounds:
        signs = list(item.signs)
        if len(signs) != len(item.names):
            signs = [1.0] * len(item.names)
        text = ",".join(
            format_factor_leg(name, sign) for name, sign in zip(item.names, signs)
        )
        if not text or text in seen:
            continue
        seen.add(text)
        lines.append(text)
    return lines


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stderr,
    )
    try:
        cfg = config_from_args(args)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    if args.workers < 1:
        raise SystemExit("--workers 至少为 1")
    if args.eval_run and not args.eval_pool:
        raise SystemExit("--eval-run 与 --no-eval-pool 不能同时使用")
    args.adjust = (args.adjust or default_adjust()).strip().lower()
    args.as_of = args.as_of or args.end
    chosen = None
    _LOG.info("随机数种子 %s", cfg.seed)
    only = _split_csv(args.only)
    exclude = _split_csv(args.exclude)
    if args.eval_pool:
        try:
            chosen, pool = load_passing_names(
                args.eval_run,
                horizon=args.horizon,
                universe=args.universe,
                adjust=args.adjust,
                as_of=args.as_of,
                end=args.end,
                ic_min=args.eval_ic_min,
                icir_min=args.eval_icir_min,
                mono_min=args.eval_mono_min,
            )
        except (FileNotFoundError, ValueError) as exc:
            raise SystemExit(str(exc)) from exc
        only = filter_names(pool, only, exclude)
        exclude = None
        _LOG.info(
            "评估池 %s 过线 %s 个，进入组合搜索 %s 个",
            chosen.get("run_id"),
            len(pool),
            len(only),
        )
        if not only:
            raise SystemExit("评估过线因子与 --only/--exclude 没有交集")
    _LOG.info(
        "装载因子 %s ~ %s horizon=%s universe=%s",
        args.start,
        args.end or "最新",
        args.horizon,
        args.universe,
    )
    try:
        loaded = prepare_screen(
            start=args.start,
            end=args.end,
            horizon=args.horizon,
            universe=args.universe,
            only=only,
            exclude=exclude,
            adjust=args.adjust,
            as_of=args.as_of,
        )
    except (RuntimeError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
    workers = args.workers
    _LOG.info("有效信号截至 %s，行情截至 %s", loaded.signal_end, loaded.load_end)
    _LOG.info(
        "面板 %s 日 × %s 只，因子 %s 个，种子扫描和组合生长各 %s 线程",
        len(loaded.dates),
        len(loaded.symbols),
        len(loaded.names),
        workers,
    )
    dropped: list = []

    def _progress(stage: str, done: int, total: int) -> None:
        if done != total and done % 25 != 0:
            return
        if stage == "seed":
            _LOG.info("种子扫描 %s/%s", done, total)
        else:
            _LOG.info("尝试候选 %s/%s", done, total)

    try:
        result = explore(
            loaded.names,
            loaded.read,
            loaded.forward,
            cfg,
            drop_empty=True,
            dropped=dropped,
            progress=_progress,
            workers=workers,
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    lines = combination_lines(result)
    _LOG.info("空因子跳过 %s 个，种子 %s 个，组合 %s 条", len(dropped), len(result.seeds), len(lines))
    if args.out:
        record = {
            "arguments": {k: v for k, v in vars(args).items() if k != "out"},
            "config": asdict(cfg),
            "evaluation": {k: chosen.get(k) for k in (
                "run_id", "start", "end", "primary_label_end", "computed_at"
            )} if chosen else None,
            "signal_start": str(loaded.dates[0]),
            "signal_end": loaded.signal_end,
            "load_end": loaded.load_end,
            "candidates": loaded.names,
            "dropped": dropped,
            "result": asdict(result),
        }
        payload = json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(payload + "\n", encoding="utf-8")
    for line in lines:
        print(line)
    return 0


def _split_csv(text: Optional[str]):
    if text is None or str(text).strip() == "":
        return None
    return [part.strip() for part in str(text).split(",") if part.strip()]


if __name__ == "__main__":
    raise SystemExit(main())
