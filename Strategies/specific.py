"""Long-only active return models with a common, independently testable allocator."""
import numpy as np

import trading_costs
from RiskModel.specific import mature_labels
from StrategyEngine.allocators.specific import Budget, allocate, expected_cost
from StrategyEngine.allocators.trade_gate import slope
from StrategyEngine.holdings import TargetHoldings
from StrategyEngine.strategy import Strategy, cli_field, n_field, rebalance_field
from Strategies._factor_combo import parse_factor_list, cross_section_z, top_indices
from Strategies._rank_sampling import RankOptions
from Strategies.lgbm import _day_stride, _fit_ranker, _score_model, MIN_GROUPS
from Strategies.lgbm_barra import stack_barra_xy, _feature_z
from Strategies.rebalance_schedule import RebalanceGate, spec_from_cli


def calibration(predictions, labels):
    estimates = [slope(x, y) for x, y in zip(predictions, labels)]
    valid = np.array([v for v in estimates if np.isfinite(v)])
    return max(0., float(valid.mean())) if len(valid) >= 3 else 0.


def ir_weights(hist, signs, mask, labels, bench, horizon, n, capital, rates):
    """Non-overlapping historical long sleeves. Use signal-day membership, never future availability."""
    scores = np.zeros(len(hist))
    dates = range((len(labels)-1) % horizon, len(labels), horizon)
    for j, (panel, sign) in enumerate(zip(hist, signs)):
        old = np.zeros(panel.shape[1])
        returns = []
        for i in dates:
            values = panel[i] * sign
            pick = top_indices(values, mask[i] & np.isfinite(values), n)
            if len(pick) < n:
                continue
            new = np.zeros_like(old)
            new[pick] = 1./n
            cost = expected_cost(new-old, capital, **rates)
            old = new
            ok = np.isfinite(labels[i])
            if new[ok].sum() < .9 or bench[i, ok].sum() < .9:
                continue
            returns.append((new[ok]-bench[i, ok]) @ labels[i, ok] - cost)
        if len(returns) >= 6 and np.std(returns) > 1e-10:
            scores[j] = max(0., np.mean(returns)/np.std(returns, ddof=1))
    return scores / scores.sum() if scores.sum() else scores


def fit_models(hist, signs, mask, labels, length, horizon, options, dual):
    import lightgbm as lgb
    x, y, groups = stack_barra_xy(hist, signs, labels, mask, lookback=length, horizon=horizon,
                                  sampling=options.sampling, group_cap=options.limit,
                                  label=options.label, seed=42+length+horizon)
    if len(groups) < MIN_GROUPS or len(y) < 400 or np.unique(y).size < 2:
        return None
    ranker = _fit_ranker(lgb, x, y, groups, n_jobs=options.jobs, label_scheme=options.label)
    if not dual:
        return ranker, None
    # Estimate bottom-quintile probabilities on representative groups, not a tails sample.
    full, grades, _ = stack_barra_xy(hist, signs, labels, mask, lookback=length,
                                     horizon=horizon, sampling="full")
    classifier = lgb.LGBMClassifier(n_estimators=60, num_leaves=8, learning_rate=.05,
                                    min_child_samples=40, reg_lambda=2., verbosity=-1,
                                    random_state=42, n_jobs=options.jobs)
    classifier.fit(full, (grades == 0).astype(np.int32))
    return ranker, classifier


def predict(hist, signs, mask, i, models, downside):
    x = _feature_z(hist, signs, mask[i], i)
    valid = mask[i] & np.isfinite(x).all(axis=1)
    result = np.full(len(x), np.nan)
    if valid.sum() < 2:
        return result
    ranker, classifier = models
    scores = _score_model(ranker, x[valid])
    scores = (scores - scores.mean()) / max(1e-10, scores.std())
    if classifier is not None:
        p = classifier.predict_proba(x[valid])[:, 1]
        scores -= downside * (p-p.mean()) / max(p.std(), 1e-10)
    result[valid] = scores
    return cross_section_z(result, valid)


class _SpecificStrategy(Strategy):
    requires_specific = True
    name = ""

    @classmethod
    def cli_fields(cls):
        fields = [
            cli_field("factor", "有方向的因子列表", required=True),
            n_field(100, label="最多持仓数"),
            rebalance_field("20"),
            cli_field("lookback", "训练窗口", "int", default=252),
            cli_field("horizon", "预测持有期", "int", default=20),
            cli_field("refit", "重训间隔", "int", default=20),
            cli_field("style_limit", "主动风格上限基数", "float", default=.2),
            cli_field("industry_limit", "行业权重偏离上限", "float", default=.02),
            cli_field("turn_limit", "单边换手上限", "float", default=.35),
            cli_field("cost_penalty", "交易成本惩罚倍数", "float", default=1.),
            cli_field("hold_buffer", "持仓保留排名倍数", "float", default=2.),
        ]
        if cls.name != "specific_ir":
            for field in RankOptions.fields():
                if field["key"] == "rank_sampling":
                    field["default"] = "tails"
                fields.append(field)
        if cls.name == "lgbm_dual":
            fields.append(cli_field("downside", "后20%风险分数惩罚", "float", default=.5))
        return fields

    @classmethod
    def from_cli(cls, args, allocator):
        if args.allocator != "equal":
            raise ValueError("特异策略使用内置风险预算分配器，请保留 allocator 默认值")
        for f in cls.cli_fields():
            if getattr(args, f["key"], None) is None:
                setattr(args, f["key"], f.get("default"))
        return cls(args)

    @classmethod
    def panel_kwargs(cls, args):
        return {"factors": [k for k, _ in parse_factor_list(args.factor)]}

    @classmethod
    def warmup(cls, args):
        return args.lookback + args.horizon*2 + max(60, args.horizon*3) + 2

    @classmethod
    def run_tag(cls, args):
        return f"{cls.name}_n{args.n}_h{args.horizon}_{args.rebalance}"

    def __init__(self, args):
        self.legs = parse_factor_list(args.factor)
        self.horizon, self.lookback, self.refit = args.horizon, args.lookback, args.refit
        self.downside = getattr(args, "downside", 0.)
        if (min(self.horizon, self.refit) < 1 or self.lookback < max(60, self.horizon*6)
                or not np.isfinite(self.downside) or self.downside < 0):
            raise ValueError("预测期和重训间隔须为正，回看至少 60 天且至少覆盖 6 个预测期，惩罚须非负")
        self.gate = RebalanceGate(spec_from_cli(args.rebalance))
        self.rates = {k: getattr(args, k) for k in trading_costs.default_costs()}
        if args.n < 1:
            raise ValueError("最多持仓数必须为正")
        self.budget = Budget(n=args.n, max_weight=min(args.max_weight, 2./args.n),
                             style=args.style_limit, industry=args.industry_limit,
                             turnover=args.turn_limit, penalty=args.cost_penalty,
                             risk=args.risk_aversion, buffer=args.hold_buffer)
        self.capital = args.cash
        self.options = RankOptions.from_args(args) if self.name != "specific_ir" else None
        self.fitted = None
        self.scale = 0.

    def _fit(self, ctx):
        h, length = self.horizon, self.lookback
        # Purged historical predictions for calibration. Then refit on the newest mature data.
        gap = h+1
        validation = max(60, h*3)
        need = length + 2*gap + validation
        history = [ctx.history(k, need) for k, _ in self.legs]
        signs = [sign for _, sign in self.legs]
        mask = ctx.mask_history(need)
        labels = mature_labels(*(ctx.history(k, need) for k in
                                 ("specific_cc", "specific_day", "specific_night")), h)
        if self.options is None:
            bench = ctx.history("risk_benchmark", need)
            self.weights = ir_weights(history, signs, mask, labels[:length], bench,
                                      h, self.budget.n, self.capital, self.rates)
        else:
            self.models = fit_models(history, signs, mask, labels, length, h, self.options,
                                     self.name == "lgbm_dual")
            if self.models is None:
                self.scale = 0.
                return
        idx = range(length+gap, len(labels), _day_stride(h))
        scores = [self._predict(history, signs, mask, i) for i in idx]
        self.scale = calibration(scores, labels[list(idx)])
        if self.scale <= 0:
            return
        start = len(labels)-length
        current = [v[start:] for v in history]
        if self.options is None:
            self.weights = ir_weights(current, signs, mask[start:], labels[start:], bench[start:],
                                      h, self.budget.n, self.capital, self.rates)
            if not self.weights.any():
                self.scale = 0.
        else:
            self.models = fit_models(current, signs, mask[start:], labels[start:], length,
                                     h, self.options, self.name == "lgbm_dual")
            if self.models is None:
                self.scale = 0.

    def _predict(self, hist, signs, mask, i):
        if self.options is not None:
            return predict(hist, signs, mask, i, self.models, self.downside)
        x = _feature_z(hist, signs, mask[i], i)
        valid = np.isfinite(x) & (self.weights > 0)
        denom = valid @ self.weights
        scores = np.divide(np.where(valid, x, 0.) @ self.weights, denom,
                           out=np.full(len(mask[i]), np.nan), where=denom > 0)
        return cross_section_z(scores, mask[i] & np.isfinite(scores))

    def score(self, ctx):
        held = self.gate.skip(ctx)
        if held is not None:
            return held
        if self.fitted is None or ctx._t - self.fitted >= self.refit:
            self._fit(ctx)
            self.fitted = ctx._t
        if self.scale <= 0:
            return TargetHoldings.hold(ctx, "insufficient_or_nonpositive_calibration")
        rows = [ctx.factor(k)[None, :] for k, _ in self.legs]
        forecast = self._predict(rows, [s for _, s in self.legs], ctx.universe()[None, :], 0)
        if not np.isfinite(forecast).any():
            return self.gate.missing(ctx)
        return self.gate.remember(allocate(ctx, forecast*self.scale, self.budget, self.rates, self.horizon))


class SpecificIR(_SpecificStrategy):
    name = "specific_ir"


class LgbmSpecific(_SpecificStrategy):
    name = "lgbm_specific"


class LgbmDual(_SpecificStrategy):
    name = "lgbm_dual"
