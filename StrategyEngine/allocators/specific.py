"""Convert calibrated stock forecasts into risk-budgeted long-only targets."""
from dataclasses import dataclass

import numpy as np

from RiskModel.specific import STYLES
from StrategyEngine.holdings import TargetHoldings


@dataclass(frozen=True)
class Budget:
    n: int = 100
    max_weight: float = .02
    style: float = .2
    industry: float = .02
    turnover: float = .35
    penalty: float = 1.
    risk: float = 1.
    buffer: float = 2.
    coverage: float = .95

    def __post_init__(self):
        if (self.n < 1 or not 0 < self.max_weight <= 1 or self.n*self.max_weight < 1-1e-8
                or not 0 < self.coverage <= 1 or not 0 <= self.turnover <= 1
                or self.buffer < 1 or min(self.style, self.industry, self.penalty, self.risk) < 0
                or not np.isfinite(list(vars(self).values())).all()):
            raise ValueError("无效风险预算，请检查持仓数、个股上限、换手及风格行业约束")


def expected_cost(delta, capital, commission, stamp, slippage, min_commission):
    trades = delta[np.abs(delta) > 1e-8]
    return (np.maximum(np.abs(trades)*commission, min_commission/capital).sum()
            + slippage*np.abs(trades).sum() + stamp*np.maximum(-trades, 0).sum())


def risk_inputs(ctx):
    x = np.column_stack([ctx.market("risk_" + k) for k in STYLES])
    ids = ctx.market("risk_industry")
    bench = ctx.market("risk_benchmark")
    ok = np.isfinite(x).all(axis=1) & (ids >= 0)
    return x, ids, bench, ok


def allocate(ctx, alpha, budget, rates, horizon):
    """Budget is enforced on targets. Actual holdings can drift or fail to fill."""
    import cvxpy as cp

    if "CLARABEL" not in cp.installed_solvers():
        raise RuntimeError("特异策略需要 CLARABEL 求解器，请按 requirements.txt 更新 cvxpy 和 clarabel")
    x, ids, bench, ok = risk_inputs(ctx)
    mass = bench[ok].sum()
    if not np.isfinite(mass) or mass < budget.coverage:
        return TargetHoldings.hold(ctx, "insufficient_benchmark_coverage")
    b = np.where(ok, bench/mass, 0.)
    old = ctx.position
    eligible = ok & ctx.universe() & np.isfinite(alpha)
    ranked = np.flatnonzero(eligible)
    ranked = ranked[np.argsort(-alpha[ranked], kind="stable")]
    if len(ranked)*budget.max_weight < 1-1e-8:
        return TargetHoldings.hold(ctx, "insufficient_candidates")
    # Include benchmark representatives and incumbent holdings beyond the top N.
    keep = old > 0
    candidates = set(ranked[:budget.n*4])
    candidates.update(np.flatnonzero(eligible & keep))
    groups = np.unique(ids[ok])
    for code in groups:
        sector = ranked[ids[ranked] == code]
        take = int(np.ceil(b[ids == code].sum()*budget.n*2)) + 2
        candidates.update(sector[:take])
        candidates.update(sector[np.argsort(-b[sector], kind="stable")[:take]])
    idx = np.array(sorted(candidates))
    bench_style = b[ok] @ x[ok]
    bench_industry = np.array([b[ids == code].sum() for code in groups])
    bounds = budget.style * np.array([.75, .75, .5, 1, 1, .75, 1, 1, 1, 1])
    # Shrink short specific variance histories toward the cross-sectional median.
    ret = ctx.history("specific_cc", 60)
    count = np.isfinite(ret).sum(axis=0)
    ss = np.nansum(ret**2, axis=0)
    prior = np.median(ss[count > 0]/count[count > 0]) if count.any() else .0004
    var = horizon * (ss + 20*prior)/(count + 20)
    unit = rates["commission"] + rates["slippage"]
    buffered = keep & eligible
    buffered[ranked[int(budget.n * budget.buffer):]] = False

    def solve(cols):
        industry = (ids[cols, None] == groups).astype(float)
        w = cp.Variable(len(cols), nonneg=True)
        delta = w - old[cols]
        turnover = cp.norm1(delta) + max(0., old.sum()-old[cols].sum())
        constraints = [cp.sum(w) == 1, w <= budget.max_weight,
                       cp.abs(x[cols].T @ w - bench_style) <= bounds,
                       cp.abs(industry.T @ w - bench_industry) <= budget.industry]
        if old.sum() > .5:
            constraints.append(turnover <= 2*budget.turnover)
        risk = cp.sum(cp.multiply(var[cols], cp.square(w-b[cols])))
        cost = unit*turnover + rates["stamp"]*cp.sum(cp.pos(-delta))
        retention = unit * (buffered[cols] @ cp.minimum(w, old[cols]))
        objective = alpha[cols] @ w - budget.risk*risk - budget.penalty*(cost-retention)
        problem = cp.Problem(cp.Maximize(objective), constraints)
        try:
            problem.solve(solver="CLARABEL")
        except cp.error.SolverError:
            return None
        if problem.status not in ("optimal", "optimal_inaccurate") or w.value is None:
            return None
        weights = np.zeros(len(alpha))
        weights[cols] = np.where(w.value > 1e-8, w.value, 0.)
        weights /= weights.sum()
        if (not np.isfinite(weights).all() or weights.max() > budget.max_weight+1e-6
                or np.any(np.abs(weights[cols] @ x[cols] - bench_style) > bounds+1e-6)
                or np.any(np.abs(weights[cols] @ industry - bench_industry) > budget.industry+1e-6)
                or (old.sum() > .5 and np.abs(weights-old).sum() > 2*budget.turnover+1e-6)):
            return None
        return weights

    target = solve(idx)
    if target is not None and (target > 0).sum() > budget.n:
        # Keep a representative in each materially weighted industry, then re-solve.
        must = []
        for code, share in zip(groups, bench_industry):
            sector = idx[ids[idx] == code]
            k = int(np.ceil(max(0., share-budget.industry-1e-9)/budget.max_weight))
            must.extend(sector[np.argsort(-target[sector])[:k]])
        rest = np.setdiff1d(idx, must)
        cols = np.r_[np.asarray(must, dtype=int), rest[np.argsort(-target[rest])[:budget.n-len(must)]]]
        target = solve(cols) if len(must) <= budget.n else None
    if target is None:
        return TargetHoldings.hold(ctx, "risk_budget_infeasible")
    delta = target-old
    # A hold is only admissible if it also respects the risk budget.
    compliant = (old.sum() > .98 and not np.any(keep & ~eligible)
                 and old.max() <= budget.max_weight and keep.sum() <= budget.n
                 and np.all(np.abs(old[ok] @ x[ok]-bench_style) <= bounds)
                 and all(abs(old[ids == g].sum()-v) <= budget.industry
                         for g, v in zip(groups, bench_industry)))
    if compliant:
        gain = delta @ np.nan_to_num(alpha)
        gain -= budget.risk * (var @ ((target-b)**2-(old-b)**2))
        if gain <= budget.penalty * expected_cost(delta, ctx.value, **rates):
            return TargetHoldings.hold(ctx, "gain_below_cost")
    return TargetHoldings.rebalance(ctx, target)
