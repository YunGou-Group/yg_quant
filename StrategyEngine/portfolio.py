"""Single source of shares, cash, closing marks and non-trade events."""
from __future__ import annotations

import numpy as np
import pandas as pd

EPS = 1e-9
POSITION_COLUMNS = ["date", "symbol", "shares", "price", "market_value", "weight"]
EVENT_COLUMNS = ["date", "symbol", "event", "shares_delta", "cash_delta", "price",
                 "commission", "tax", "fee", "policy", "reference_price"]


class PortfolioLedger:
    def __init__(self, panel, capital, delist_mode, *, capture=True):
        if delist_mode not in {"zero", "last_price"}:
            raise ValueError("delist_mode 必须是 zero 或 last_price")
        self.mode = delist_mode
        self.capture = capture
        self.symbols = np.asarray(panel.symbols, dtype=object)
        self.shares = np.zeros(len(self.symbols))
        self.cash = float(capital)
        self.mark = np.full(len(self.symbols), np.nan)
        self.last_open = self.mark.copy()
        dates = np.asarray(panel.dates, dtype="U10")
        self.expiry = np.where(panel.delist_on != "", np.searchsorted(dates, panel.delist_on), len(dates))
        self.positions = []
        self.events = []
        self.trades = []
        self.trade_fees = None
        self.delist_fees = 0.0
        self._day_start = 0
        self._marks = []
        self.index = panel.symbol_index
        self.splits = getattr(panel, "splits", {})

    def _record(self, day, i, kind, qty, cash, price, commission=0., tax=0.,
                fee=0., policy="", reference=None):
        if self.capture:
            self.events.append((day, self.symbols[i], kind, qty, cash, price,
                                commission, tax, fee, policy, reference))

    def before_open(self, day, t, dividends, broker):
        split = self.splits.get(day)
        if split is not None:
            for i, multiple in zip(*split):
                held = self.shares[i]
                if held > EPS:
                    self.shares[i] *= multiple
                    self.mark[i] /= multiple
                    self.last_open[i] /= multiple
                    self._record(day, i, "etf_split", self.shares[i] - held, 0., multiple)
        if dividends is not None:
            indices, cash_ps, multipliers = dividends
            for i, payout, mult in zip(indices, cash_ps, multipliers):
                held = self.shares[i]
                if held <= EPS:
                    continue
                if payout:
                    self.cash += held * payout
                    self._record(day, i, "dividend", 0., held * payout, payout)
                if mult > 1:
                    self.shares[i] *= mult
                    self._record(day, i, "stock_dividend", self.shares[i] - held, 0., mult)
                # Suspended on ex-date: carry the ex-rights equivalent, not the old quote.
                self.mark[i] = max(0., self.mark[i] - payout) / mult
                self.last_open[i] = max(0., self.last_open[i] - payout) / mult
        expired = self.expiry <= t
        for i in np.flatnonzero(expired & (self.shares > EPS)):
            qty = self.shares[i]
            ref = self.last_open[i]
            price = ref if self.mode == "last_price" and np.isfinite(ref) else 0.
            gross = price * qty
            fee = tax = 0.
            if gross and hasattr(broker, "order_fee"):
                fee = float(broker.order_fee(np.array([gross]), sell=True)[0])
                tax = gross * getattr(broker, "stamp", 0.)
            self.delist_fees += fee
            self.cash += gross - fee
            self.shares[i] = 0.
            self._record(day, i, "delist", -qty, gross - fee, price, fee-tax, tax,
                         fee, self.mode, ref)
        return expired

    def trade(self, broker, target, symbols, prices, day, up, down):
        shares, cash, report = broker.fill(
            self.shares, self.cash, target, symbols, prices,
            up_limit=up, down_limit=down, date=day, last_px=self.mark,
        )
        self.shares, self.cash = shares, cash
        self.trade_fees = (self.trade_fees or 0.) + report.fee
        if self.capture:
            rows = report.to_rows()
            self.trades.extend(rows)
            for row in rows:
                if abs(row["filled"]) <= EPS:
                    continue
                qty = row["filled"]
                self.events.append((day, row["symbol"], row["side"], qty,
                                    -qty * row["price"] - row["fee"], row["price"],
                                    row["commission"], row["tax"], row["fee"], "", None))
        return report

    def mark_to_market(self, prices, *, opening=False):
        live = np.isfinite(prices) & (prices > 0)
        self.mark[live] = prices[live]
        if opening:
            self.last_open[live] = prices[live]
        amounts = np.where(self.shares > EPS, self.shares * self.mark, 0.)
        total = float(self.cash + amounts.sum())
        if not np.isfinite(total) or np.any(self.shares < -EPS):
            raise ValueError("持仓价格缺失或出现负股数")
        return total, amounts / total if total > 0 else np.zeros_like(amounts)

    def snapshot(self, day, weights):
        if self.capture:
            for row in self.events[self._day_start:]:
                self._marks.append(self.mark[self.index[row[1]]])
            self._day_start = len(self.events)
            idx = np.flatnonzero(self.shares > EPS)
            if idx.size:
                self.positions.append((np.full(idx.size, day, dtype=object), self.symbols[idx],
                                       self.shares[idx], self.mark[idx], weights[idx]))

    def frames(self):
        if self.positions:
            date, symbol, qty, px, weight = [np.concatenate(a) for a in zip(*self.positions)]
            positions = pd.DataFrame(dict(date=date, symbol=symbol, shares=qty, price=px,
                                          market_value=qty * px, weight=weight))
        else:
            positions = pd.DataFrame(columns=POSITION_COLUMNS)
        events = pd.DataFrame(self.events, columns=EVENT_COLUMNS)
        events["close"] = self._marks
        return positions, events
