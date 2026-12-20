"""回测默认费率。分层与组合筛选仅用线性近似，无法按订单计最低佣金。"""

COMMISSION = 0.0001
STAMP = 0.0005
SLIPPAGE = 0.0009
MIN_COMMISSION = 5.0

BUY_RATE = COMMISSION + SLIPPAGE
SELL_RATE = BUY_RATE + STAMP
ROUND_TRIP_BPS = (BUY_RATE + SELL_RATE) * 10_000


def default_costs(*, stamp: float = STAMP) -> dict:
    """每次返回独立参数，场内基金可以覆盖印花税。"""
    return {
        "commission": COMMISSION,
        "stamp": stamp,
        "slippage": SLIPPAGE,
        "min_commission": MIN_COMMISSION,
    }
