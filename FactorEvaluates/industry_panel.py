"""兼容原有行业读取入口和可注入的数据源。"""
from RiskModel.industry import INDUSTRY_SRC, _fill_code_panel, _read_members
from RiskModel.industry import load_code_panel as _load


def load_code_panel(storage, dates, symbols, src=INDUSTRY_SRC, level="l1"):
    return _load(storage, dates, symbols, src, level, reader=_read_members)


def load_l1_code_panel(storage, dates, symbols, src=INDUSTRY_SRC):
    return load_code_panel(storage, dates, symbols, src, "l1")
