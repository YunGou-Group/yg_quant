"""Explicit single-panel reuse for sequential parameter sweeps."""

from pathlib import Path

from DailyUpdates.storage.bin_storage import BinStorage
from yg_quant_repo import default_db_path, default_factor_dir, default_market_projection_dir

from .panel import PanelStore


def _stamp(path):
    try:
        info = path.stat()
    except FileNotFoundError:
        return path, None
    return path, info.st_size, info.st_mtime_ns


def _version(factors):
    db = default_db_path()
    files = [db, Path(str(db) + "-wal"), default_market_projection_dir() / "CURRENT"]
    if factors:
        root = default_factor_dir()
        files.extend([root / "_factor_meta.json", root / "calendars/day.txt",
                      root / "instruments/columns.idx", root / "instruments/delist.log"])
        for name in factors:
            files.extend(BinStorage.feature_paths(root, name))
    return tuple(map(_stamp, files))


class BacktestDataset:
    """Keep one panel across runs. Strategies, cursors and portfolios are never shared."""

    def __init__(self):
        self.clear()

    def clear(self):
        self._key = self._panel = None

    def load(self, **params):
        # Custom data providers have no file version contract.
        if any(params.get(k) is not None for k in ("market_loader", "factor_loader")):
            return PanelStore.load(**params)
        for name in ("factors", "market_fields"):
            if params.get(name) is not None:
                params[name] = tuple(params[name])
        factors = params.get("factors")
        if params.get("specific_benchmark"):
            from RiskModel.exposure import RAW_STYLE_NAMES
            factors = set(factors or ()).union(RAW_STYLE_NAMES)
        key = (params, _version(factors))
        if key == self._key:
            return self._panel
        self.clear()
        panel = PanelStore.load(**params)
        if key[1] == _version(factors):
            for data in (panel.mask, panel.delist_on, *panel.market.values(), *panel.factors.values()):
                data.setflags(write=False)
            self._key, self._panel = key, panel
        return panel
