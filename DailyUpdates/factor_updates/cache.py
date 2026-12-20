"""因子计算的缓存生命周期。引擎自行注册清理函数，调度器无需导入具体引擎。"""
from collections import OrderedDict
from collections.abc import MutableMapping


_cleaners = {}


def register_cleanup(fn):
    _cleaners[fn.__module__, fn.__name__] = fn
    return fn


def clear_factor_caches():
    # 仅在串行批次间或线程池已退出后调用。
    for clear in tuple(_cleaners.values()):
        clear()


class PanelCache(MutableMapping):
    """按数值区域大小限制单个缓存，锁由所属引擎持有。"""

    def __init__(self, max_bytes=768 * 1024**2):
        self.max_bytes = max_bytes
        self._entries = OrderedDict()
        self._bytes = 0

    def __getitem__(self, key):
        value, _ = self._entries[key]
        self._entries.move_to_end(key)
        return value

    def __setitem__(self, key, value):
        # 不调用 to_numpy，避免混合类型面板在计量时发生合并复制。
        size = len(value) * sum(dtype.itemsize for dtype in value.dtypes)
        if key in self._entries:
            del self[key]
        if size > self.max_bytes:
            return
        while self._bytes + size > self.max_bytes:
            del self[next(iter(self._entries))]
        self._entries[key] = (value, size)
        self._bytes += size

    def __delitem__(self, key):
        _, size = self._entries.pop(key)
        self._bytes -= size

    def __iter__(self):
        return iter(tuple(self._entries))

    def __len__(self):
        return len(self._entries)
