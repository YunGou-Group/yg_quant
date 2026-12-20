"""Optional, cross-sectional transforms. Raw panels stay unchanged."""
from . import cs


class Pipeline:
    """Compose callables, e.g. Pipeline(cs.mad, cs.zscore).

    Bind transform-specific options with functools.partial. Use the same
    pipeline on each historical cross section and the current cross section.
    """

    def __init__(self, *steps):
        if not all(callable(step) for step in steps):
            raise TypeError("预处理步骤必须可调用")
        self.steps = steps

    def __call__(self, values, mask=None):
        for step in self.steps:
            values = step(values, mask=mask)
        return values


__all__ = ["cs", "Pipeline"]
