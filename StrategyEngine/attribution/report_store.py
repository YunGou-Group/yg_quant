"""Keep full JSON exports compatible while serving history and charts separately."""

import json
import logging
import os
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Mapping


def attribution_path(snapshot):
    snapshot = Path(snapshot)
    return snapshot.with_name(f"{snapshot.stem}_attribution.json")


def is_current_report(data):
    attr = data.get("attribution") if isinstance(data, Mapping) else None
    sections = attr.get("sections") if isinstance(attr, Mapping) else None
    return isinstance(sections, Mapping) and all(
        isinstance(sections.get(key), Mapping) for key in ("factor", "industry")
    )


def _signature(path):
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns


def _write(path, *records):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf-8")
    try:
        with tmp as f:
            for record in records:
                f.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")))
                f.write("\n")
        os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def _view_path(path):
    return path.with_suffix(path.suffix + ".view")


def save_report(path, report, make_view):
    _write(path, report)
    if path.suffix.lower() == ".json" and is_current_report(report):
        try:
            _write(_view_path(path), [1, *_signature(path)], make_view(report))
        except (OSError, TypeError, ValueError):
            logging.getLogger(__name__).warning("归因视图缓存写入失败，保留完整报告", exc_info=True)


def cached_view(path, *, header_only=False):
    try:
        with _view_path(path).open(encoding="utf-8") as f:
            if json.loads(f.readline()) == [1, *_signature(path)]:
                if header_only:
                    return True
                data = json.load(f)
                if isinstance(data, dict):
                    return data
    except (OSError, ValueError):
        pass
    return None


@lru_cache(maxsize=64)
def _legacy_status(path, signature):
    # Only retain a boolean, never a potentially very large parsed report.
    with path.open(encoding="utf-8") as f:
        return is_current_report(json.load(f))


def current_path(snapshot):
    path = attribution_path(snapshot)
    if not path.is_file() or path.stat().st_mtime_ns < Path(snapshot).stat().st_mtime_ns:
        raise FileNotFoundError(f"回测 {Path(snapshot).stem} 还没有对应的归因结果")
    return path


def has_attribution(snapshot):
    try:
        path = current_path(snapshot)
        return cached_view(path, header_only=True) or _legacy_status(path, _signature(path))
    except (OSError, ValueError):
        return False
