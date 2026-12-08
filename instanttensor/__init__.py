import sys

from ._internal.loader import Backend, BackendPolicy, safe_open

if sys.platform == "win32":
    from ._internal.windows import safe_open

__all__ = ["Backend", "BackendPolicy", "safe_open"]
