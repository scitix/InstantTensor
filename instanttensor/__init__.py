import sys

if sys.platform == "win32":
    from ._internal.windows import Backend, BackendPolicy, safe_open
else:
    from ._internal.loader import Backend, BackendPolicy, safe_open

__all__ = ["Backend", "BackendPolicy", "safe_open"]
