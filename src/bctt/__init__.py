"""Gói BCTT. Ép stdout/stderr dùng UTF-8 để in tiếng Việt được trên Windows (mặc định cp1252)."""
import sys

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8")
    except Exception:
        pass
