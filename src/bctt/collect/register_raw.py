"""Bước THU THẬP: đăng ký kết quả kéo từ WiData MCP vào data/raw/<nhãn>.json.

WiData MCP chạy trong phiên Claude, không gọi được từ script độc lập. Kết quả lớn được công cụ
lưu thành file; script này chỉ copy file đó vào data/raw với tên chuẩn (xem collect/README.md).

Dùng:  python -m bctt.collect.register_raw <thư_mục_tool_results> nhãn=hậu_tố_tên_file ...
"""
import json
import shutil
import sys
from pathlib import Path

from bctt.config import RAW
from bctt.io import load_wi  # noqa: F401  (dùng khi cần kiểm tra nhanh)


def summarize(fn):
    j = json.load(open(fn, encoding="utf-8"))
    if isinstance(j, list):
        j = json.loads(j[0]["text"])
    m, d = j["meta"], j["data"]
    tr = m.get("_truncated")
    return dict(cols=len(d["cot"]), rows=len(d["dong"]), total=m.get("total_count"),
                truncated=bool(tr))


def main(argv):
    src = Path(argv[0])
    for a in argv[1:]:
        label, suffix = a.split("=")
        fn = next(f for f in src.iterdir() if suffix in f.name)
        print(label, fn.name[-24:], summarize(fn))
        shutil.copy(fn, RAW / f"{label}.json")


if __name__ == "__main__":
    main(sys.argv[1:])
