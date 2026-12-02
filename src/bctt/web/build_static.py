"""Dựng web tĩnh tạm thời: nhúng outputs/scores/scores_fy2025.json vào web/templates/loc_co_phieu.html
-> web/dist/loc_co_phieu.html (mở thẳng bằng trình duyệt). Khi chuyển sang back end, bỏ bước nhúng và để
template gọi API trả về cùng cấu trúc JSON."""
import json

from bctt.config import SCORES, WEB


def main():
    tpl = (WEB / "templates" / "loc_co_phieu.html").read_text(encoding="utf-8")
    data = json.dumps(json.load(open(SCORES / "scores_fy2025.json", encoding="utf-8")),
                      ensure_ascii=False, separators=(",", ":"))
    out = WEB / "dist" / "loc_co_phieu.html"
    out.write_text(tpl.replace("__DATA__", data), encoding="utf-8")
    print("web:", out, f"{out.stat().st_size/1024:.0f} KB")


if __name__ == "__main__":
    main()
