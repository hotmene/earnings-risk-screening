"""Chạy toàn bộ pipeline từ data/raw: python scripts/run_all.py [--from tên_bước]
Bước thu thập (WiData MCP) làm thủ công trong phiên Claude, xem src/bctt/collect/README.md."""
import importlib
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

STEPS = [
    ("panel",    "bctt.processing.build_panel"),     # JSON thô -> panel BCTC
    ("qc",       "bctt.processing.qc_report"),       # QC + Excel
    ("market",   "bctt.processing.build_market"),    # vốn hóa 31/3, kế hoạch LNST
    ("features", "bctt.processing.build_features"),  # biến + nhãn (+ biến thị trường)
    ("baseline", "bctt.models.baseline_eval"),       # H1: ML vs baseline
    ("ablation", "bctt.models.market_ablation"),     # H4: biến thị trường
    ("mlp",      "bctt.models.mlp_eval"),            # MLP thử thêm (Phụ lục A)
    ("diag",     "bctt.models.diagnostics"),         # biểu đồ kiểm định RF/GB
    ("score",    "bctt.models.score_latest"),        # chấm điểm FY mới nhất -> JSON
    ("web",      "bctt.web.build_static"),           # dựng web tĩnh
]

if __name__ == "__main__":
    names = [n for n, _ in STEPS]
    start = names.index(sys.argv[sys.argv.index("--from") + 1]) if "--from" in sys.argv else 0
    for n, mod in STEPS[start:]:
        t = time.time(); print(f"\n===== {n} ({mod}) =====")
        importlib.import_module(mod).main()
        print(f"[{n}] {time.time()-t:.1f}s")
