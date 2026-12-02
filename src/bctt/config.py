"""Đường dẫn và hằng số dùng chung cho toàn dự án."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"            # dữ liệu gốc WiData, KHÔNG sửa
INTERIM = ROOT / "data" / "interim"    # bảng trung gian (vốn hóa 31/3, kế hoạch LNST, danh sách mã)
PROCESSED = ROOT / "data" / "processed"  # bảng phân tích: panel BCTC, biến + nhãn
TABLES = ROOT / "outputs" / "tables"   # kết quả mô hình
REPORTS = ROOT / "outputs" / "reports" # file Excel xuất
FIGURES = ROOT / "outputs" / "figures" # biểu đồ kiểm định mô hình
SCORES = ROOT / "outputs" / "scores"   # điểm rủi ro từng mã (đầu vào của web/back end)
WEB = ROOT / "web"

# Phạm vi dữ liệu
FIRST_YEAR, LAST_FS_YEAR = 2016, 2025
MARKET_DATE_YEARS = range(2017, 2027)   # ngày 31/3 của các năm này; gắn với BCTC năm y-1
TEST_FEATURE_YEARS = [2021, 2022, 2023, 2024]  # nhãn kiểm tra = năm 2022–2025
SCORE_YEAR = 2025                       # chấm điểm BCTC FY2025
TRAIN_LAST_YEAR = 2024

# Nhãn
DROP_THRESHOLD = -0.01   # "giảm mạnh": ΔLNST mẹ / TTS < -1%
RISE_THRESHOLD = 0.01

# Nhóm rủi ro (theo percentile của P(giảm mạnh) trong cùng năm)
GROUP_HIGH_PCT, GROUP_MID_PCT = 0.8, 0.4

SEED = 0
RF_PARAMS = dict(n_estimators=500, min_samples_leaf=20, n_jobs=-1, random_state=SEED)
GB_PARAMS = dict(max_depth=3, learning_rate=0.05, max_iter=200, min_samples_leaf=30,
                 l2_regularization=1.0, random_state=SEED)
LOGIT_C_ALL = 0.1
LOGIT8 = ["roa", "d_roa", "cfo_ta", "accr", "d_ni_ta", "debt_ta", "cur", "loss"]
MARKET_FEATURES = ["ep", "bp", "lnmc", "ta_mc"]
