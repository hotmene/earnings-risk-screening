# BCTT – Cảnh báo rủi ro suy giảm lợi nhuận (cổ phiếu phi tài chính Việt Nam)

Mô hình học máy xếp hạng rủi ro LNST công ty mẹ giảm mạnh năm sau, dùng như lớp sàng lọc cho CANSLIM/Forward P/E.
Không dự báo EPS hay giá. Chi tiết quy ước: `CLAUDE.md`.

## Cấu trúc
```
data/
  raw/        dữ liệu gốc WiData (không sửa)
  interim/    market_cap_0331.csv, plan_2026.csv, danh sách mã
  processed/  fs_panel.csv, features_labels(.market).csv
src/bctt/
  config.py             đường dẫn, năm, ngưỡng nhãn, siêu tham số, seed
  io.py                 đọc JSON WiData
  collect/              thu thập (WiData MCP, làm tay trong phiên Claude) + README quy ước file
  processing/           build_panel · qc_report · build_market · build_features
  models/               common · baseline_eval (H1) · market_ablation (H4) · mlp_eval · diagnostics · score_latest
  web/build_static.py   nhúng JSON điểm vào template -> web/dist
scripts/run_all.py      chạy toàn bộ pipeline (--from <bước>)
outputs/
  figures/  biểu đồ kiểm định RF/GB (6 hình)
  tables/   kết quả mô hình, điểm rủi ro (csv)
  reports/  Excel panel + QC
  scores/   scores_fy2025.json  <- hợp đồng dữ liệu giữa mô hình và web/back end
web/
  templates/loc_co_phieu.html   giao diện (chứa __DATA__ để nhúng)
  dist/                         web tĩnh đã dựng, mở thẳng bằng trình duyệt
docs/                   từ điển biến
```

## Chạy
```
pip install -r requirements.txt
python3 scripts/run_all.py            # toàn bộ, ~70 giây
python3 scripts/run_all.py --from score   # chỉ chấm điểm + dựng web
```
Các bước: panel → qc → market → features → baseline → ablation → mlp → diag → score → web. Bước diag mất khoảng 3 phút.

## Chuyển web sang back end
Back end chỉ cần đọc `outputs/scores/scores_fy2025.json` (danh sách mã, mỗi mã gồm chỉ số, P(giảm mạnh), nhóm rủi ro,
yếu tố tác động) và trả về cho giao diện thay cho `__DATA__`. Lọc hiện chạy ở JavaScript phía trình duyệt.

## Chưa có
Giá điều chỉnh 31/3 (`eod_adjust`) cho H5 (danh mục): làm mới hạn mức WiData ngày 27/11/2026.

## Về dữ liệu
Dữ liệu báo cáo tài chính và vốn hóa lấy từ WiData nên không được đưa lên kho này (`data/raw`, `data/interim`, `data/processed` và file Excel trong `outputs/reports` bị loại bằng `.gitignore`). Kho gồm mã nguồn, các bảng kết quả mô hình, hình kiểm định, điểm rủi ro FY2025 (`outputs/scores`) và trang web lọc đã dựng (`web/dist`). Muốn chạy lại từ đầu, cần tự thu thập dữ liệu theo quy ước trong `src/bctt/collect/README.md`.
