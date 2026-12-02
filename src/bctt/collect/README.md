# Thu thập dữ liệu (WiData MCP)

Dữ liệu gốc nằm ở `data/raw/` (không sửa). Quy ước tên file và nguồn:

| File | Nội dung | Endpoint WiData |
|---|---|---|
| `fs{năm}_A/B/C(.C2).json` | BCTC năm hợp nhất phi tài chính (nhóm cột A/B/C; C2 = mã bị cắt khi kéo) | `fs_nonfin` (consolidation_id=2, quarter=0) |
| `comp_asc/desc.json` | sàn, ngành, ngày niêm yết | `companies` |
| `rd{năm}_a/_d.json` | vốn hóa, số CP ngày giao dịch cuối ≤ 31/3 (a = sắp tăng, d = sắp giảm để vượt giới hạn dòng) | `ratio_daily` (by_time=trading_date, from_time/to_time) |
| `plan26_a/_d.json` | kế hoạch LNST 2026 của doanh nghiệp (tỷ VND) | `co_plans` |
| `rat2016.json` | không dùng (gói WiData chỉ cho xem 10 năm) | — |

`data/interim/symbols_by_date.json`, `symbols_2020plus.txt`: danh sách mã dùng để lọc khi kéo giá.

Chưa kéo: giá điều chỉnh `eod_adjust` ngày 31/3 (hết hạn mức tuần, làm mới 27/11/2026).
Cần cho H5 (danh mục) và biến lợi suất 12 tháng.

Lưu ý khi kéo: kết quả khoảng 66k–89k ký tự mới được lưu thành file; nhỏ hơn thì trả trực tiếp trong chat
(không lưu); lớn hơn thì bị cắt. Dùng sort asc/desc + limit và nhiều cột để vào đúng khoảng này.
