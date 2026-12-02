# Giải thích toàn bộ kết quả đầu ra

Tài liệu này giải thích từng file trong `outputs/` và `data/processed/`: nó là gì, đọc cột nào, kết luận được gì và không kết luận được gì. Số liệu là kết quả chạy ngày 22/11/2026 với seed cố định; chạy lại sẽ ra cùng số.

## 0. Bốn khái niệm cần nắm trước

**Năm đặc trưng và năm nhãn.** Cột `year` trong các bảng biến là năm tài chính **t** của BCTC dùng làm đầu vào. Nhãn là diễn biến của năm **t+1**. Vì vậy dòng `year = 2024` có nhãn của năm 2025. Trong báo cáo ghi theo "năm nhãn" (2022–2025), trong file ghi theo "năm đặc trưng" (2021–2024).

**Hai nhãn.**
- `y` (tăng/giảm, theo bài gốc Chen et al.): y = 1 nếu [LNST mẹ(t+1) − LNST mẹ(t)] / Tổng tài sản(t) > 0.
- `drop` (giảm mạnh, nhãn chính của đề tài): drop = 1 nếu cùng tỷ lệ đó < −1%. Tỷ lệ nền khoảng 28% quan sát thuộc lớp này.

**AUC.** Xác suất mô hình chấm một mã "dương" cao hơn một mã "âm" ngẫu nhiên. 0,5 = đoán mò; 1,0 = hoàn hảo. Đề tài này dao động 0,58–0,67, tức có tín hiệu nhưng vừa phải.

**Expanding window.** Dự báo năm nhãn T chỉ huấn luyện trên dữ liệu có sẵn trước đó (năm đặc trưng ≤ T−2). Không dùng thông tin tương lai.

---

## 1. `data/processed/` (bảng dữ liệu)

| File | Nội dung | Ghi chú |
|---|---|---|
| `fs_panel.csv` | BCTC năm hợp nhất, 5.813 dòng (mã × năm 2016–2025), kèm sàn/ngành/ngày niêm yết | Mã bắt đầu `is` = KQKD, `bs` = bảng cân đối, `cf` = lưu chuyển tiền tệ (từ điển ở `docs/data-dictionary.md` và sheet `từ_điển` của file Excel). Đơn vị VND |
| `features_labels.csv` | 5.282 dòng phi tài chính, năm đặc trưng 2017–2025: 29 biến + dummy ngành + nhãn `y` + `piotroski` | `y` trống ở năm 2025 vì chưa có LNST 2026 |
| `features_labels_market.csv` | Như trên, thêm vốn hóa/số CP tại 31/3, `delta` (ΔLNST/TTS thực tế) và 4 biến thị trường | `delta` là cơ sở tạo nhãn `drop` |

**Nhóm biến (29 biến BCTC):** sinh lời (`roa`, `roe`, `gm`, `ebit_m`, `net_m`); chất lượng lợi nhuận (`cfo_ta`, `accr`, `noncore`); đòn bẩy và thanh khoản (`debt_ta`, `borr_ta`, `icr`, `cur`, `quick`); hiệu quả hoạt động (`at`, `inv_t`, `ccc`); quy mô (`lnta`); cờ (`audit_flag`, `loss`); tăng trưởng (`rev_g`, `ta_g`); biến động so với năm trước (`d_ni_ta`, `d_roa`, `d_gm`, `d_cfo`, `d_cur`, `d_lev`).
**Biến thị trường:** `ep` = LNST mẹ/vốn hóa; `bp` = vốn chủ/vốn hóa; `lnmc` = ln(vốn hóa); `ta_mc` = TTS/vốn hóa. Vốn hóa lấy ngày giao dịch cuối ≤ 31/3 của năm t+1 (giả định BCTC năm t công bố trước thời điểm đó).

`data/interim/`: `market_cap_0331.csv` (vốn hóa, số CP theo mã và năm), `plan_2026.csv` (kế hoạch LNST 2026 do doanh nghiệp công bố, đơn vị tỷ VND).

---

## 2. `outputs/tables/model_results.csv` và `test_predictions.csv` (H1: ML có hơn truyền thống không?)

Bài toán: nhãn `y` (tăng/giảm), biến chỉ từ BCTC, test 4 năm nhãn 2022–2025 (khoảng 577–598 mã mỗi năm).

**AUC trung bình 4 năm:**

| Mô hình | AUC | Ý nghĩa |
|---|---|---|
| Random Forest | **0,608** | tốt nhất |
| Logit 8 biến | 0,600 | mô hình truyền thống tốt, chỉ kém RF 0,008 |
| Logit toàn bộ biến | 0,598 | |
| Gradient Boosting nông | 0,587 | |
| Naive (luôn đoán lớp đa số) | 0,500 | mốc đoán mò |
| Piotroski F ≥ 5 | 0,471 | **dưới 0,5** |
| Persistence (năm nay tăng thì năm sau tăng) | 0,453 | **dưới 0,5** |

Cách đọc:
- Persistence và Piotroski dưới 0,5 nghĩa là **hồi quy về trung bình**: doanh nghiệp vừa tăng mạnh năm nay thường kém đi năm sau. Quy tắc "đà tăng tiếp tục" đoán ngược chiều.
- ML hơn đoán mò ổn định nhưng khiêm tốn; RF chỉ hơn Logit đơn giản khoảng 0,01. Kết luận trung thực: **lợi thế của học máy là có nhưng nhỏ**, không phải kiểu "vượt trội".
- Cột `acc` (độ chính xác): Naive có thể cao hơn ML ở năm 2024, 2025 vì tỷ lệ y = 1 lên tới 61–70%. Vì vậy báo cáo nên dùng AUC, không dùng accuracy.
- `test_predictions.csv`: xác suất dự báo của RF (`p_rf`) và GB (`p_gb`) cho từng mã trong tập test; `year` = năm đặc trưng.

`permutation_importance_rf.csv`: độ giảm AUC khi xáo trộn từng biến (RF, test nhãn 2025). Biến đứng đầu là `d_roa`, `noncore`, `d_cur`, `gm`, `d_lev`.

---

## 3. `model_results_market.csv` (H4: thêm thông tin thị trường có giúp không?)

So sánh "chỉ BCTC" với "BCTC + 4 biến thị trường", AUC trung bình 4 năm test:

| Nhãn | Mô hình | Chỉ BCTC | + Thị trường | Chênh |
|---|---|---|---|---|
| Tăng/giảm | RF | 0,608 | 0,625 | +0,017 |
| Tăng/giảm | Logit | 0,598 | 0,614 | +0,016 |
| Tăng/giảm | GB | 0,587 | 0,607 | +0,020 |
| Giảm mạnh | RF | 0,665 | 0,667 | +0,002 |
| Giảm mạnh | Logit | 0,628 | 0,638 | +0,010 |
| Giảm mạnh | GB | 0,644 | 0,653 | +0,009 |

Cách đọc: biến thị trường giúp nhãn tăng/giảm khoảng 0,02 AUC (3 trong 4 năm; năm 2022 giảm), nhưng **gần như không giúp nhãn giảm mạnh**. Với mục tiêu cảnh báo rủi ro, nên giữ mô hình chỉ BCTC (đơn giản hơn, ít phụ thuộc dữ liệu giá). Chênh lệch nhỏ so với biến động giữa các năm nên không nên khẳng định chắc chắn.

---

## 4. `outputs/figures/` (6 hình kiểm định, nhãn chính là giảm mạnh)

**Hình 1 – ROC và Precision–Recall** (gộp test 2022–2025, n = 2.354).
Giảm mạnh: AUC RF 0,663, GB 0,642, Logit 0,624. Tăng/giảm: 0,595 / 0,578 / 0,589. AP (average precision) của giảm mạnh: RF 0,453 so với tỷ lệ nền 0,283. Đường PR của RF nằm trên đường nền ở hầu hết các mức recall.

**Hình 2 – Hiệu chỉnh, lift, phân phối điểm.**
- *Hiệu chỉnh:* các điểm gần đường chéo, tức xác suất dự báo cỡ 0,2–0,5 khớp với tỷ lệ thực tế. Nhưng xác suất chỉ trải từ khoảng 0,1 đến 0,6, nên **dùng để xếp hạng, không nên đọc như xác suất tuyệt đối**.
- *Lift theo decile:* decile 10 (10% mã rủi ro cao nhất) có tỷ lệ giảm mạnh gấp khoảng **2,0 lần** mức nền (RF; GB 1,9; Logit 1,7). Decile 1 (rủi ro thấp nhất) chỉ bằng 0,33 lần mức nền (RF). Các decile giữa dao động, nên tín hiệu mạnh ở hai đầu.
- *Phân phối điểm:* hai lớp chồng lên nhau khá nhiều; lớp "giảm mạnh" lệch sang phải nhưng không tách rời. Đó là lý do AUC chỉ khoảng 0,66.

**Hình 3 – Random Forest.**
- OOB AUC (đo trên mẫu ngoài túi, không dùng test) tăng đến khoảng 0,676 rồi phẳng: 500 cây là đủ.
- Đổi `min_samples_leaf` từ 1 đến 80 làm AUC train giảm mạnh (1,00 → 0,74) nhưng AUC test gần như không đổi (0,66–0,68). Mô hình overfit train nhưng không phụ thuộc nhiều vào tham số này.
- Độ quan trọng biến: `d_roa` và `roa` đứng đầu (permutation ≈ 0,024); các biến khác nhỏ hơn nhiều. Impurity importance (MDI) thiên về biến liên tục có nhiều giá trị nên đừng dùng đơn lẻ; permutation đáng tin hơn.

**Hình 4 – Gradient Boosting nông.**
- AUC train tăng đều theo số vòng lặp (0,76 ở vòng 82; 0,82 ở vòng 200; 0,89 ở vòng 400) trong khi AUC test đạt đỉnh khoảng vòng 82 (0,676) rồi giảm (0,652 ở vòng 200 đang dùng). **Mô hình đang overfit** với 200 vòng.
- Độ sâu 2 cho test cao hơn độ sâu 3 đang dùng.
- Đây là một fold test (nhãn 2025). Nếu muốn đổi tham số, phải chọn bằng validation theo thời gian, không chọn trực tiếp trên test, và ghi rõ trong báo cáo.
- Permutation importance: `roa` (0,056), `d_roa` (0,047), `debt_ta` (0,012) đứng đầu.

**Hình 5 – Đường cong học.** RF dẫn đầu ở mọi cỡ mẫu và gần như phẳng từ khoảng 1.500 mẫu; Logit và GB cũng tăng chậm. Thêm dữ liệu cùng loại biến chưa chắc cải thiện nhiều. Chưa đủ bằng chứng cho giả thuyết "lợi thế ML tăng theo cỡ mẫu" (H2).

**Hình 6 – Partial dependence** (ảnh hưởng trung bình của một biến lên dự báo, giữ các biến khác như thực tế).
`roa` cao và `d_roa` dương đều làm P(giảm mạnh) **tăng** (nhảy bậc quanh ROA ≈ 2–3%, ΔROA ≈ 1%). Đây là hồi quy về trung bình: doanh nghiệp vừa cải thiện mạnh dễ "hụt hơi" năm sau. Trục GB là log-odds (chưa qua sigmoid). Partial dependence mô tả mô hình, **không chứng minh quan hệ nhân quả**.

File số liệu kèm theo: `diag_pooled_metrics.csv` (AUC/AP gộp), `diag_lift_decile.csv`, `diag_rf_importance.csv`, `diag_gb_importance.csv`, `diag_gb_staged_auc.csv`, `diag_learning_curve.csv`.

---

## 5. Điểm rủi ro từng mã: `outputs/scores/scores_fy2025.json` và `outputs/tables/scores_fy2025.csv`

Mô hình RF huấn luyện trên năm đặc trưng ≤ 2024, chấm BCTC FY2025 cho 638 mã phi tài chính (dự báo cho LNST 2026).

| Cột | Ý nghĩa |
|---|---|
| `s`, `ex`, `ind` | mã, sàn, ngành |
| `ni`, `rev` | LNST mẹ, doanh thu 2025 (tỷ VND) |
| `g` | tăng trưởng LNST mẹ 2025 so với 2024 (chỉ tính khi LNST 2024 > 0) |
| `roe`, `roa`, `gm`, `nm` | ROE, ROA, biên gộp, biên ròng |
| `debt`, `cur`, `cfo`, `dr` | nợ/TTS, thanh toán hiện hành, CFO/TTS, ΔROA |
| `mc`, `pe`, `pb` | vốn hóa 31/3/2026 (tỷ VND), P/E và P/B = vốn hóa / LNST mẹ hoặc vốn chủ 2025 |
| `kh`, `khg` | kế hoạch LNST 2026 của doanh nghiệp (tỷ VND) và so với LNST 2025 |
| `pd_`, `pr`, `pu` | P(giảm mạnh), P(tăng mạnh), P(tăng) do RF chấm |
| `grp` | nhóm rủi ro: theo percentile của `pd_` trong năm: Cao (top 20%: 128 mã), Trung bình (40%: 255 mã), Thấp (40%: 255 mã) |
| `rk`, `sf` (chỉ có trong JSON) | 3 yếu tố làm tăng và 3 yếu tố làm giảm rủi ro, lấy từ hệ số mô hình Logit (chỉ để diễn giải) |

Cách đọc nhóm: nhóm Cao có `pd_` trung bình 0,49, Trung bình 0,31, Thấp 0,18. Ngưỡng 20%/40% do mình chọn tạm, chưa có căn cứ thống kê.
Lưu ý: `kh` do doanh nghiệp tự công bố, thường bảo thủ hoặc đặt theo công thức; chỉ để tham khảo. P/E dùng LNST 2025, không phải dự phóng.

---

## 6. `outputs/reports/BCTT_fs_nonfin_2016_2025.xlsx`

Gồm sheet `panel` (toàn bộ dữ liệu), `QC` (kiểm tra chất lượng: lệch cân đối kế toán, tổng tài sản ≤ 0, LNST mẹ bằng 0 hoặc thiếu, thiếu CFO...), `so_mã_theo_năm_sàn`, `phủ_số_năm`, `từ_điển`. Dùng để mô tả mẫu và dữ liệu trong báo cáo.

---

## 7. Cái gì kết luận được, cái gì không

**Có thể nói:**
1. Với BCTC phi tài chính Việt Nam 2016–2025, mô hình có sức dự báo vừa phải: AUC 0,60 cho tăng/giảm, 0,66 cho giảm mạnh.
2. Tín hiệu rõ hơn ở nhóm thay đổi lớn (giảm mạnh) so với tăng/giảm đơn thuần, và nhóm rủi ro cao nhất có tỷ lệ giảm mạnh gấp khoảng 2 lần mức nền.
3. Quy tắc dựa vào đà tăng (Persistence, Piotroski) cho AUC dưới 0,5 do hồi quy về trung bình.
4. Biến thị trường giúp ít với nhãn cảnh báo.

**Không nên nói:**
1. Mô hình dự báo EPS hoặc giá cổ phiếu (hồi quy trực tiếp không tốt hơn "giữ nguyên").
2. Học máy "vượt trội" hẳn Logit (chênh khoảng 0,01).
3. Nhóm Cao "chắc chắn giảm" (lift chỉ khoảng 2 lần, nhiều mã nhóm Cao vẫn tăng).
4. Có lợi nhuận đầu tư: chưa chạy kiểm định danh mục (H5) vì chưa có giá điều chỉnh. Kết quả loại nhóm Cao khỏi bộ lọc CANSLIM (tỷ lệ giảm mạnh 45,3% → 38,5%) là thử nghiệm sơ bộ, ngưỡng CANSLIM tạm, mẫu 19–75 mã/năm, chưa nằm trong script.

**Hạn chế phải ghi trong báo cáo:** thiên lệch sống sót (chỉ có mã còn niêm yết); số liệu có thể đã điều chỉnh (restated); không có ngày công bố BCTC (dùng giả định 31/3); chưa kiểm tra năm tài chính trùng năm dương lịch; mẫu nhỏ (khoảng 3.000–4.400 quan sát train); tham số GB chưa tối ưu và đang overfit.
