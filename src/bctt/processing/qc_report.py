"""Kiểm tra chất lượng panel và xuất Excel. Ra outputs/reports/BCTT_fs_nonfin_2016_2025.xlsx."""
import pandas as pd

from bctt.config import PROCESSED, REPORTS

DICT = [("is10", "Doanh thu thuần"), ("is11", "Giá vốn"), ("is20", "LN gộp"), ("is22", "Doanh thu TC"),
        ("is23", "Chi phí TC"), ("is24", "Chi phí lãi vay"), ("is25", "CP bán hàng"), ("is26", "CP QLDN"),
        ("is27", "LN công ty LD/LK"), ("is30", "LN thuần HĐKD"), ("is40", "LN khác"), ("is50", "LNTT"),
        ("is51", "Thuế TNDN hiện hành"), ("is60", "LNST"), ("is61", "LN cổ đông thiểu số"),
        ("is62", "LNST công ty mẹ"), ("cf01", "LNTT (LCTT)"), ("cf20", "Dòng tiền HĐKD"),
        ("bs100", "Tài sản ngắn hạn"), ("bs110", "Tiền"), ("bs131", "Phải thu KH"), ("bs140", "Hàng tồn kho"),
        ("bs280", "Tổng tài sản"), ("bs300", "Nợ phải trả"), ("bs310", "Nợ ngắn hạn"),
        ("bs311", "Phải trả người bán"), ("bs321", "Vay ngắn hạn"), ("bs339", "Vay dài hạn"),
        ("bs400", "Vốn chủ sở hữu"), ("borrowings", "Nợ vay = bs321+bs339"),
        ("audit_status_id", "1 chưa kiểm toán,2 soát xét,3 kiểm toán,4 điều chỉnh")]


def main():
    df = pd.read_csv(PROCESSED / "fs_panel.csv")
    q = []

    def chk(n, m):
        q.append((n, int(m.sum()), round(m.mean() * 100, 2)))

    chk("A≠L+E (lệch >1%)", (df.bs280 - df.bs300 - df.bs400).abs() > 0.01 * df.bs280.abs())
    chk("Tổng tài sản ≤0", df.bs280 <= 0)
    chk("LNST mẹ > LNST (lệch >1 tỷ)", (df.is62 - df.is60) > 1e9)
    chk("Doanh thu ≤0", df.is10 <= 0)
    chk("LNST mẹ = 0 hoặc thiếu", df.is62.fillna(0) == 0)
    chk("Nợ vay > Tổng nợ", df.borrowings > df.bs300 * 1.001)
    chk("Thiếu CFO", df.cf20.isna())
    qc = pd.DataFrame(q, columns=["Kiểm tra", "Số dòng", "%"])
    cnt = df.pivot_table(index="exchange", columns="year", values="symbol", aggfunc="count", margins=True)
    nyr = (df.groupby("symbol").year.nunique().value_counts().sort_index().rename("Số mã")
           .rename_axis("Số năm có dữ liệu").reset_index())
    dd = pd.DataFrame(DICT, columns=["Cột", "Ý nghĩa (VND)"])
    with pd.ExcelWriter(REPORTS / "BCTT_fs_nonfin_2016_2025.xlsx", engine="openpyxl") as w:
        df.to_excel(w, sheet_name="panel", index=False)
        qc.to_excel(w, sheet_name="QC", index=False)
        cnt.to_excel(w, sheet_name="so_mã_theo_năm_sàn")
        nyr.to_excel(w, sheet_name="phủ_số_năm", index=False)
        dd.to_excel(w, sheet_name="từ_điển", index=False)
        for s in w.book.worksheets:
            s.freeze_panes = "A2"
    print(qc.to_string())


if __name__ == "__main__":
    main()
