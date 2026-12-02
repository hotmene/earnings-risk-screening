"""Tính biến, nhãn và (nếu có) biến thị trường.
Ra data/processed/features_labels.csv (chỉ BCTC) và features_labels_market.csv (thêm thị trường + delta)."""
import numpy as np
import pandas as pd

from bctt.config import INTERIM, PROCESSED, DROP_THRESHOLD


def dv(a, b):
    return a / b.where(b.abs() > 0)


def build_features(d: pd.DataFrame) -> pd.DataFrame:
    """d: panel phi tài chính sắp theo (symbol, year). Trả về bảng biến + nhãn y + dummy ngành (năm >= 2017)."""
    TA = d.bs280
    f = pd.DataFrame({"symbol": d.symbol, "year": d.year})
    f["roa"] = dv(d.is62, TA); f["roe"] = dv(d.is62, d.bs400.where(d.bs400 > 0))
    f["gm"] = dv(d.is20, d.is10); f["ebit_m"] = dv(d.is50 + d.is24, d.is10); f["net_m"] = dv(d.is60, d.is10)
    f["cfo_ta"] = dv(d.cf20, TA); f["accr"] = dv(d.is60 - d.cf20, TA)
    f["noncore"] = dv(d.is22 - d.is23 + d.is27 + d.is40, TA)
    f["debt_ta"] = dv(d.bs300, TA); f["borr_ta"] = dv(d.borrowings, TA)
    f["icr"] = dv(d.is50 + d.is24, d.is24.where(d.is24 > 0)).clip(-50, 50)
    f["cur"] = dv(d.bs100, d.bs310); f["quick"] = dv(d.bs100 - d.bs140, d.bs310)
    f["at"] = dv(d.is10, TA); f["inv_t"] = dv(d.is11, d.bs140.where(d.bs140 > 0))
    f["ccc"] = 365 * (dv(d.bs131, d.is10) + dv(d.bs140, d.is11) - dv(d.bs311, d.is11))
    f["lnta"] = np.log(TA.clip(lower=1)); f["audit_flag"] = (d.audit_status_id != 3).astype(int)
    f["loss"] = (d.is62 < 0).astype(int)

    def lag(s):
        return s.groupby(d.symbol).shift(1)

    f["rev_g"] = dv(d.is10 - lag(d.is10), lag(d.is10).abs())
    f["d_ni_ta"] = dv(d.is62 - lag(d.is62), TA)          # ΔLNST/TTS (năm t so với t-1)
    f["d_roa"] = f.roa - lag(f.roa); f["d_gm"] = f.gm - lag(f.gm)
    f["ta_g"] = dv(TA - lag(TA), lag(TA))
    f["d_cfo"] = f.cfo_ta - lag(f.cfo_ta)
    f["d_cur"] = f.cur - lag(f.cur); f["d_lev"] = f.debt_ta - lag(f.debt_ta)
    # nhãn: LNST mẹ năm t+1 so với t, chia TTS(t); y=1 nếu tăng
    nxt = d[["symbol", "year", "is62"]].copy(); nxt["year"] -= 1
    x = d[["symbol", "year", "is62"]].merge(nxt.rename(columns={"is62": "n"}), on=["symbol", "year"], how="left")
    f["y"] = np.where(x.n.isna(), np.nan, ((x.n - x.is62) / TA > 0).astype(float))
    ind = pd.get_dummies(d.industry_l1_vi, prefix="ind").astype(int)
    ind.columns = [c.replace(" ", "_") for c in ind.columns]
    # Piotroski F-Score (9 điểm, từ BCTC) — dùng làm mô hình đối chứng
    roa = f.roa
    pio = ((roa > 0).astype(int) + (f.cfo_ta > 0) + (f.d_roa > 0) + (f.cfo_ta > roa) + (f.d_lev < 0)
           + (f.d_cur > 0) + (f.d_gm > 0)
           + (f.d_roa.notna() & (dv(d.is10, TA) - lag(dv(d.is10, TA)) > 0))
           + (lag(d.bs411).fillna(0) >= d.bs411.fillna(0) if "bs411" in d else 1))
    f["piotroski"] = pio.where(f.d_roa.notna())
    M = pd.concat([f, ind], axis=1)
    return M[M.year >= 2017]  # cần năm t-1


def add_market(M: pd.DataFrame, panel: pd.DataFrame, mk: pd.DataFrame) -> pd.DataFrame:
    P = panel.sort_values(["symbol", "year"]).copy()
    P["n"] = P.groupby("symbol").is62.shift(-1)
    P["delta"] = (P.n - P.is62) / P.bs280
    X = (M.merge(mk, on=["symbol", "year"], how="left")
          .merge(P[["symbol", "year", "is62", "bs400", "bs280", "delta"]], on=["symbol", "year"], how="left"))
    mc = X.market_cap.where(X.market_cap > 0)
    X["ep"] = X.is62 / mc; X["bp"] = X.bs400 / mc; X["lnmc"] = np.log(mc); X["ta_mc"] = X.bs280 / mc
    return X


def main():
    panel = pd.read_csv(PROCESSED / "fs_panel.csv")
    d = panel[panel.industry_l1_vi != "Tài chính"].sort_values(["symbol", "year"]).reset_index(drop=True)
    M = build_features(d)
    M.to_csv(PROCESSED / "features_labels.csv", index=False)
    mk = pd.read_csv(INTERIM / "market_cap_0331.csv")
    X = add_market(M, panel, mk)
    X.to_csv(PROCESSED / "features_labels_market.csv", index=False)
    print("features:", M.shape, "| có thị trường:", X.shape)
    print("vốn hóa có giá trị theo năm BCTC:", X.groupby("year").market_cap.apply(lambda s: round(s.notna().mean(), 3)).to_dict())


if __name__ == "__main__":
    main()
