"""Chấm điểm rủi ro cho BCTC FY mới nhất (SCORE_YEAR). Huấn luyện RF trên các năm <= TRAIN_LAST_YEAR cho 3 nhãn
(giảm mạnh / tăng mạnh / tăng), ghép vốn hóa, kế hoạch LNST 2026, P/E, P/B, rồi xuất:
  outputs/scores/scores_fy2025.json  (đầu vào của web / back end)
  outputs/tables/scores_fy2025.csv"""
import json
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from bctt.config import (DROP_THRESHOLD, GROUP_HIGH_PCT, GROUP_MID_PCT, INTERIM, PROCESSED, RF_PARAMS,
                         RISE_THRESHOLD, SCORES, SCORE_YEAR, TABLES, TRAIN_LAST_YEAR)
from bctt.models.common import clean_inf, feature_cols, load_features

warnings.filterwarnings("ignore")

NAME = dict(roa="ROA", roe="ROE", gm="Biên gộp", ebit_m="Biên EBIT", net_m="Biên ròng", cfo_ta="CFO/Tổng tài sản",
            accr="Accruals", noncore="Lợi nhuận ngoài lõi/TTS", debt_ta="Nợ/Tổng tài sản", borr_ta="Vay/Tổng tài sản",
            icr="Khả năng trả lãi", cur="Thanh toán hiện hành", quick="Thanh toán nhanh", at="Vòng quay tài sản",
            inv_t="Vòng quay HTK", ccc="Chu kỳ tiền mặt", lnta="Quy mô tài sản",
            audit_flag="Báo cáo chưa kiểm toán/điều chỉnh", loss="Đang lỗ", rev_g="Tăng trưởng doanh thu",
            d_ni_ta="ΔLNST/TTS năm nay", d_roa="ΔROA", d_gm="ΔBiên gộp", ta_g="Tăng trưởng tài sản",
            d_cfo="ΔCFO/TTS", d_cur="ΔThanh toán hiện hành", d_lev="ΔĐòn bẩy")


def r(v, d=4):
    return None if pd.isna(v) or not np.isfinite(v) else round(float(v), d)


def main():
    M = load_features()
    P = pd.read_csv(PROCESSED / "fs_panel.csv").sort_values(["symbol", "year"])
    P["n"] = P.groupby("symbol").is62.shift(-1); P["l"] = P.groupby("symbol").is62.shift(1)
    P["delta"] = (P.n - P.is62) / P.bs280; P["g"] = (P.is62 - P.l) / P.l.where(P.l > 0)
    M = M.merge(P[["symbol", "year", "delta", "g", "is62", "is10", "exchange", "industry_l1_vi"]],
                on=["symbol", "year"], how="left")
    F = feature_cols(M, with_industry=True)
    FD = [c for c in F if not c.startswith("ind_")]
    tr = M[(M.year <= TRAIN_LAST_YEAR) & M.delta.notna() & np.isfinite(M.delta)]
    sc = M[M.year == SCORE_YEAR].copy()
    MC = pd.read_csv(INTERIM / "market_cap_0331.csv"); MC = MC[MC.year == SCORE_YEAR][["symbol", "market_cap"]]
    PL = pd.read_csv(INTERIM / "plan_2026.csv")[["symbol", "planned_profit_after_tax"]]
    BV = P[P.year == SCORE_YEAR][["symbol", "bs400"]]
    sc = sc.merge(MC, on="symbol", how="left").merge(PL, on="symbol", how="left").merge(BV, on="symbol", how="left")

    Xtr, Xsc = clean_inf(tr[F]), clean_inf(sc[F])
    lo, hi = Xtr.quantile(.01), Xtr.quantile(.99)
    Xtr, Xsc = Xtr.clip(lo, hi, axis=1), Xsc.clip(lo, hi, axis=1)
    imp = SimpleImputer(strategy="median").fit(Xtr)
    A = pd.DataFrame(imp.transform(Xtr), columns=F); B = pd.DataFrame(imp.transform(Xsc), columns=F)
    ss = StandardScaler().fit(A); As, Bs = ss.transform(A), ss.transform(B)
    labs = {"drop": (tr.delta < DROP_THRESHOLD).astype(int), "rise": (tr.delta > RISE_THRESHOLD).astype(int),
            "up": (tr.delta > 0).astype(int)}
    for k, y in labs.items():
        rf = RandomForestClassifier(**RF_PARAMS).fit(A, y)
        sc["p_" + k] = rf.predict_proba(B)[:, 1]
        if k == "drop":  # Logit chỉ để diễn giải yếu tố tác động theo hướng
            lg = LogisticRegression(max_iter=2000, C=0.1).fit(As, y)
            contrib = Bs * lg.coef_[0]
    ci = {f: i for i, f in enumerate(F)}
    sc = sc.reset_index(drop=True)
    pct = sc.p_drop.rank(pct=True)
    rows = []
    for i, x in sc.iterrows():
        def lab(f):
            z = Bs[i, ci[f]]
            if f == "loss":
                return "Đang lỗ" if z > 0 else "Không lỗ"
            if f == "audit_flag":
                return "BCTC chưa kiểm toán/điều chỉnh" if z > 0 else "BCTC đã kiểm toán"
            return NAME[f] + (" cao" if z > 0 else " thấp")
        cs = [(f, contrib[i, ci[f]]) for f in FD]
        up = sorted([c for c in cs if c[1] > 0], key=lambda t: -t[1])[:3]
        dn = sorted([c for c in cs if c[1] < 0], key=lambda t: t[1])[:3]
        rows.append(dict(
            s=x.symbol, ex=x.exchange, ind=x.industry_l1_vi, ni=r(x.is62 / 1e9, 1), rev=r(x.is10 / 1e9, 1),
            g=r(x.g, 3), roe=r(x.roe, 3), roa=r(x.roa, 3), gm=r(x.gm, 3), nm=r(x.net_m, 3),
            debt=r(x.debt_ta, 3), cur=r(x.cur, 2), cfo=r(x.cfo_ta, 3), dr=r(x.d_roa, 3),
            mc=r(x.market_cap / 1e9, 0) if x.market_cap > 0 else None,
            pe=r(x.market_cap / x.is62, 1) if (x.market_cap > 0 and x.is62 > 0) else None,
            pb=r(x.market_cap / x.bs400, 2) if (x.market_cap > 0 and x.bs400 > 0) else None,
            kh=r(x.planned_profit_after_tax, 1),
            khg=r(x.planned_profit_after_tax * 1e9 / x.is62 - 1, 3)
            if (x.is62 > 0 and pd.notna(x.planned_profit_after_tax)) else None,
            pd_=r(x.p_drop, 3), pr=r(x.p_rise, 3), pu=r(x.p_up, 3),
            grp="Cao" if pct[i] > GROUP_HIGH_PCT else ("Trung bình" if pct[i] > GROUP_MID_PCT else "Thấp"),
            rk=[lab(f) for f, _ in up], sf=[lab(f) for f, _ in dn]))
    json.dump(rows, open(SCORES / "scores_fy2025.json", "w", encoding="utf-8"), ensure_ascii=False)
    pd.DataFrame(rows).drop(columns=["rk", "sf"]).to_csv(TABLES / "scores_fy2025.csv", index=False, encoding="utf-8-sig")
    print(len(rows), "mã; nhóm:", pd.Series([x["grp"] for x in rows]).value_counts().to_dict())


if __name__ == "__main__":
    main()
