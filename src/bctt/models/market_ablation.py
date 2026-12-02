"""H4: thêm biến thị trường (E/P, B/P, ln vốn hóa, TTS/vốn hóa) có cải thiện AUC không?
Nhãn: 'y' (tăng/giảm) và 'drop' (giảm mạnh). Ra outputs/tables/model_results_market.csv."""
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from bctt.config import DROP_THRESHOLD, MARKET_FEATURES, TABLES, TEST_FEATURE_YEARS
from bctt.models.common import (clean_inf, feature_cols, industry_cols, load_features, make_gb, make_logit,
                                make_rf, winsorize)

warnings.filterwarnings("ignore")


def main():
    M = load_features(market=True)
    F0, IND = feature_cols(M), industry_cols(M)
    M = M[M.y.notna() & M.delta.notna() & np.isfinite(M.delta) & M.year.between(2017, 2024)].copy()
    M["drop"] = (M.delta < DROP_THRESHOLD).astype(int)
    res = []
    for lab in ["y", "drop"]:
        for ft in TEST_FEATURE_YEARS:
            tr, te = M[M.year <= ft - 1], M[M.year == ft]
            for tag, F in [("chỉ BCTC", F0), ("BCTC + thị trường", F0 + MARKET_FEATURES)]:
                Xtr, Xte = winsorize(clean_inf(tr[F + IND]), clean_inf(te[F + IND]), F)
                models = {"Logit": make_logit(), "RF": make_rf(), "GB": make_gb()}
                for k, mod in models.items():
                    mod.fit(Xtr, tr[lab])
                    res.append(dict(label=lab, label_year=ft + 1, set=tag, model=k, n_test=len(te),
                                    auc=roc_auc_score(te[lab], mod.predict_proba(Xte)[:, 1])))
    r = pd.DataFrame(res)
    r.to_csv(TABLES / "model_results_market.csv", index=False)
    for lab, nm in [("y", "Nhãn tăng/giảm"), ("drop", "Nhãn giảm mạnh")]:
        print(nm)
        print(r[r.label == lab].pivot_table(index=["model", "set"], columns="label_year", values="auc")
              .assign(TB=lambda x: x.mean(axis=1)).round(3))


if __name__ == "__main__":
    main()
