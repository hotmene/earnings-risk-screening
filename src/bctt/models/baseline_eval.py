"""Đánh giá mô hình so với baseline theo expanding window (nhãn tăng/giảm LNST mẹ).
Ra outputs/tables/model_results.csv, test_predictions.csv, permutation_importance_rf.csv."""
import warnings

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from bctt.config import GB_PARAMS, LOGIT8, LOGIT_C_ALL, RF_PARAMS, TABLES, TEST_FEATURE_YEARS
from bctt.models.common import clean_inf, feature_cols, industry_cols, load_features, winsorize

warnings.filterwarnings("ignore")


def main():
    M = load_features()
    F, IND = feature_cols(M), industry_cols(M)
    rows, preds, imp = [], [], None
    for ft in TEST_FEATURE_YEARS:  # năm đặc trưng ft; nhãn = năm ft+1
        tr = M[(M.year <= ft - 1) & M.y.notna()]
        te = M[(M.year == ft) & M.y.notna()]
        Xtr, Xte = winsorize(clean_inf(tr[F + IND]), clean_inf(te[F + IND]), F)
        ytr, yte = tr.y.values, te.y.values
        sc = {}
        sc["Naive(đa số train)"] = np.full(len(te), ytr.mean())
        sc["Persistence(ΔLNST_t>0)"] = (te.d_ni_ta.fillna(0) > 0).astype(float).values
        sc["Piotroski F>=5"] = (te.piotroski.fillna(4) >= 5).astype(float).values
        lg = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                           LogisticRegression(max_iter=500, C=1.0)).fit(Xtr[LOGIT8], ytr)
        sc["Logit 8 biến"] = lg.predict_proba(Xte[LOGIT8])[:, 1]
        lg2 = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                            LogisticRegression(max_iter=1000, C=LOGIT_C_ALL)).fit(Xtr, ytr)
        sc["Logit toàn bộ biến"] = lg2.predict_proba(Xte)[:, 1]
        rf = make_pipeline(SimpleImputer(strategy="median"),
                           RandomForestClassifier(**RF_PARAMS, max_features="sqrt")).fit(Xtr, ytr)
        sc["Random Forest"] = rf.predict_proba(Xte)[:, 1]
        gb = HistGradientBoostingClassifier(**GB_PARAMS).fit(Xtr, ytr)
        sc["Gradient Boosting (nông)"] = gb.predict_proba(Xte)[:, 1]
        for k, p in sc.items():
            pb = np.full(len(te), int(ytr.mean() >= .5)) if k == "Naive(đa số train)" else (p >= 0.5).astype(int)
            auc = roc_auc_score(yte, p) if len(set(p)) > 1 else .5
            rows.append(dict(label_year=ft + 1, model=k, n_test=len(te), pos_rate=yte.mean(),
                             acc=accuracy_score(yte, pb), bal_acc=balanced_accuracy_score(yte, pb), auc=auc))
        te2 = te[["symbol", "year", "y"]].copy()
        te2["p_rf"], te2["p_gb"] = sc["Random Forest"], sc["Gradient Boosting (nông)"]
        preds.append(te2)
        if ft == TEST_FEATURE_YEARS[-1]:
            pi = permutation_importance(rf, Xte, yte, scoring="roc_auc", n_repeats=5, random_state=0, n_jobs=-1)
            imp = pd.Series(pi.importances_mean, index=Xte.columns).sort_values(ascending=False)
    res = pd.DataFrame(rows)
    pd.set_option("display.width", 200)

    def piv(c):
        return res.pivot(index="model", columns="label_year", values=c).assign(TB=lambda x: x.mean(axis=1)).round(3)

    print("AUC\n", piv("auc"), "\nAccuracy\n", piv("acc"), "\nBalanced acc\n", piv("bal_acc"))
    print("Permutation importance (RF, test nhãn 2025):\n", imp.head(12).round(4))
    res.to_csv(TABLES / "model_results.csv", index=False)
    pd.concat(preds).to_csv(TABLES / "test_predictions.csv", index=False)
    imp.rename("perm_importance_auc").to_csv(TABLES / "permutation_importance_rf.csv")


if __name__ == "__main__":
    main()
