"""Mạng nơ-ron nhiều lớp (MLP) làm mô hình thử thêm, cùng cách chia mẫu và biến với market_ablation.
Tham số cố định từ đầu, không chỉnh theo kết quả kiểm tra. Ra outputs/tables/model_results_mlp.csv."""
import warnings

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from bctt.config import DROP_THRESHOLD, SEED, TABLES, TEST_FEATURE_YEARS
from bctt.models.common import clean_inf, feature_cols, industry_cols, load_features, winsorize

warnings.filterwarnings("ignore")
MLP_PARAMS = dict(hidden_layer_sizes=(32, 16), alpha=1e-2, max_iter=500, early_stopping=True,
                  validation_fraction=0.15, n_iter_no_change=15, random_state=SEED)


def make_mlp():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), MLPClassifier(**MLP_PARAMS))


def main():
    M = load_features(market=True)
    F0, IND = feature_cols(M), industry_cols(M)
    M = M[M.y.notna() & M.delta.notna() & np.isfinite(M.delta) & M.year.between(2017, 2024)].copy()
    M["drop"] = (M.delta < DROP_THRESHOLD).astype(int)
    res = []
    for lab in ["y", "drop"]:
        for ft in TEST_FEATURE_YEARS:
            tr, te = M[M.year <= ft - 1], M[M.year == ft]
            Xtr, Xte = winsorize(clean_inf(tr[F0 + IND]), clean_inf(te[F0 + IND]), F0)
            m = make_mlp().fit(Xtr, tr[lab])
            res.append(dict(label=lab, label_year=ft + 1, model="MLP", n_test=len(te),
                            auc=roc_auc_score(te[lab], m.predict_proba(Xte)[:, 1])))
    r = pd.DataFrame(res)
    r.to_csv(TABLES / "model_results_mlp.csv", index=False)
    print(r.pivot_table(index="label", columns="label_year", values="auc").assign(TB=lambda x: x.mean(axis=1)).round(3))


if __name__ == "__main__":
    main()
