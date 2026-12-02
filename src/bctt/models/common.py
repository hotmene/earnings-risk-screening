"""Thành phần dùng chung của bước mô hình: danh sách biến, xử lý ngoại lai, bộ mô hình."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from bctt.config import GB_PARAMS, LOGIT_C_ALL, PROCESSED, RF_PARAMS

# cột không phải biến đầu vào
NON_FEATURES = {"symbol", "year", "y", "piotroski"}
# cột thêm khi ghép panel/thị trường (không đưa vào mô hình)
EXTRA_COLS = {"delta", "g", "is62", "is10", "exchange", "industry_l1_vi", "market_cap", "shares",
              "bs400", "bs280", "drop"}


def load_features(market=False) -> pd.DataFrame:
    return pd.read_csv(PROCESSED / ("features_labels_market.csv" if market else "features_labels.csv"))


def feature_cols(df, with_industry=False):
    """Biến BCTC (giữ đúng thứ tự cột của file). Dummy ngành lấy riêng khi with_industry=True."""
    cols = [c for c in df.columns if c not in NON_FEATURES | EXTRA_COLS
            and c not in ("ep", "bp", "lnmc", "ta_mc")]
    base = [c for c in cols if not c.startswith("ind_")]
    ind = [c for c in cols if c.startswith("ind_")]
    return base + ind if with_industry else base


def industry_cols(df):
    return [c for c in df.columns if c.startswith("ind_")]


def clean_inf(X):
    return X.replace([np.inf, -np.inf], np.nan)


def winsorize(Xtr, Xte, cols, lo_q=0.01, hi_q=0.99):
    """Cắt ngoại lai theo phân vị 1%/99% của tập train, áp cho cả train và test (tránh rò rỉ)."""
    Xtr, Xte = Xtr.copy(), Xte.copy()
    lo, hi = Xtr[cols].quantile(lo_q), Xtr[cols].quantile(hi_q)
    Xtr[cols] = Xtr[cols].clip(lo, hi, axis=1)
    Xte[cols] = Xte[cols].clip(lo, hi, axis=1)
    return Xtr, Xte


def make_logit(C=LOGIT_C_ALL, max_iter=1000):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(max_iter=max_iter, C=C))


def make_rf(**over):
    return make_pipeline(SimpleImputer(strategy="median"),
                         RandomForestClassifier(**{**RF_PARAMS, **over}))


def make_gb():
    return HistGradientBoostingClassifier(**GB_PARAMS)
