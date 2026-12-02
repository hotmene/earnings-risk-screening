"""Biểu đồ kiểm định đặc trưng của Random Forest và Gradient Boosting nông (+ Logit đối chứng).
Nhãn chính: 'drop' (giảm mạnh); nhãn đối chứng: 'y' (tăng/giảm). Biến: chỉ BCTC (giống mô hình chấm điểm).
Ra outputs/figures/*.png và outputs/tables/diag_*.csv.

Hình 1  ROC + Precision-Recall (gộp 4 năm test 2022–2025, expanding window)
Hình 2  Hiệu chỉnh xác suất (calibration) + lift theo decile + phân phối điểm
Hình 3  Random Forest: OOB AUC theo số cây · độ nhạy min_samples_leaf · độ quan trọng (impurity vs permutation)
Hình 4  Gradient Boosting: AUC train/test theo số vòng lặp · độ nhạy độ sâu · permutation importance
Hình 5  Đường cong học (AUC theo cỡ mẫu train)
Hình 6  Partial dependence của 3 biến quan trọng nhất (RF và GB)
"""
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import PartialDependenceDisplay, permutation_importance
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from bctt.config import DROP_THRESHOLD, FIGURES, GB_PARAMS, RF_PARAMS, SEED, TABLES, TEST_FEATURE_YEARS
from bctt.models.common import clean_inf, feature_cols, industry_cols, load_features, make_logit, winsorize

warnings.filterwarnings("ignore")
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.grid": True, "grid.alpha": .3, "figure.dpi": 110,
                     "axes.spines.top": False, "axes.spines.right": False})
COL = {"Logit": "#7f7f7f", "Random Forest": "#1f77b4", "Gradient Boosting": "#d62728"}
LABNAME = {"drop": "Giảm mạnh (ΔLNST/TTS < −1%)", "y": "Tăng/giảm LNST"}
LASTF = TEST_FEATURE_YEARS[-1]


def prep():
    M = load_features(market=True)
    F, IND = feature_cols(M), industry_cols(M)
    M = M[M.y.notna() & M.delta.notna() & np.isfinite(M.delta) & M.year.between(2017, 2024)].copy()
    M["drop"] = (M.delta < DROP_THRESHOLD).astype(int)
    return M, F, IND


def fold(M, F, IND, lab, ft, frac=1.0, seed=SEED):
    tr, te = M[M.year <= ft - 1], M[M.year == ft]
    if frac < 1:
        tr = tr.sample(frac=frac, random_state=seed)
    Xtr, Xte = winsorize(clean_inf(tr[F + IND]), clean_inf(te[F + IND]), F)
    return Xtr, tr[lab].values, Xte, te[lab].values


def imputed(Xtr, Xte):
    im = SimpleImputer(strategy="median").fit(Xtr)
    return (pd.DataFrame(im.transform(Xtr), columns=Xtr.columns, index=Xtr.index),
            pd.DataFrame(im.transform(Xte), columns=Xte.columns, index=Xte.index))


def models():
    return {"Logit": make_logit(), "Random Forest": RandomForestClassifier(**RF_PARAMS),
            "Gradient Boosting": HistGradientBoostingClassifier(**GB_PARAMS)}


def fit_predict(mod, name, Xtr, ytr, Xte):
    if name == "Gradient Boosting":
        mod.fit(Xtr, ytr); return mod, mod.predict_proba(Xte)[:, 1]
    if name == "Random Forest":
        A, B = imputed(Xtr, Xte); mod.fit(A, ytr); return mod, mod.predict_proba(B)[:, 1]
    mod.fit(Xtr, ytr); return mod, mod.predict_proba(Xte)[:, 1]


def pooled(M, F, IND, lab):
    out = {k: [] for k in models()}; ys = []
    for ft in TEST_FEATURE_YEARS:
        Xtr, ytr, Xte, yte = fold(M, F, IND, lab, ft)
        ys.append(yte)
        for k, mod in models().items():
            out[k].append(fit_predict(mod, k, Xtr, ytr, Xte)[1])
    return np.concatenate(ys), {k: np.concatenate(v) for k, v in out.items()}


def fig_roc_pr(P):
    fig, ax = plt.subplots(2, 2, figsize=(11, 9))
    for r, lab in enumerate(["drop", "y"]):
        y, pr = P[lab]
        for k, p in pr.items():
            f, t, _ = roc_curve(y, p); ax[r, 0].plot(f, t, c=COL[k], label=f"{k} (AUC {roc_auc_score(y, p):.3f})")
            pc, rc, _ = precision_recall_curve(y, p); ax[r, 1].plot(rc, pc, c=COL[k], label=f"{k} (AP {average_precision_score(y, p):.3f})")
        ax[r, 0].plot([0, 1], [0, 1], "k--", lw=.8); ax[r, 1].axhline(y.mean(), c="k", ls="--", lw=.8, label=f"Tỷ lệ nền {y.mean():.2f}")
        ax[r, 0].set(title=f"ROC – {LABNAME[lab]}", xlabel="Tỷ lệ dương tính giả", ylabel="Tỷ lệ dương tính thật")
        ax[r, 1].set(title=f"Precision–Recall – {LABNAME[lab]}", xlabel="Recall", ylabel="Precision")
        ax[r, 0].legend(loc="lower right", fontsize=8); ax[r, 1].legend(loc="upper right", fontsize=8)
    fig.suptitle("Hình 1. ROC và Precision–Recall (gộp 4 năm test 2022–2025)", y=.995); fig.tight_layout()
    fig.savefig(FIGURES / "fig1_roc_pr.png"); plt.close(fig)


def fig_calib_lift(P):
    y, pr = P["drop"]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
    ax[0].plot([0, 1], [0, 1], "k--", lw=.8, label="Hiệu chỉnh hoàn hảo")
    rows = []
    for k, p in pr.items():
        fr, mp = calibration_curve(y, p, n_bins=8, strategy="quantile"); ax[0].plot(mp, fr, "o-", c=COL[k], label=k)
    ax[0].set(title="Hiệu chỉnh xác suất (nhãn giảm mạnh)", xlabel="P dự báo trung bình", ylabel="Tỷ lệ giảm mạnh thực tế"); ax[0].legend(fontsize=8)
    w = .27
    for j, (k, p) in enumerate(pr.items()):
        d = pd.DataFrame({"p": p, "y": y}); d["dec"] = pd.qcut(d.p.rank(method="first"), 10, labels=False) + 1
        t = d.groupby("dec").y.mean() / y.mean(); ax[1].bar(t.index + (j - 1) * w, t.values, w, color=COL[k], label=k)
        rows += [dict(model=k, decile=i, lift=v) for i, v in t.items()]
    ax[1].axhline(1, c="k", lw=.8); ax[1].set(title="Lift theo decile P(giảm mạnh) (10 = rủi ro cao nhất)", xlabel="Decile", ylabel="Lift so với tỷ lệ nền"); ax[1].legend(fontsize=8)
    p = pr["Random Forest"]; bins = np.linspace(0, p.max(), 30)
    ax[2].hist(p[y == 0], bins, alpha=.6, color="#1f77b4", label="Không giảm mạnh", density=True)
    ax[2].hist(p[y == 1], bins, alpha=.6, color="#d62728", label="Giảm mạnh", density=True)
    ax[2].set(title="Phân phối điểm Random Forest theo lớp thực tế", xlabel="P(giảm mạnh)", ylabel="Mật độ"); ax[2].legend(fontsize=8)
    fig.suptitle("Hình 2. Hiệu chỉnh, lift và phân phối điểm (gộp test 2022–2025)", y=1.02); fig.tight_layout()
    fig.savefig(FIGURES / "fig2_calibration_lift.png", bbox_inches="tight"); plt.close(fig)
    pd.DataFrame(rows).to_csv(TABLES / "diag_lift_decile.csv", index=False)


def fig_rf(M, F, IND, lab="drop"):
    Xtr, ytr, Xte, yte = fold(M, F, IND, lab, LASTF); A, B = imputed(Xtr, Xte)
    fig, ax = plt.subplots(1, 3, figsize=(16, 5))
    rf = RandomForestClassifier(**{**RF_PARAMS, "n_estimators": 50}, oob_score=True, warm_start=True); res = []
    for n in [50, 100, 150, 200, 300, 400, 500, 700]:
        rf.set_params(n_estimators=n); rf.fit(A, ytr)
        res.append((n, roc_auc_score(ytr, rf.oob_decision_function_[:, 1]), roc_auc_score(yte, rf.predict_proba(B)[:, 1])))
    r = np.array(res); ax[0].plot(r[:, 0], r[:, 1], "o-", label="OOB AUC (train)"); ax[0].plot(r[:, 0], r[:, 2], "s-", label="AUC test")
    ax[0].set(title="OOB AUC theo số cây", xlabel="Số cây", ylabel="AUC"); ax[0].legend()
    lr = []
    for leaf in [1, 5, 10, 20, 40, 80]:
        m = RandomForestClassifier(**{**RF_PARAMS, "min_samples_leaf": leaf}).fit(A, ytr)
        lr.append((leaf, roc_auc_score(ytr, m.predict_proba(A)[:, 1]), roc_auc_score(yte, m.predict_proba(B)[:, 1])))
    lr = np.array(lr); ax[1].plot(lr[:, 0], lr[:, 1], "o-", label="AUC train"); ax[1].plot(lr[:, 0], lr[:, 2], "s-", label="AUC test"); ax[1].set_xscale("log")
    ax[1].axvline(RF_PARAMS["min_samples_leaf"], c="k", ls=":", lw=.8); ax[1].set(title="Độ nhạy min_samples_leaf (đường chấm = giá trị đang dùng)", xlabel="min_samples_leaf", ylabel="AUC"); ax[1].legend()
    rf = RandomForestClassifier(**RF_PARAMS).fit(A, ytr)
    pi = permutation_importance(rf, B, yte, scoring="roc_auc", n_repeats=10, random_state=SEED, n_jobs=-1)
    imp = pd.DataFrame({"impurity": rf.feature_importances_, "permutation": pi.importances_mean}, index=A.columns)
    top = imp.sort_values("permutation", ascending=False).head(12)[::-1]; y_ = np.arange(len(top))
    ax[2].barh(y_ + .2, top.permutation, .4, label="Permutation (ΔAUC test)", color="#1f77b4")
    ax[2].barh(y_ - .2, top.impurity, .4, label="Impurity (MDI)", color="#aec7e8")
    ax[2].set_yticks(y_); ax[2].set_yticklabels(top.index); ax[2].set(title="Độ quan trọng biến (top 12)"); ax[2].legend(fontsize=8)
    fig.suptitle(f"Hình 3. Random Forest – nhãn {LABNAME[lab]}, fold test nhãn {LASTF+1}", y=1.02); fig.tight_layout()
    fig.savefig(FIGURES / "fig3_random_forest.png", bbox_inches="tight"); plt.close(fig)
    imp.sort_values("permutation", ascending=False).to_csv(TABLES / "diag_rf_importance.csv")
    return imp


def fig_gb(M, F, IND, lab="drop"):
    Xtr, ytr, Xte, yte = fold(M, F, IND, lab, LASTF)
    fig, ax = plt.subplots(1, 3, figsize=(16, 5))
    gb = HistGradientBoostingClassifier(**{**GB_PARAMS, "max_iter": 400}).fit(Xtr, ytr)
    tr_a = [roc_auc_score(ytr, p[:, 1]) for p in gb.staged_predict_proba(Xtr)]
    te_a = [roc_auc_score(yte, p[:, 1]) for p in gb.staged_predict_proba(Xte)]
    it = np.arange(1, len(te_a) + 1); ax[0].plot(it, tr_a, label="AUC train"); ax[0].plot(it, te_a, label="AUC test")
    ax[0].axvline(GB_PARAMS["max_iter"], c="k", ls=":", lw=.8); ax[0].axvline(int(np.argmax(te_a)) + 1, c="r", ls=":", lw=.8)
    ax[0].set(title=f"AUC theo số vòng lặp (đen: đang dùng; đỏ: test cao nhất, {int(np.argmax(te_a))+1})", xlabel="Số vòng lặp (cây)", ylabel="AUC"); ax[0].legend()
    dep = []
    for d in [1, 2, 3, 4, 6, 8]:
        m = HistGradientBoostingClassifier(**{**GB_PARAMS, "max_depth": d}).fit(Xtr, ytr)
        dep.append((d, roc_auc_score(ytr, m.predict_proba(Xtr)[:, 1]), roc_auc_score(yte, m.predict_proba(Xte)[:, 1])))
    dep = np.array(dep); ax[1].plot(dep[:, 0], dep[:, 1], "o-", label="AUC train"); ax[1].plot(dep[:, 0], dep[:, 2], "s-", label="AUC test")
    ax[1].axvline(GB_PARAMS["max_depth"], c="k", ls=":", lw=.8); ax[1].set(title="Độ nhạy độ sâu cây (đường chấm = đang dùng)", xlabel="max_depth", ylabel="AUC"); ax[1].legend()
    gb = HistGradientBoostingClassifier(**GB_PARAMS).fit(Xtr, ytr)
    pi = permutation_importance(gb, Xte, yte, scoring="roc_auc", n_repeats=10, random_state=SEED, n_jobs=-1)
    imp = pd.Series(pi.importances_mean, index=Xte.columns).sort_values(ascending=False)
    top = imp.head(12)[::-1]; ax[2].barh(top.index, top.values, color="#d62728"); ax[2].set(title="Permutation importance (ΔAUC test, top 12)")
    fig.suptitle(f"Hình 4. Gradient Boosting nông – nhãn {LABNAME[lab]}, fold test nhãn {LASTF+1}", y=1.02); fig.tight_layout()
    fig.savefig(FIGURES / "fig4_gradient_boosting.png", bbox_inches="tight"); plt.close(fig)
    pd.DataFrame({"iteration": it, "auc_train": tr_a, "auc_test": te_a}).to_csv(TABLES / "diag_gb_staged_auc.csv", index=False)
    imp.rename("perm_importance_auc").to_csv(TABLES / "diag_gb_importance.csv")
    return imp


def fig_learning(M, F, IND):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.8)); rows = []
    for a, lab in zip(ax, ["drop", "y"]):
        for k in models():
            xs, ms, ss = [], [], []
            for frac in [.1, .2, .4, .6, .8, 1.0]:
                v = []
                for sd in range(5 if frac < 1 else 1):
                    Xtr, ytr, Xte, yte = fold(M, F, IND, lab, LASTF, frac, sd)
                    v.append(roc_auc_score(yte, fit_predict(models()[k], k, Xtr, ytr, Xte)[1]))
                xs.append(len(Xtr)); ms.append(np.mean(v)); ss.append(np.std(v)); rows.append(dict(label=lab, model=k, n_train=len(Xtr), auc=np.mean(v), sd=np.std(v)))
            xs, ms, ss = map(np.array, (xs, ms, ss)); a.plot(xs, ms, "o-", c=COL[k], label=k); a.fill_between(xs, ms - ss, ms + ss, color=COL[k], alpha=.15)
        a.axhline(.5, c="k", ls="--", lw=.8); a.set(title=LABNAME[lab], xlabel="Số mẫu train", ylabel=f"AUC test (nhãn {LASTF+1})"); a.legend(fontsize=8)
    fig.suptitle("Hình 5. Đường cong học (băng = ±1 độ lệch chuẩn qua 5 lần lấy mẫu con)", y=1.02); fig.tight_layout()
    fig.savefig(FIGURES / "fig5_learning_curve.png", bbox_inches="tight"); plt.close(fig)
    pd.DataFrame(rows).to_csv(TABLES / "diag_learning_curve.csv", index=False)


def fig_pdp(M, F, IND, rf_imp, gb_imp, lab="drop"):
    Xtr, ytr, Xte, yte = fold(M, F, IND, lab, LASTF); A, B = imputed(Xtr, Xte)
    feats = list(rf_imp.sort_values("permutation", ascending=False).head(3).index)
    rf = RandomForestClassifier(**RF_PARAMS).fit(A, ytr); gb = HistGradientBoostingClassifier(**GB_PARAMS).fit(Xtr, ytr)
    fig, ax = plt.subplots(2, 3, figsize=(14, 7))
    PartialDependenceDisplay.from_estimator(rf, B, feats, ax=ax[0], grid_resolution=20, line_kw={"color": COL["Random Forest"]})
    PartialDependenceDisplay.from_estimator(gb, Xte, feats, ax=ax[1], grid_resolution=20, line_kw={"color": COL["Gradient Boosting"]})
    for a in ax[:, 1:].ravel():
        a.set_ylabel("")
    ax[0, 0].set_ylabel("RF: P(giảm mạnh) trung bình"); ax[1, 0].set_ylabel("GB: log-odds trung bình (chưa qua sigmoid)")
    fig.suptitle(f"Hình 6. Partial dependence của 3 biến quan trọng nhất theo RF (nhãn {LABNAME[lab]})", y=1.0); fig.tight_layout()
    fig.savefig(FIGURES / "fig6_partial_dependence.png", bbox_inches="tight"); plt.close(fig)


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    M, F, IND = prep()
    P = {lab: pooled(M, F, IND, lab) for lab in ["drop", "y"]}
    summ = [dict(label=lab, model=k, auc=roc_auc_score(y, p), ap=average_precision_score(y, p), base_rate=y.mean(), n=len(y))
            for lab, (y, pr) in P.items() for k, p in pr.items()]
    pd.DataFrame(summ).to_csv(TABLES / "diag_pooled_metrics.csv", index=False); print(pd.DataFrame(summ).round(3).to_string())
    fig_roc_pr(P); fig_calib_lift(P)
    rf_imp = fig_rf(M, F, IND); gb_imp = fig_gb(M, F, IND)
    fig_learning(M, F, IND); fig_pdp(M, F, IND, rf_imp, gb_imp)
    print("Đã lưu hình vào", FIGURES)


if __name__ == "__main__":
    main()
