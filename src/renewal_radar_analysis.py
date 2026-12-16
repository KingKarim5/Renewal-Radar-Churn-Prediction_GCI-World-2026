# %% [markdown]
# # Renewal Radar — Telecom churn prediction and retention targeting (PoC analysis)
#
# **GCI World 2026 September — Final Assignment**
#
# This notebook reproduces every number and chart in the slide deck.
#
# | Section | Content |
# |---|---|
# | 0 | Setup and data loading (works locally and on Google Colab) |
# | 1 | Data quality checks |
# | 2 | Exploratory data analysis (EDA): where and when churn happens |
# | 3 | Problem definition |
# | 4 | Feature engineering |
# | 5 | Experiments: baseline vs. 4 models, 5-fold cross-validation, hold-out test |
# | 6 | Model interpretation: risk deciles and drivers |
# | 7 | Business impact simulation (base-rate corrected), sensitivity and break-even |
# | 8 | Export of chart data for the slides |
#
# Random seed is fixed (`SEED = 42`) so rerunning gives the same numbers.

# %%
import os, json, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import lightgbm as lgb
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import roc_auc_score, accuracy_score, recall_score, precision_score, roc_curve

warnings.filterwarnings("ignore")
pd.set_option("display.max_columns", 120)
SEED = 42
np.random.seed(SEED)

# Colour palette shared with the slides
NAVY, CORAL, TEAL, GREY = "#14213D", "#E4572E", "#1B998B", "#9AA5B1"
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})

# %% [markdown]
# ## 0. Load data
# Place `Client.csv` and `Record.csv` in the repository's `data/` folder (see `data/README.md`),
# or set the `DATA_DIR` environment variable to the folder that contains them.
# On Google Colab the cell mounts Google Drive and searches My Drive for the two files.

# %%
# Repository root: works whether this runs from the repo root, notebooks/ or src/
ROOT = Path.cwd().parent if Path.cwd().name in ("notebooks", "src") else Path.cwd()

try:  # Google Colab: mount Drive automatically
    from google.colab import drive
    drive.mount("/content/drive")
    IN_COLAB = True
except ImportError:
    IN_COLAB = False

CANDIDATES = [Path(os.environ["DATA_DIR"])] if "DATA_DIR" in os.environ else []
CANDIDATES += [ROOT / "data", ROOT / "data" / "telecom", Path("/content/drive/MyDrive/Final Assignment/telecom")]
DATA_DIR = next((p for p in CANDIDATES if (p / "Client.csv").exists()), None)
if DATA_DIR is None and IN_COLAB:  # search the whole of My Drive for Client.csv
    DATA_DIR = next((p.parent for p in Path("/content/drive/MyDrive").rglob("Client.csv")), None)
assert DATA_DIR is not None, "Client.csv not found - put Client.csv and Record.csv in data/ (see data/README.md)"
print("Data folder:", DATA_DIR.relative_to(ROOT) if DATA_DIR.is_relative_to(ROOT) else DATA_DIR)
OUT_DIR = ROOT / "reports" / "figures"; OUT_DIR.mkdir(parents=True, exist_ok=True)

client = pd.read_csv(DATA_DIR / "Client.csv")
record = pd.read_csv(DATA_DIR / "Record.csv")
print("Client:", client.shape, " Record:", record.shape)

df = record.merge(client, on="Customer_ID", how="inner", validate="one_to_one")
print("Merged:", df.shape)
EXPORT = {}   # numbers exported for the slide deck

# %% [markdown]
# ## 1. Data quality

# %%
print("Duplicate Customer_ID:", df.Customer_ID.duplicated().sum())
print("Customers only in one table:",
      len(set(client.Customer_ID) ^ set(record.Customer_ID)))
miss = df.isna().mean().sort_values(ascending=False)
print("\nColumns with >20% missing values:\n", (miss[miss > 0.2] * 100).round(1))
print("\nImplausible values: eqpdays<0 =", (df.eqpdays < 0).sum(),
      "| rev_Mean<0 =", (df.rev_Mean < 0).sum(),
      "| usage block fully missing (rev_Mean NaN) =", df.rev_Mean.isna().sum())

churn_rate = df.churn.mean()
print(f"\nChurn rate in file: {churn_rate:.1%}")
EXPORT["n_customers"] = int(len(df)); EXPORT["n_cols"] = int(df.shape[1])
EXPORT["churn_rate_file"] = round(float(churn_rate), 4)
EXPORT["missing_top"] = {k: round(float(v), 3) for k, v in miss.head(8).items()}
EXPORT["arpu"] = round(float(df.rev_Mean.mean()), 2)
EXPORT["arpu_median"] = round(float(df.rev_Mean.median()), 2)

# %% [markdown]
# **Reading:** the two tables join 1:1 with no orphans. Demographic columns (cars, dwelling, income,
# home ownership) are 25–50% missing, so they get "missing" flags instead of being trusted.
#
# **The 49.6% churn rate is a study sample, not reality.** US carriers report 0.9–1.1% *monthly* postpaid
# churn (AT&T, Verizon Q3 2025). A 50/50 file means churners were over-sampled for analysis. Two consequences:
# 1. We judge models with **ranking metrics (ROC-AUC, lift)**, which do not depend on the class mix.
# 2. In the business case we **re-weight results to a realistic churn rate** (Section 7) instead of
#    pretending half of all customers leave every month.

# %% [markdown]
# ## 2. EDA — when and why do customers leave?

# %%
def churn_by(col, bins, labels):
    s = pd.cut(df[col], bins=bins, labels=labels)
    g = df.groupby(s, observed=True).agg(customers=("churn", "size"), churn_rate=("churn", "mean"),
                                         arpu=("rev_Mean", "mean"))
    return g

tenure = churn_by("months", [0, 6, 9, 10, 11, 12, 13, 18, 24, 36, 70],
                  ["1-6", "7-9", "10", "11", "12", "13", "14-18", "19-24", "25-36", "37+"])
print(tenure.round(3))

fig, ax = plt.subplots(figsize=(8, 3.6))
colors = [CORAL if l in ["11", "12"] else GREY for l in tenure.index]
ax.bar(tenure.index, tenure.churn_rate * 100, color=colors)
ax.set_ylabel("Churn rate (%)"); ax.set_xlabel("Months as a customer")
ax.set_title("Churn jumps when the first-year contract ends (months 11–12)")
for i, v in enumerate(tenure.churn_rate * 100): ax.text(i, v + 1, f"{v:.0f}", ha="center", fontsize=9)
plt.tight_layout(); plt.savefig(OUT_DIR / "eda_tenure.png", dpi=200); plt.show()
EXPORT["tenure"] = {"labels": list(tenure.index), "churn": [round(float(v) * 100, 1) for v in tenure.churn_rate],
                    "n": [int(v) for v in tenure.customers]}

# %%
eqp = churn_by("eqpdays", [-100, 180, 365, 540, 730, 5000], ["<6 mo", "6-12 mo", "12-18 mo", "18-24 mo", "24+ mo"])
print(eqp.round(3))
fig, ax = plt.subplots(figsize=(6, 3.6))
ax.bar(eqp.index, eqp.churn_rate * 100, color=[GREY, GREY, CORAL, CORAL, CORAL])
ax.set_ylabel("Churn rate (%)"); ax.set_xlabel("Age of current handset")
ax.set_title("Older handsets churn more")
for i, v in enumerate(eqp.churn_rate * 100): ax.text(i, v + 1, f"{v:.0f}", ha="center", fontsize=9)
plt.tight_layout(); plt.savefig(OUT_DIR / "eda_handset.png", dpi=200); plt.show()
EXPORT["handset"] = {"labels": list(eqp.index), "churn": [round(float(v) * 100, 1) for v in eqp.churn_rate],
                     "n": [int(v) for v in eqp.customers]}
old = df.eqpdays > 365
EXPORT["share_old_handset"] = round(float(old.mean()), 3)
EXPORT["churn_old_vs_new"] = [round(float(df.churn[old].mean()) * 100, 1), round(float(df.churn[~old].mean()) * 100, 1)]

# %%
# Other candidate signals: usage trend, handset capability/price, credit class, customer-care contact
usage = churn_by("change_mou", [-1e9, -200, -50, 50, 1e9], ["fell >200 min", "fell 50-200", "stable ±50", "rose >50"])
price = churn_by("hnd_price", [-1, 40, 80, 130, 1e9], ["<$40", "$40-80", "$80-130", "$130+"])
care = churn_by("custcare_Mean", [-1, 0, 3, 1e9], ["0 calls", "0-3", "3+"])
print(usage.round(3)); print(price.round(3)); print(care.round(3))
print(df.groupby("hnd_webcap").churn.agg(["size", "mean"]).round(3))
EXPORT["usage"] = {"labels": list(usage.index), "churn": [round(float(v) * 100, 1) for v in usage.churn_rate]}
EXPORT["price"] = {"labels": list(price.index), "churn": [round(float(v) * 100, 1) for v in price.churn_rate]}
EXPORT["care"] = {"labels": list(care.index), "churn": [round(float(v) * 100, 1) for v in care.churn_rate]}

# Combined pain point: in renewal window AND old handset
win = df.months.between(11, 12)
combo = pd.DataFrame({"segment": ["Neither", "Old handset only", "Renewal window only", "Both"],
                      "churn": [df.churn[~win & ~old].mean(), df.churn[~win & old].mean(),
                                df.churn[win & ~old].mean(), df.churn[win & old].mean()],
                      "n": [(~win & ~old).sum(), (~win & old).sum(), (win & ~old).sum(), (win & old).sum()]})
print(combo.round(3))
EXPORT["combo"] = {"labels": list(combo.segment), "churn": [round(float(v) * 100, 1) for v in combo.churn],
                   "n": [int(v) for v in combo.n]}
EXPORT["window_share"] = round(float(win.mean()), 3)
EXPORT["window_churn"] = round(float(df.churn[win].mean()) * 100, 1)
EXPORT["pre_window_churn"] = round(float(df.churn[df.months.between(7, 10)].mean()) * 100, 1)
print("Churn months 7-10:", EXPORT["pre_window_churn"], "| months 11-12:", EXPORT["window_churn"])

# %% [markdown]
# **EDA findings → early hypotheses**
#
# | Finding | Inference | Pain point to test |
# |---|---|---|
# | Churn 31% at months 7–9 and 40% at month 10 → **65% at month 11**, 62% at month 12 | Churn is measured 31–60 days later, i.e. exactly when the 12-month contract ends | Company A does not act *before* the renewal date |
# | Handset >12 months: 54–58% churn vs. 42% for <6 months | Competitors win customers with a new phone | No proactive upgrade offer |
# | Usage fell by >200 min: 55% churn | Customers "leave quietly" before they cancel | Early-warning signal is not used |
# | Cheap / no-web handsets churn more (57–58%) | Low-engagement devices | Device lever again |
# | Customers who call care churn *less* | Silent customers are the risk, not complainers | Reactive (call-centre) retention misses them |
#
# Revenue does not differ much between churners and stayers, so the money at stake depends on *who* we save.

# %% [markdown]
# ## 3. Problem definition
# * **Business objective:** reduce churn and protect recurring revenue at a cost lower than the revenue saved.
# * **Decision supported:** each month, *which* customers should the retention team contact, and with *which* offer?
# * **Target (y):** `churn` = 1 if the customer left 31–60 days after the observation date. One row per customer.
#   The 30-day gap gives the team a month to act — a usable early-warning window.
# * **ML task:** binary classification producing a churn probability per customer.
# * **Metric:** ROC-AUC (quality of the ranking, independent of the 50/50 sample mix) and top-decile lift
#   (how much richer in churners the contact list is than a random list). Accuracy is reported only for reference.
# * **Output used by the business:** expected monthly revenue at risk = P(churn) × monthly revenue → ranked contact list.

# %% [markdown]
# ## 4. Feature engineering

# %%
def build_features(d):
    X = d.drop(columns=["churn", "Customer_ID"]).copy()
    # Fairness: do not use ethnicity to decide who receives offers
    X = X.drop(columns=["ethnic"])
    # --- business-driven features ---
    X["renewal_window"] = X.months.between(11, 12).astype(int)          # contract ends within the 31-60 day churn window
    X["months_to_anniv"] = (12 - X.months % 12) % 12                     # months until next contract anniversary
    X["handset_years"] = X.eqpdays / 365
    X["handset_old"] = (X.eqpdays > 365).astype(int)
    X["handset_vs_tenure"] = X.eqpdays / (X.months * 30.4).clip(lower=1)  # >1 = kept the phone longer than the contract
    X["usage_trend_pct"] = X.change_mou / X.avg3mou.replace(0, np.nan)
    X["rev_trend_pct"] = X.change_rev / X.avg3rev.replace(0, np.nan)
    X["overage_share"] = X.ovrrev_Mean / X.rev_Mean.replace(0, np.nan)
    X["drop_rate"] = X.drop_blk_Mean / X.attempt_Mean.replace(0, np.nan)
    X["rev_per_min"] = X.rev_Mean / X.mou_Mean.replace(0, np.nan)
    X["recent_vs_life_mou"] = X.avg3mou / X.avgmou.replace(0, np.nan)
    X["credit_class"] = X.crclscod.astype(str).str[0]
    X["any_care_call"] = (X.custcare_Mean > 0).astype(int)
    X = X.replace([np.inf, -np.inf], np.nan)
    return X

X = build_features(df)
y = df.churn.values
cat_cols = X.select_dtypes(include=["object", "string", "str"]).columns.tolist()
num_cols = [c for c in X.columns if c not in cat_cols]
print(len(num_cols), "numeric and", len(cat_cols), "categorical features")

# Show that an engineered feature carries signal
print(df.groupby(X.renewal_window).churn.mean().round(3))

# %% [markdown]
# **Encoding and scaling** (decided by model type):
# * Tree models (Decision tree, Random forest): categories one-hot encoded, missing numbers imputed with the median.
# * LightGBM: native categorical handling and native missing-value handling (no imputation needed).
# * Logistic regression: median imputation + **standardisation** (it is weight-based, so scale matters) + one-hot encoding.
# * Leakage check: all features describe the customer *at the observation date*; the target is measured 31–60 days later.

# %%
X_tr, X_te, y_tr, y_te, idx_tr, idx_te = train_test_split(
    X, y, np.arange(len(X)), test_size=0.2, random_state=SEED, stratify=y)
print("Train", X_tr.shape, "Test", X_te.shape)

def ohe():
    return OneHotEncoder(handle_unknown="ignore", min_frequency=50, sparse_output=False)

pre_linear = ColumnTransformer([
    ("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), num_cols),
    ("cat", make_pipeline(SimpleImputer(strategy="constant", fill_value="missing"), ohe()), cat_cols)])
pre_tree = ColumnTransformer([
    ("num", SimpleImputer(strategy="median", add_indicator=True), num_cols),
    ("cat", make_pipeline(SimpleImputer(strategy="constant", fill_value="missing"), ohe()), cat_cols)])

def to_lgb(Xd):
    Xd = Xd.copy()
    for c in cat_cols: Xd[c] = Xd[c].astype("category")
    return Xd
X_tr_l, X_te_l = to_lgb(X_tr), to_lgb(X_te)
for c in cat_cols:  # same category set in train and test
    X_te_l[c] = X_te_l[c].cat.set_categories(X_tr_l[c].cat.categories)

# %% [markdown]
# ## 5. Experiments — model comparison
# All models are compared under the same 5-fold stratified cross-validation on the training set (80%).
# The hold-out test set (20%) is touched only once, for the final model.
#
# | Model | Why try it |
# |---|---|
# | Always "stay" (baseline) | Any useful model must beat it (AUC = 0.50) |
# | Logistic regression | Simple, explainable, standard churn benchmark |
# | Decision tree | Rules executives can read |
# | Random forest | Many trees averaged — captures interactions |
# | LightGBM (gradient boosting) | State of the art for tabular data, handles missing values and categories natively |

# %%
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
models = {
    "Always 'stay' (baseline)": make_pipeline(pre_tree, DummyClassifier(strategy="most_frequent")),
    "Logistic regression": make_pipeline(pre_linear, LogisticRegression(C=0.1, max_iter=2000)),
    "Decision tree": make_pipeline(pre_tree, DecisionTreeClassifier(max_depth=7, min_samples_leaf=200, random_state=SEED)),
    "Random forest": make_pipeline(pre_tree, RandomForestClassifier(n_estimators=300, min_samples_leaf=20,
                                                                    max_features="sqrt", n_jobs=-1, random_state=SEED)),
}
cv_results = {}
for name, m in models.items():
    t = time.time()
    s = cross_val_score(m, X_tr, y_tr, cv=cv, scoring="roc_auc", n_jobs=1)
    cv_results[name] = (s.mean(), s.std())
    print(f"{name:28s} AUC {s.mean():.4f} ± {s.std():.4f}  ({time.time()-t:.0f}s)")

# %% [markdown]
# ### LightGBM: small hyper-parameter search (training data only, 5-fold CV, early stopping)

# %%
grid = [dict(num_leaves=31, learning_rate=0.05, min_child_samples=50),
        dict(num_leaves=63, learning_rate=0.03, min_child_samples=100),
        dict(num_leaves=127, learning_rate=0.03, min_child_samples=200)]
base = dict(n_estimators=3000, subsample=0.8, subsample_freq=1, colsample_bytree=0.6,
            reg_lambda=1.0, random_state=SEED, verbose=-1)
best = None
for g in grid:
    aucs, iters = [], []
    for tr, va in cv.split(X_tr_l, y_tr):
        m = lgb.LGBMClassifier(**base, **g)
        m.fit(X_tr_l.iloc[tr], y_tr[tr], eval_set=[(X_tr_l.iloc[va], y_tr[va])], eval_metric="auc",
              callbacks=[lgb.early_stopping(100, verbose=False)])
        aucs.append(roc_auc_score(y_tr[va], m.predict_proba(X_tr_l.iloc[va])[:, 1])); iters.append(m.best_iteration_)
    print(g, f"AUC {np.mean(aucs):.4f} ± {np.std(aucs):.4f}  trees≈{int(np.mean(iters))}")
    if best is None or np.mean(aucs) > best[0]:
        best = (np.mean(aucs), np.std(aucs), g, int(np.mean(iters)))
cv_results["LightGBM (tuned)"] = (best[0], best[1])
print("Best:", best)

# %%
# Final model: retrain on full training set with the chosen settings, evaluate once on the hold-out test set
final = lgb.LGBMClassifier(**{**base, "n_estimators": best[3]}, **best[2]).fit(X_tr_l, y_tr)
p_te = final.predict_proba(X_te_l)[:, 1]
test_auc = roc_auc_score(y_te, p_te)

# Hold-out scores of the other models (same split) for a fair table
holdout = {}
for name, m in models.items():
    m.fit(X_tr, y_tr); pp = m.predict_proba(X_te)[:, 1]
    holdout[name] = (roc_auc_score(y_te, pp), accuracy_score(y_te, pp > 0.5))
holdout["LightGBM (tuned)"] = (test_auc, accuracy_score(y_te, p_te > 0.5))

res = pd.DataFrame({"CV AUC": {k: v[0] for k, v in cv_results.items()},
                    "CV AUC sd": {k: v[1] for k, v in cv_results.items()},
                    "Test AUC": {k: v[0] for k, v in holdout.items()},
                    "Test accuracy": {k: v[1] for k, v in holdout.items()}}).round(4)
print(res)
pred = (p_te > 0.5).astype(int)
print(f"LightGBM test: AUC {test_auc:.4f} | accuracy {accuracy_score(y_te, pred):.3f} | "
      f"recall {recall_score(y_te, pred):.3f} | precision {precision_score(y_te, pred):.3f}")
EXPORT["models"] = {k: {"cv_auc": float(r["CV AUC"]), "cv_sd": float(r["CV AUC sd"]), "test_auc": float(r["Test AUC"]),
                        "test_acc": float(r["Test accuracy"])} for k, r in res.iterrows()}
EXPORT["lgb_params"] = {**best[2], "n_estimators": best[3]}
EXPORT["lgb_test"] = {"auc": round(float(test_auc), 4), "acc": round(float(accuracy_score(y_te, pred)), 4),
                      "recall": round(float(recall_score(y_te, pred)), 4),
                      "precision": round(float(precision_score(y_te, pred)), 4)}

fig, ax = plt.subplots(figsize=(4.5, 4.2))
for name, m in models.items():
    if "baseline" in name: continue
    fpr, tpr, _ = roc_curve(y_te, m.predict_proba(X_te)[:, 1]); ax.plot(fpr, tpr, color=GREY, lw=1, label=name)
fpr, tpr, _ = roc_curve(y_te, p_te); ax.plot(fpr, tpr, color=CORAL, lw=2.5, label="LightGBM (tuned)")
ax.plot([0, 1], [0, 1], "--", color="black", lw=0.8); ax.legend(fontsize=7); ax.set_title("ROC curves (test set)")
ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
plt.tight_layout(); plt.savefig(OUT_DIR / "roc.png", dpi=200); plt.show()

# %% [markdown]
# ## 6. Interpretation — does the ranking work, and what drives it?

# %%
dec = pd.qcut(pd.Series(p_te).rank(method="first", ascending=False), 10, labels=range(1, 11))
dec_tab = pd.DataFrame({"decile": dec, "y": y_te}).groupby("decile", observed=True).y.mean()
print((dec_tab * 100).round(1))
lift_top = dec_tab.iloc[0] / y_te.mean()
print(f"Top-decile lift: {lift_top:.2f}x | top-decile churn {dec_tab.iloc[0]:.1%} vs bottom {dec_tab.iloc[-1]:.1%}")
EXPORT["deciles"] = [round(float(v) * 100, 1) for v in dec_tab.values]
EXPORT["lift_top"] = round(float(lift_top), 2)

imp = pd.Series(final.booster_.feature_importance("gain"), index=X_tr_l.columns)
imp = (imp / imp.sum()).sort_values(ascending=False)
print((imp.head(20) * 100).round(1))
# Group raw columns into business "drivers" that a manager can act on
groups = {
    "Contract timing (tenure, renewal window)": ["months", "renewal_window", "months_to_anniv"],
    "Handset age & quality": ["eqpdays", "handset_years", "handset_old", "handset_vs_tenure", "hnd_price",
                              "hnd_webcap", "refurb_new", "phones", "models", "dualband"],
    "Usage trend (falling minutes / bill)": ["change_mou", "change_rev", "usage_trend_pct", "rev_trend_pct",
                                             "recent_vs_life_mou", "avg3mou", "avg3qty", "avg3rev"],
    "Usage & spend level": ["mou_Mean", "rev_Mean", "totmrc_Mean", "avgmou", "avgqty", "avgrev", "avg6mou", "avg6qty",
                            "avg6rev", "totmou", "totrev", "adjrev", "adjmou", "adjqty", "totcalls", "rev_per_min",
                            "ovrmou_Mean", "ovrrev_Mean", "vceovr_Mean", "datovr_Mean", "overage_share"],
    "Region": ["area"],
    "Credit class & account": ["crclscod", "credit_class", "asl_flag", "uniqsubs", "actvsubs", "new_cell", "creditcd"],
    "Network quality (dropped / blocked)": ["drop_vce_Mean", "drop_dat_Mean", "blck_vce_Mean", "blck_dat_Mean",
                                            "drop_blk_Mean", "drop_rate", "unan_vce_Mean", "unan_dat_Mean"],
    "Customer-care contact": ["custcare_Mean", "ccrndmou_Mean", "cc_mou_Mean", "any_care_call"],
}
grouped = {g: float(imp.reindex(cols).fillna(0).sum()) for g, cols in groups.items()}
grouped["Other usage & demographics"] = float(1 - sum(grouped.values()))
grouped = pd.Series(grouped).sort_values(ascending=False)
print((grouped * 100).round(1))
EXPORT["drivers"] = {k: round(v * 100, 1) for k, v in grouped.items()}
EXPORT["top_features"] = {k: round(float(v) * 100, 1) for k, v in imp.head(10).items()}

# %%
# Who sits in the top-risk group? -> which offer fits them
te = df.iloc[idx_te].copy(); te["p"] = p_te
top = te[te.p >= np.quantile(p_te, 0.8)]
prof = pd.DataFrame({
    "Top 20% risk": [top.eqpdays.gt(365).mean(), top.months.between(11, 12).mean(), top.change_mou.lt(-50).mean(),
                     top.churn.mean()],
    "All customers": [te.eqpdays.gt(365).mean(), te.months.between(11, 12).mean(), te.change_mou.lt(-50).mean(),
                      te.churn.mean()]},
    index=["Handset > 12 months", "In renewal window (11-12 mo)", "Usage fell > 50 min", "Actual churn rate"])
print((prof * 100).round(1))
EXPORT["profile_top20"] = {k: [round(float(a) * 100, 1), round(float(b) * 100, 1)] for k, (a, b) in prof.iterrows()}

# %% [markdown]
# ## 7. Business impact simulation
#
# **Programme ("Renewal Radar")**: every month, score all customers; rank by *expected monthly revenue at risk*
# (`P(churn) × monthly bill`); contact the top of the list with an offer that matches the driver
# (handset upgrade credit if the phone is > 12 months old, otherwise a loyalty credit at renewal).
#
# **Base-rate correction.** The file has 49.6% churners; reality is ~1–2% per month. We therefore
# 1. re-calibrate probabilities to a realistic monthly churn rate `PI` (prior correction), and
# 2. re-weight hold-out customers so that churners count with weight `PI / 0.496` and stayers with `(1-PI) / 0.504`,
#    scaled to a book of 100,000 customers. Ranking quality (TPR/FPR) is unchanged by the 50/50 sampling,
#    so this gives realistic numbers of churners reached.
#
# **Assumptions (stated, then stress-tested):**
#
# | Parameter | Base case | Source / rationale |
# |---|---|---|
# | Customer book | 100,000 | size of the file |
# | Real monthly churn `PI` | 1.5% | US postpaid 0.9–1.1% for the big three (AT&T, Verizon Q3 2025); a smaller operator is higher |
# | Save rate (contacted churners who stay) | 25% | assumption; tested 10–40% |
# | Offer cost (paid only if accepted) | $100 credit tied to a 24-month renewal | assumption |
# | Stayers who also take the offer (dead-weight) | 10% of contacted stayers | assumption; "retention futility" risk (Ascarza 2018) |
# | Contact cost | $3 per customer (SMS/app + call-centre time) | assumption |
# | Value of a save | 24 months × customer's own monthly revenue | length of the renewed contract |

# %%
BOOK, PI, SAVE, OFFER, DEAD, CONTACT, H = 100_000, 0.015, 0.25, 100.0, 0.10, 3.0, 24
p_s = y_tr.mean()

def simulate(score, pi=PI, save=SAVE, offer=OFFER, dead=DEAD, contact=CONTACT, horizon=H, depth=None):
    """Return a DataFrame of monthly results by targeting depth (share of book contacted)."""
    rev = te.rev_Mean.fillna(te.rev_Mean.median()).clip(lower=0).values
    w = np.where(y_te == 1, pi / y_te.mean(), (1 - pi) / (1 - y_te.mean())) * BOOK / len(y_te)
    order = np.argsort(-score)
    w_o, y_o, r_o = w[order], y_te[order], rev[order]
    cum_n = np.cumsum(w_o)
    cum_ch = np.cumsum(w_o * y_o); cum_st = np.cumsum(w_o * (1 - y_o))
    cum_val = np.cumsum(w_o * y_o * r_o) * save * horizon
    saved = cum_ch * save
    cost = cum_n * contact + (saved + cum_st * dead) * offer
    out = pd.DataFrame({"contacted": cum_n, "churners_reached": cum_ch, "saved": saved,
                        "revenue_kept": cum_val, "cost": cost, "net": cum_val - cost})
    out["depth"] = out.contacted / BOOK
    return out

def p_adjust(p, pi=PI):
    odds = p / (1 - p) * (pi / (1 - pi)) / (p_s / (1 - p_s))
    return odds / (1 + odds)

rev_te = te.rev_Mean.fillna(te.rev_Mean.median()).clip(lower=0).values
score_value = p_adjust(p_te) * rev_te                # expected revenue at risk (our proposal)
score_risk = p_te                                     # classic "highest risk first"
rng = np.random.default_rng(SEED); score_rand = rng.random(len(p_te))   # no model

sims = {"Value-ranked (proposal)": simulate(score_value), "Risk-ranked": simulate(score_risk),
        "Random list (no model)": simulate(score_rand)}
best_row = sims["Value-ranked (proposal)"].loc[sims["Value-ranked (proposal)"].net.idxmax()]
print("Optimal depth (value-ranked):\n", best_row.round(3))

def at_depth(sim, d):
    return sim.iloc[(sim.depth - d).abs().argmin()]
DEPTH = float(np.round(best_row.depth, 3))
cmp = pd.DataFrame({k: at_depth(v, DEPTH) for k, v in sims.items()}).T
print(f"\nComparison at the same contact depth ({DEPTH:.1%} of book):\n", cmp.round(0))
EXPORT["impact"] = {k: {c: round(float(v), 1) for c, v in r.items()} for k, r in cmp.iterrows()}
EXPORT["depth"] = DEPTH
EXPORT["base_churners_month"] = BOOK * PI

fig, ax = plt.subplots(figsize=(7, 3.8))
for (k, v), col in zip(sims.items(), [CORAL, NAVY, GREY]):
    v2 = v[v.depth <= 0.30]; ax.plot(v2.depth * 100, v2.net / 1000, color=col, lw=2, label=k)
ax.axhline(0, color="black", lw=0.8); ax.axvline(DEPTH * 100, color=CORAL, ls=":", lw=1)
ax.set_xlabel("% of customers contacted per month"); ax.set_ylabel("Net monthly impact ($K)")
ax.set_title("Who you contact matters: value-ranked list vs. alternatives"); ax.legend(fontsize=8)
plt.tight_layout(); plt.savefig(OUT_DIR / "impact_curve.png", dpi=200); plt.show()
curve = sims["Value-ranked (proposal)"]
EXPORT["curve"] = {name: [round(float(at_depth(s, d).net) / 1000, 1) for d in np.arange(0.01, 0.31, 0.01)]
                   for name, s in sims.items()}
EXPORT["curve_x"] = [int(round(d * 100)) for d in np.arange(0.01, 0.31, 0.01)]

# %%
# Sensitivity: save rate and real churn rate; break-even save rate
def best_net(**kw):
    s = simulate(p_adjust(p_te, kw.get("pi", PI)) * rev_te, **kw); r = s.loc[s.net.idxmax()]
    return r.net, r.depth

sens_save = {f"{int(s*100)}%": best_net(save=s)[0] * 12 / 1e6 for s in [0.10, 0.15, 0.25, 0.35]}
sens_pi = {f"{pi*100:.1f}%": best_net(pi=pi)[0] * 12 / 1e6 for pi in [0.010, 0.015, 0.020]}
print("Annual net ($M) by save rate:", {k: round(v, 2) for k, v in sens_save.items()})
print("Annual net ($M) by real monthly churn:", {k: round(v, 2) for k, v in sens_pi.items()})
# break-even save rate at the base-case depth
base_sim = lambda s: at_depth(simulate(score_value, save=s), DEPTH).net
lo, hi = 0.0, 1.0
for _ in range(40):
    mid = (lo + hi) / 2
    lo, hi = (mid, hi) if base_sim(mid) < 0 else (lo, mid)
print(f"Break-even save rate at {DEPTH:.1%} depth: {hi:.1%}")
EXPORT["sens_save"] = {k: round(v, 2) for k, v in sens_save.items()}
EXPORT["sens_pi"] = {k: round(v, 2) for k, v in sens_pi.items()}
EXPORT["breakeven_save"] = round(hi * 100, 1)
EXPORT["annual"] = {c: round(float(best_row[c]) * 12, 0) for c in ["contacted", "churners_reached", "saved",
                                                                    "revenue_kept", "cost", "net"]}
EXPORT["assumptions"] = dict(BOOK=BOOK, PI=PI, SAVE=SAVE, OFFER=OFFER, DEAD=DEAD, CONTACT=CONTACT, H=H)

# churn reduction implied
EXPORT["churn_after"] = round(PI * 100 * (1 - best_row.saved / (BOOK * PI)), 2)
print("Monthly churn: {:.2f}% -> {:.2f}%".format(PI * 100, EXPORT["churn_after"]))

# %% [markdown]
# ## 8. Export numbers for the slide deck

# %%
with open(OUT_DIR / "deck_numbers.json", "w") as f:
    json.dump(EXPORT, f, indent=1, default=float)
print(json.dumps({k: EXPORT[k] for k in ["lgb_test", "lift_top", "depth", "annual", "breakeven_save", "churn_after"]},
                 indent=1, default=float))
