<div align="center">

# 📡 Renewal Radar

### Catching telecom customers *before* their contract ends

**Churn prediction · Value-based retention targeting · Business impact simulation**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![LightGBM](https://img.shields.io/badge/Model-LightGBM-2C9F45)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-F7931E?logo=scikitlearn&logoColor=white)
![ROC-AUC](https://img.shields.io/badge/Test%20ROC--AUC-0.703-14213D)
![Course](https://img.shields.io/badge/GCI%20World-2026-E4572E)

*Final Assignment — GCI World 2026 September (Matsuo-Iwasawa Lab, The University of Tokyo)*

<img src="docs/cover.png" alt="Renewal Radar title slide" width="760">

</div>

---

## 📌 Overview

**Renewal Radar** is a proof-of-concept retention programme for **Company A**, a US mobile carrier.
It uses 100,000 customer records to answer three business questions:

1. **When and why do customers leave?** Exploratory analysis of tenure, handset age, usage, price and customer-care behaviour.
2. **Who will leave next month?** A LightGBM churn model, benchmarked against four alternatives.
3. **Who is worth saving, and is it profitable?** A value-ranked targeting rule and a cost/benefit simulation corrected to a realistic churn rate.

> **Headline:** ranking customers by *revenue at risk* (churn probability × monthly bill) and contacting the top ~5% each month yields an estimated **≈ $0.73M net per year per 100,000 subscribers**, about **3× more** than targeting by churn risk alone. A random contact list loses money.

📄 **Slide deck:** [`slides/Renewal_Radar_Proposal.pdf`](slides/Renewal_Radar_Proposal.pdf) (15 slides)
📓 **Notebook:** [`notebooks/renewal_radar_analysis.ipynb`](notebooks/renewal_radar_analysis.ipynb) (reproduces every number and chart)

---

## 🔍 Key findings

| Insight | Evidence |
|---|---|
| **Churn spikes at the 12-month contract renewal** | Customers in months 11–12 churn **63.7%** vs **33.5%** in months 7–10 |
| **Ageing handsets push customers out** | Handset > 12 months old: **54.8%** churn vs **45.2%** for newer handsets |
| **Falling usage is an early warning** | Minutes fell > 200: **55.0%** churn vs **46.4%** when usage rose |
| **Two distinct risk groups** | Renewal-window and old-handset customers barely overlap (only 826 in both), so each gets its own offer |

<p align="center">
  <img src="reports/figures/eda_tenure.png" alt="Churn rate by tenure" width="58%">
  <img src="reports/figures/eda_handset.png" alt="Churn rate by handset age" width="40%">
</p>

> ⚠️ **Base-rate note:** the dataset is a *balanced study sample* (49.6% churn). Real US carriers lose roughly 1% of postpaid customers per month. Models are therefore compared on ranking quality (ROC-AUC), and all financial estimates are re-scaled to a **1.5% monthly churn rate** using prior correction (Saerens et al., 2002).

---

## 🤖 Modelling

**Target:** churn 31–60 days after the observation date (`churn = 1`).
**Validation:** stratified 80/20 train/test split + 5-fold cross-validation on the training set (`SEED = 42`).
**Metric:** ROC-AUC (ranking quality, unaffected by the artificial 50/50 churn rate) + top-decile lift.

| Model | CV ROC-AUC (mean ± sd) | Test ROC-AUC | Test accuracy |
|---|---:|---:|---:|
| Always "stay" (baseline) | 0.500 ± 0.000 | 0.500 | 50.4% |
| Logistic regression | 0.659 ± 0.002 | 0.662 | 61.6% |
| Decision tree | 0.653 ± 0.005 | 0.654 | 60.8% |
| Random forest | 0.686 ± 0.004 | 0.686 | 63.1% |
| **LightGBM (tuned)** ✅ | **0.704 ± 0.004** | **0.703** | **64.3%** |

**Selected model:** LightGBM (`num_leaves=63`, `learning_rate=0.03`, `min_child_samples=100`, 416 trees via early stopping).
The highest-risk decile churns **81.0%** vs **17.9%** in the lowest decile (top-decile lift **1.63×**).

<p align="center">
  <img src="reports/figures/roc.png" alt="ROC curves" width="42%">
</p>

**Feature engineering highlights** (13 business-driven features on top of 97 raw columns):
`renewal_window` (months 11–12), `months_to_anniv`, `handset_years`, `handset_old`, `handset_vs_tenure`, `usage_trend_pct`, `rev_trend_pct`, `overage_share`, `drop_rate`, `rev_per_min`, `recent_vs_life_mou`, `credit_class`, `any_care_call`.

**Top driver groups (share of LightGBM gain):** usage & spend level 22%, usage trend 19%, handset age & quality 15%, contract timing 6%.

**Fairness:** the `ethnic` column is excluded from the model.

---

## 💰 Business impact

Monthly simulation on a 100,000-subscriber book (assumptions: 1.5% monthly churn, 25% save rate, $100 offer, $3 contact cost, 24-month revenue horizon):

| Targeting strategy (≈5.3% of book contacted) | Net value / month |
|---|---:|
| **Value-ranked — Renewal Radar** ✅ | **+$60.6K** |
| Risk-ranked (churn probability only) | +$18.3K |
| Random list (no model) | −$42.9K |

<p align="center">
  <img src="reports/figures/impact_curve.png" alt="Net value by contact depth" width="70%">
</p>

| Sensitivity | Annual net value |
|---|---|
| Save rate 10% / 15% / 25% / 35% | $0.09M / $0.22M / $0.73M / $1.60M |
| Monthly churn 1.0% / 1.5% / 2.0% | $0.29M / $0.73M / $1.45M |
| **Break-even save rate** | **13.1%** |

**Recommendation:** run a 3-month A/B pilot (treatment vs hold-out control) to measure the real save rate before scaling.

---

## 🗂️ Repository structure

```
Renewal-Radar-Churn-Prediction_GCI-World-2026/
├── data/
│   └── README.md                     # where to put Client.csv and Record.csv (not committed)
├── docs/
│   └── cover.png                     # title-slide preview
├── notebooks/
│   └── renewal_radar_analysis.ipynb  # full analysis, executed with outputs
├── reports/
│   └── figures/                      # charts + deck_numbers.json exported by the notebook
├── slides/
│   └── Renewal_Radar_Proposal.pdf    # 15-slide business proposal
├── src/
│   └── renewal_radar_analysis.py     # same analysis as a plain Python script (# %% cells)
├── REFERENCES.md
├── requirements.txt
└── README.md
```

---

## ▶️ How to reproduce

```bash
git clone https://github.com/KingKarim5/Renewal-Radar-Churn-Prediction_GCI-World-2026.git
cd Renewal-Radar-Churn-Prediction_GCI-World-2026
pip install -r requirements.txt
```

1. Put `Client.csv` and `Record.csv` (Company A dataset, GCI World course materials) into [`data/`](data/README.md).
2. Open and run the notebook interactively:
   ```bash
   jupyter notebook notebooks/renewal_radar_analysis.ipynb
   ```
   or execute it end to end from the command line (≈ 5–10 minutes on a laptop):
   ```bash
   jupyter nbconvert --to notebook --execute --inplace notebooks/renewal_radar_analysis.ipynb
   ```
3. Charts and `deck_numbers.json` are written to `reports/figures/`. The random seed is fixed, so the numbers match the slides.

`src/renewal_radar_analysis.py` holds the same code as the notebook in `# %%` cell format, convenient for diffs and for running cell by cell in VS Code or PyCharm.

**Google Colab:** upload the notebook, place the two CSV files anywhere in your Google Drive, and run all cells. The notebook mounts Drive and finds the files automatically.

---

## 🧰 Tech stack

`Python 3.12` · `pandas` · `NumPy` · `scikit-learn` · `LightGBM` · `matplotlib` · `seaborn` · `Jupyter`

---

## 📚 References

Full list in [`REFERENCES.md`](REFERENCES.md). Key sources: AT&T and Verizon 3Q 2025 earnings (industry churn ≈ 0.9%/month), CTIA 2026 Annual Survey, Neslin et al. (2006), Verbeke et al. (2012), Ascarza (2018), Saerens et al. (2002), Ke et al. (2017, LightGBM).

## 🤝 Acknowledgements & AI disclosure

- Dataset and assignment framework: **GCI World 2026 September**, Matsuo-Iwasawa Lab, The University of Tokyo. The dataset is course material and is **not redistributed** in this repository.
- Generative AI (**Claude**, Anthropic) was used for market research, data analysis, modelling, the business proposal, slides and references, as declared in the submission.

## 👤 Author

**Khondkar Nahiyan Karim** · GitHub [@KingKarim5](https://github.com/KingKarim5)
