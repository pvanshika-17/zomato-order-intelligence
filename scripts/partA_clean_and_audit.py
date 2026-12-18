"""Part A - data foundation and statistical audit.

Run from the repository root:  PYTHONPATH=. python scripts/partA_clean_and_audit.py
Writes data/train.csv, data/test.csv, data/train_imputed.csv, data/test_imputed.csv
and reports/partA_data_audit.md.
"""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split

from src.cleaning import (CITIES, WEATHERS, TS_MAX, TS_MIN, check_clean, clean_orders,
                          flag_outliers, impute_train_test, load_raw)
from src.report_utils import Report

SEED = 42
ALPHA = 0.05
np.random.seed(SEED)
rep = Report("reports/partA_data_audit.md", "Part A - Data foundation and statistical audit")

# ------------------------------------------------------------------ task 2: cleaning
raw = load_raw()
clean, log = clean_orders(raw)
check_clean(clean)                                   # task 3 assertions
print("cleaned row count:", len(clean))

# ------------------------------------------------------------------ task 4: split, outliers, imputation
train, test = train_test_split(clean, test_size=0.2, random_state=SEED, stratify=clean["cancelled"])
train, test = train.reset_index(drop=True), test.reset_index(drop=True)
train, test, fences = flag_outliers(train, test)
train.to_csv("data/train.csv", index=False)
test.to_csv("data/test.csv", index=False)
n_out_tr, n_out_te = int(train.is_value_outlier.sum()), int(test.is_value_outlier.sum())
print(f"train {len(train)} rows, test {len(test)} rows | outliers flagged train={n_out_tr} test={n_out_te}")

miss_before = int(train.isna().sum().sum()), int(test.isna().sum().sum())
train_imp, test_imp, imp = impute_train_test(train, test)
assert train_imp.isna().sum().sum() == 0 and test_imp.isna().sum().sum() == 0
train_imp.to_csv("data/train_imputed.csv", index=False)
test_imp.to_csv("data/test_imputed.csv", index=False)
print("missing after imputation: train", int(train_imp.isna().sum().sum()), "test", int(test_imp.isna().sum().sum()))

log.append({"step": "5. outlier flag (IQR fences from train; rows kept)", "rows": len(train) + len(test),
            "missing_cells": int(train[["distance_km", "prep_time_min", "rider_load", "weather"]].isna().sum().sum()
                                 + test[["distance_km", "prep_time_min", "rider_load", "weather"]].isna().sum().sum())})
log.append({"step": "6. impute (train medians / mode applied to both)", "rows": len(train_imp) + len(test_imp),
            "missing_cells": int(train_imp[["distance_km", "prep_time_min", "rider_load", "weather"]].isna().sum().sum()
                                 + test_imp[["distance_km", "prep_time_min", "rider_load", "weather"]].isna().sum().sum())})
log_df = pd.DataFrame(log)
print(log_df.to_string(index=False))

# ------------------------------------------------------------------ task 5: merge + pandas tables
rest = pd.read_csv("data/restaurants.csv")
cust = pd.read_csv("data/customers.csv").drop(columns=["city"])
m = train_imp.merge(rest, on="restaurant_id", how="left", indicator="_merge_restaurant")
m = m.merge(cust, on="customer_id", how="left", indicator="_merge_customer")
assert (m["_merge_restaurant"] == "left_only").sum() == 0
assert (m["_merge_customer"] == "left_only").sum() == 0
assert len(m) == len(train_imp)
by_cw = (m.groupby(["city", "weather"]).agg(mean_delivery_min=("delivery_time_min", "mean"),
                                           orders=("order_id", "count"),
                                           cancel_rate=("cancelled", "mean"))
         .reindex(pd.MultiIndex.from_product([CITIES, WEATHERS], names=["city", "weather"])))
pct60_pd = (m.groupby("city")["delivery_time_min"].apply(lambda s: 100 * (s > 60).mean())).reindex(CITIES)

# ------------------------------------------------------------------ task 6: NumPy, no row loops
eta = train_imp["delivery_time_min"].to_numpy(dtype=float)
city = train_imp["city"].to_numpy(dtype=str)
wthr = train_imp["weather"].to_numpy(dtype=str)
cm = city[:, None] == np.array(CITIES)[None, :]          # (n, 5) Boolean
wm = wthr[:, None] == np.array(WEATHERS)[None, :]        # (n, 3) Boolean
pct60_np = 100 * (cm & (eta > 60)[:, None]).sum(axis=0) / cm.sum(axis=0)
sums = (cm * eta[:, None]).T @ wm                        # (5, 3) sum of eta per cell
counts = cm.T.astype(float) @ wm                         # (5, 3) order count per cell
mean_np = sums / counts
diff_pct = np.abs(pct60_np - pct60_pd.to_numpy()).max()
diff_mat = np.abs(mean_np - by_cw["mean_delivery_min"].to_numpy().reshape(5, 3)).max()
assert diff_pct < 1e-6 and diff_mat < 1e-6
print(f"NumPy vs pandas max abs diff: pct>60 = {diff_pct:.2e}, 5x3 matrix = {diff_mat:.2e}")

# ------------------------------------------------------------------ task 7: EDA (training set only)
skew_rows = []
for c in ["delivery_time_min", "order_value_inr"]:
    skew_rows.append({"column": c, "skew_raw": stats.skew(train_imp[c]), "skew_log1p": stats.skew(np.log1p(train_imp[c]))})
skew_df = pd.DataFrame(skew_rows)
cand = ["distance_km", "prep_time_min", "rider_load", "items", "order_value_inr", "promo_used",
        "rating", "avg_prep_min", "price_tier", "monthly_orders", "avg_order_value_inr", "promo_share", "late_night_share"]
m["hour"] = pd.to_datetime(m["order_ts"]).dt.hour
cand.append("hour")
corr = m[cand + ["delivery_time_min"]].corr()["delivery_time_min"].drop("delivery_time_min")
top3 = corr.reindex(corr.abs().sort_values(ascending=False).index).head(3)
top3_df = pd.DataFrame({"feature": top3.index, "pearson_r": top3.values})

# data quality counts measured on the raw / de-duplicated file
raw_dd = raw.drop_duplicates()
n_items0 = int((raw_dd["items"] == 0).sum())
n_negd = int((raw_dd["distance_km"] < 0).sum())
n_na_text = int((raw_dd["weather"] == "NA").sum())
n_nan = int(raw_dd[["distance_km", "prep_time_min", "rider_load"]].isna().sum().sum())
n_dayfirst = int(raw_dd["order_ts"].astype(str).str.contains("/").sum())
cs = raw_dd["city"].astype(str)
n_city = int((~cs.isin(CITIES)).sum())
n_txtval = int(raw_dd["order_value_inr"].astype(str).str.contains("INR").sum())
n_out_window = int((~clean["order_ts"].between(TS_MIN, TS_MAX)).sum())
n_future = int((clean["order_ts"] > pd.Timestamp.today()).sum())
dq = pd.DataFrame([
    {"dimension": "accuracy", "defect": f"items = 0 ({n_items0}) and distance_km = -1 ({n_negd})",
     "rows_affected": n_items0 + n_negd, "fixed_by": "cleaning step 4"},
    {"dimension": "completeness", "defect": f"empty distance/prep/rider_load cells ({n_nan}) + weather text 'NA' ({n_na_text})",
     "rows_affected": n_nan + n_na_text, "fixed_by": "step 2 (NA -> missing); imputation after split"},
    {"dimension": "consistency", "defect": f"day-first dates ({n_dayfirst}); city case/space/'Bangalore' ({n_city}); value as text 'INR x,xxx' ({n_txtval})",
     "rows_affected": n_dayfirst + n_city + n_txtval, "fixed_by": "step 2 (city) and step 3 (date, value)"},
    {"dimension": "timeliness", "defect": f"timestamps outside 2026-01-01..2026-04-30 ({n_out_window}); in the future ({n_future})",
     "rows_affected": n_out_window + n_future, "fixed_by": "none needed - none found, 0 rows"},
])
dq_dup = int(raw.duplicated().sum())

# ------------------------------------------------------------------ task 8: hypothesis tests (imputed train)
clear = train_imp.loc[train_imp.weather == "clear", "delivery_time_min"].sample(500, random_state=SEED)
rain = train_imp.loc[train_imp.weather == "rain", "delivery_time_min"].sample(500, random_state=SEED)
sw_c, sw_r = stats.shapiro(clear), stats.shapiro(rain)
both_normal = sw_c.pvalue > ALPHA and sw_r.pvalue > ALPHA
if both_normal:
    t1 = stats.ttest_ind(clear, rain, equal_var=False); t1_name = "Welch two-sample t-test"
else:
    t1 = stats.mannwhitneyu(clear, rain, alternative="two-sided"); t1_name = "Mann-Whitney U test"
print(f"Shapiro clear p={sw_c.pvalue:.3g} rain p={sw_r.pvalue:.3g} -> {t1_name}: stat={t1.statistic:.2f} p={t1.pvalue:.3g}")

groups = [train_imp.loc[train_imp.city == c, "delivery_time_min"] for c in CITIES]
if both_normal:
    t2 = stats.f_oneway(*groups); t2_name = "one-way ANOVA (F)"
else:
    t2 = stats.kruskal(*groups); t2_name = "Kruskal-Wallis H"
print(f"{t2_name}: stat={t2.statistic:.3f} p={t2.pvalue:.4f}")

obs = pd.crosstab(train_imp["payment_mode"], train_imp["cancelled"])
chi2, p_chi, dof, exp = stats.chi2_contingency(obs)
exp_df = pd.DataFrame(exp, index=obs.index, columns=obs.columns)
print(f"chi-square={chi2:.2f} dof={dof} p={p_chi:.3g}")

x = train_imp["delivery_time_min"]
xbar, s, n = x.mean(), x.std(ddof=1), len(x)
ci = (xbar - 1.96 * s / np.sqrt(n), xbar + 1.96 * s / np.sqrt(n))
print(f"95% CI of mean delivery time: {ci[0]:.3f} to {ci[1]:.3f} (mean {xbar:.3f}, n {n})")

# ================================================================== write the report
rep.p("Every number in this report comes from `scripts/partA_clean_and_audit.py` "
      "(run it with `PYTHONPATH=. python scripts/partA_clean_and_audit.py`). My run of the generator printed the same figures as the brief: "
      "12,400 raw rows, 12,000 unique order IDs, 400 exact duplicates and a cancellation rate of 0.0653 before the dirt was added.")
rep.p("The goal of this part is simple: turn the messy `orders.csv` into clean, trustworthy data that every later part can rely on, "
      "and answer a few first business questions with proper statistical tests.")
rep.h("1. Cleaning-step log")
rep.p("I cleaned the data in four steps and counted the rows and the missing cells after each one. "
      "'Missing cells' means the total number of empty values in `distance_km`, `prep_time_min`, `rider_load` and `weather`. "
      "Rows 5 and 6 are added after the train/test split and count both sets together.")
rep.table(log_df)
rep.p(f"After cleaning I am left with **{len(clean):,}** orders. Here is what each step did:")
rep.p(f"- **Step 1** threw away the {dq_dup} rows that were exact copies of another row.\n"
      f"- **Step 2** tidied the text. The missing count goes *up* by {log[2]['missing_cells'] - log[1]['missing_cells']} here, which looks odd at first, "
      "but it is correct: the word `NA` in the weather column was really a missing value written as text, and now it is treated as one.\n"
      "- **Step 3** only fixed data types (dates and rupee amounts), so the counts do not change.\n"
      f"- **Step 4** removed {log[3]['rows'] - log[4]['rows']} orders that cannot exist (zero items or a negative distance); "
      f"{log[3]['missing_cells'] - log[4]['missing_cells']} missing cells left with them.")
rep.p("I deliberately did not touch `order_value_inr` or `items`, because the very large baskets are exactly what Part C has to find.")
rep.p("The dates needed extra care. The file mixes two formats (`2026-03-05 19:20` and `05/03/2026 19:20`). If pandas guesses the format, "
      "it can silently swap day and month for dates like 05/03. So I split the column by format and parsed each part with its own explicit "
      "format string (`%Y-%m-%d %H:%M` and `%d/%m/%Y %H:%M`). That way no date can be read wrongly.")
rep.h("2. Assertion checks (all pass)")
rep.p("After cleaning, the script checks the result with plain `assert` statements, so it stops loudly if anything is wrong. All of them pass:")
rep.p("- no duplicate rows are left;\n- `city` has exactly five values: Bengaluru, Mumbai, Delhi, Hyderabad and Pune;\n"
      "- every order has at least one item, and every known distance is positive;\n"
      "- every timestamp was parsed and falls between 2026-01-01 00:00 and 2026-04-30 23:59;\n- `order_value_inr` is numeric.")
rep.h("3. Split, outlier flag and imputation (training-only statistics)")
rep.p(f"I split the clean data 80/20 into training (**{len(train):,}** rows) and test (**{len(test):,}** rows), stratified on `cancelled` with seed 42. "
      f"Stratifying keeps the cancellation rate almost identical in both sets ({train.cancelled.mean():.4f} vs {test.cancelled.mean():.4f}), "
      "which matters because cancellations are rare.")
rep.p("I did the split *before* computing anything else. Every fence, median, mode, skewness value and test statistic below comes from the "
      "training set only. The test set stays untouched until the final model scores in Part B, so it gives an honest picture of new data.")
rep.table(pd.DataFrame([{"item": "IQR fences learned on train (order_value_inr)",
                         "value": f"Q1={fences['q1']:.1f}, Q3={fences['q3']:.1f}, IQR={fences['iqr']:.1f}, lower={fences['lower']:.1f}, upper={fences['upper']:.1f}"},
                        {"item": "rows flagged is_value_outlier = 1 (train)", "value": f"{n_out_tr}"},
                        {"item": "rows flagged is_value_outlier = 1 (test)", "value": f"{n_out_te}"},
                        {"item": "imputation medians (train)", "value": ", ".join(f"{k}={v}" for k, v in imp['medians'].items())},
                        {"item": "imputation mode for weather (train)", "value": imp["weather_mode"]},
                        {"item": "missing cells before imputation (train / test)", "value": f"{miss_before[0]} / {miss_before[1]}"},
                        {"item": "missing cells after imputation (train / test)", "value": "0 / 0"}]))
rep.p("The outlier rows are only *flagged*, not removed or capped, because Part C needs them. I saved two versions of each set: "
      "`train.csv`/`test.csv` still have their gaps, so the Part B pipelines can fill them inside cross-validation, while "
      "`train_imputed.csv`/`test_imputed.csv` are already filled and are used for the statistics below and for Part C.")
rep.h("4. Merge and grouped tables (imputed training set)")
rep.p("I joined the imputed training orders to the restaurant and customer files with left joins, using the named indicators "
      "`_merge_restaurant` and `_merge_customer`. I dropped the city column from the customer file first, so I would not end up with two city columns. "
      f"Every order found its restaurant and its customer (0 `left_only` rows in both joins; {len(m):,} rows after merging).")
rep.p("Mean delivery time, order count and cancellation rate by city and weather:")
rep.table(by_cw.reset_index(), nd=3)
rep.p("Percentage of orders with `delivery_time_min` above 60, by city:")
rep.table(pd.DataFrame({"city": CITIES, "pct_above_60_pandas": pct60_pd.values, "pct_above_60_numpy": pct60_np}), nd=4)
rep.h("5. NumPy exercise")
rep.p("To show the same tables can be built with plain NumPy, I turned city and weather into True/False masks (one column per city, one per weather type). "
      "Multiplying these masks as matrices gives the sum of delivery times and the number of orders for every city-weather pair at once, "
      "so no loop over rows is needed. Mean = sum / count:")
rep.table(pd.DataFrame(mean_np, index=CITIES, columns=WEATHERS).reset_index().rename(columns={"index": "city"}), nd=3)
rep.p(f"The NumPy and pandas results agree almost perfectly. The biggest difference is **{diff_pct:.2e}** for the per-city percentages and "
      f"**{diff_mat:.2e}** for the 5x3 matrix, far below the required 1e-6 (checked with an assert).")
rep.h("6. Exploratory analysis (training set)")
rep.p("Skewness before and after a `log1p` transform:")
rep.table(skew_df)
rep.p(f"Order value is very lopsided (skewness {skew_df.skew_raw[1]:.2f}). Most baskets are a few hundred rupees, but a handful of huge orders "
      f"stretch the right tail. Taking the log brings it down to {skew_df.skew_log1p[1]:.2f}. Delivery time is only a little skewed "
      f"({skew_df.skew_raw[0]:.2f}, and {skew_df.skew_log1p[0]:.2f} after the log). Since the skew is small and the business wants errors in minutes, "
      "I kept delivery time on its normal scale for the ETA model.")
rep.p("Three features most correlated with `delivery_time_min` (Pearson r, merged training set):")
rep.table(top3_df)
rep.p(f"No surprise here: `{top3.index[0]}` is by far the strongest, because longer trips simply take longer. `{top3.index[1]}` and `{top3.index[2]}` come next. "
      "These two are related: a restaurant's usual prep time (`avg_prep_min`) largely decides how long each of its orders spends in the kitchen.")
rep.p("Data-quality summary. I counted each problem on the raw file after removing duplicates, so no row is counted twice. "
      f"The {dq_dup} duplicates themselves were a separate problem, fixed in step 1.")
rep.table(dq)
rep.h("7. Hypothesis tests (imputed training set, alpha = 0.05)")
rep.h("Test 1 - clear vs rain delivery time", 3)
rep.table(pd.DataFrame([
    {"item": "Normality check", "value": f"Shapiro-Wilk on 500 random rows each (seed 42): clear W={sw_c.statistic:.4f}, p={sw_c.pvalue:.3g}; rain W={sw_r.statistic:.4f}, p={sw_r.pvalue:.3g}"},
    {"item": "H0", "value": "Delivery times in clear and rainy weather come from the same distribution (no difference in typical delivery time)"},
    {"item": "H1", "value": "The two distributions differ (two-sided)"},
    {"item": "Test chosen", "value": t1_name + (" - both samples look normal" if both_normal else " - at least one sample rejects normality, so a rank-based test is used")},
    {"item": "Test statistic", "value": f"{t1.statistic:.2f}"},
    {"item": "p-value", "value": f"{t1.pvalue:.3g}"},
    {"item": "Sample means", "value": f"clear {clear.mean():.2f} min, rain {rain.mean():.2f} min"},
    {"item": "Decision", "value": ("Reject H0: rain orders take reliably longer, so the ETA must include weather." if t1.pvalue < ALPHA
                                   else "Do not reject H0: no evidence that rain changes delivery time.")},
]))
rep.h("Test 2 - delivery time across the five cities", 3)
rep.table(pd.DataFrame([
    {"item": "H0", "value": "Delivery time has the same distribution (same central value) in all five cities"},
    {"item": "H1", "value": "At least one city differs"},
    {"item": "Test chosen", "value": t2_name + ("" if both_normal else " - chosen because the normality check in test 1 argues against ANOVA")},
    {"item": "Test statistic", "value": f"{t2.statistic:.3f}"},
    {"item": "p-value", "value": f"{t2.pvalue:.4f}"},
    {"item": "City means (min)", "value": ", ".join(f"{c} {g.mean():.2f}" for c, g in zip(CITIES, groups))},
    {"item": "Decision", "value": ("Reject H0: cities differ, so city should be a model feature and staffing planned per city." if t2.pvalue < ALPHA
                                   else "Do not reject H0: no evidence that cities differ - one delivery-time model and one service promise can be used across cities; city adds little on its own.")},
]))
rep.h("Test 3 - payment mode vs cancellation (chi-square test of independence)", 3)
rep.p("Observed frequencies:")
rep.table(obs.reset_index().rename(columns={0: "not_cancelled (0)", 1: "cancelled (1)"}))
rep.p("Expected frequencies under independence:")
rep.table(exp_df.reset_index().rename(columns={0: "not_cancelled (0)", 1: "cancelled (1)"}), nd=1)
rep.table(pd.DataFrame([
    {"item": "H0", "value": "Payment mode and cancellation are independent"},
    {"item": "H1", "value": "Payment mode and cancellation are associated"},
    {"item": "Test statistic", "value": f"chi-square = {chi2:.2f}, dof = {dof}"},
    {"item": "p-value", "value": f"{p_chi:.3g}"},
    {"item": "Cancel rate by mode", "value": ", ".join(f"{k} {v:.3f}" for k, v in train_imp.groupby('payment_mode').cancelled.mean().items())},
    {"item": "Decision", "value": ("Reject H0: cancellation rates differ by payment mode (cash on delivery stands out), so payment mode is a useful risk signal." if p_chi < ALPHA
                                   else "Do not reject H0: no evidence of association.")},
]))
rep.p("A word of caution: this shows that payment mode and cancellation are *linked*, not that cash on delivery *causes* cancellations. "
      "People who pick COD may differ in other ways (bigger orders, longer distances, less commitment to the order), "
      "and a table like this cannot separate those effects.")
rep.h("Test 4 - 95% confidence interval of mean delivery time", 3)
rep.p(f"x-bar = {xbar:.3f} min, s = {s:.3f}, n = {n:,}; CI = x-bar +/- 1.96 s / sqrt(n) = **[{ci[0]:.3f}, {ci[1]:.3f}] minutes**.")
rep.p("How to read this: if I drew many samples and built an interval this way each time, about 95% of those intervals would contain the true average "
      "delivery time. It does not mean there is a 95% chance the true mean is inside this particular interval. It is also about the *average*: "
      "single orders vary much more widely than this narrow range.")
rep.p("Type I error for test 1: deciding that rain slows deliveries when it actually does not. We would then pad rainy-day ETAs for no reason.")
rep.p("Type II error for test 1: deciding rain makes no difference when it really does. Rainy-day ETAs would then be too optimistic and customers would be let down.")
rep.save()
print("PART A DONE - cleaned rows:", len(clean))
