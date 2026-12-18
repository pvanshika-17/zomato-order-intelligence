# Part A - Data foundation and statistical audit

Every number in this report comes from `scripts/partA_clean_and_audit.py` (run it with `PYTHONPATH=. python scripts/partA_clean_and_audit.py`). My run of the generator printed the same figures as the brief: 12,400 raw rows, 12,000 unique order IDs, 400 exact duplicates and a cancellation rate of 0.0653 before the dirt was added.

The goal of this part is simple: turn the messy `orders.csv` into clean, trustworthy data that every later part can rely on, and answer a few first business questions with proper statistical tests.


## 1. Cleaning-step log

I cleaned the data in four steps and counted the rows and the missing cells after each one. 'Missing cells' means the total number of empty values in `distance_km`, `prep_time_min`, `rider_load` and `weather`. Rows 5 and 6 are added after the train/test split and count both sets together.

| step | rows | missing_cells |
|---|---|---|
| 0. raw file | 12,400 | 1,245 |
| 1. remove exact duplicates | 12,000 | 1,200 |
| 2. standardise strings (city, NA weather) | 12,000 | 1,440 |
| 3. correct types (value, timestamp) | 12,000 | 1,440 |
| 4. remove impossible values (items=0, distance<0) | 11,960 | 1,437 |
| 5. outlier flag (IQR fences from train; rows kept) | 11,960 | 1,437 |
| 6. impute (train medians / mode applied to both) | 11,960 | 0 |

After cleaning I am left with **11,960** orders. Here is what each step did:

- **Step 1** threw away the 400 rows that were exact copies of another row.
- **Step 2** tidied the text. The missing count goes *up* by 240 here, which looks odd at first, but it is correct: the word `NA` in the weather column was really a missing value written as text, and now it is treated as one.
- **Step 3** only fixed data types (dates and rupee amounts), so the counts do not change.
- **Step 4** removed 40 orders that cannot exist (zero items or a negative distance); 3 missing cells left with them.

I deliberately did not touch `order_value_inr` or `items`, because the very large baskets are exactly what Part C has to find.

The dates needed extra care. The file mixes two formats (`2026-03-05 19:20` and `05/03/2026 19:20`). If pandas guesses the format, it can silently swap day and month for dates like 05/03. So I split the column by format and parsed each part with its own explicit format string (`%Y-%m-%d %H:%M` and `%d/%m/%Y %H:%M`). That way no date can be read wrongly.


## 2. Assertion checks (all pass)

After cleaning, the script checks the result with plain `assert` statements, so it stops loudly if anything is wrong. All of them pass:

- no duplicate rows are left;
- `city` has exactly five values: Bengaluru, Mumbai, Delhi, Hyderabad and Pune;
- every order has at least one item, and every known distance is positive;
- every timestamp was parsed and falls between 2026-01-01 00:00 and 2026-04-30 23:59;
- `order_value_inr` is numeric.


## 3. Split, outlier flag and imputation (training-only statistics)

I split the clean data 80/20 into training (**9,568** rows) and test (**2,392** rows), stratified on `cancelled` with seed 42. Stratifying keeps the cancellation rate almost identical in both sets (0.0654 vs 0.0656), which matters because cancellations are rare.

I did the split *before* computing anything else. Every fence, median, mode, skewness value and test statistic below comes from the training set only. The test set stays untouched until the final model scores in Part B, so it gives an honest picture of new data.

| item | value |
|---|---|
| IQR fences learned on train (order_value_inr) | Q1=404.0, Q3=1066.0, IQR=662.0, lower=-589.0, upper=2059.0 |
| rows flagged is_value_outlier = 1 (train) | 124 |
| rows flagged is_value_outlier = 1 (test) | 30 |
| imputation medians (train) | distance_km=3.56, prep_time_min=18.2, rider_load=2.0 |
| imputation mode for weather (train) | clear |
| missing cells before imputation (train / test) | 1148 / 289 |
| missing cells after imputation (train / test) | 0 / 0 |

The outlier rows are only *flagged*, not removed or capped, because Part C needs them. I saved two versions of each set: `train.csv`/`test.csv` still have their gaps, so the Part B pipelines can fill them inside cross-validation, while `train_imputed.csv`/`test_imputed.csv` are already filled and are used for the statistics below and for Part C.


## 4. Merge and grouped tables (imputed training set)

I joined the imputed training orders to the restaurant and customer files with left joins, using the named indicators `_merge_restaurant` and `_merge_customer`. I dropped the city column from the customer file first, so I would not end up with two city columns. Every order found its restaurant and its customer (0 `left_only` rows in both joins; 9,568 rows after merging).

Mean delivery time, order count and cancellation rate by city and weather:

| city | weather | mean_delivery_min | orders | cancel_rate |
|---|---|---|---|---|
| Bengaluru | clear | 51.683 | 1,332 | 0.059 |
| Bengaluru | rain | 57.988 | 420 | 0.052 |
| Bengaluru | heavy_rain | 65.616 | 140 | 0.164 |
| Mumbai | clear | 51.495 | 1,502 | 0.073 |
| Mumbai | rain | 58.150 | 431 | 0.074 |
| Mumbai | heavy_rain | 64.611 | 186 | 0.134 |
| Delhi | clear | 51.388 | 1,304 | 0.052 |
| Delhi | rain | 57.213 | 409 | 0.046 |
| Delhi | heavy_rain | 64.714 | 149 | 0.134 |
| Hyderabad | clear | 51.418 | 1,249 | 0.057 |
| Hyderabad | rain | 56.650 | 365 | 0.063 |
| Hyderabad | heavy_rain | 65.839 | 119 | 0.118 |
| Pune | clear | 51.621 | 1,372 | 0.051 |
| Pune | rain | 57.215 | 428 | 0.056 |
| Pune | heavy_rain | 67.694 | 162 | 0.160 |

Percentage of orders with `delivery_time_min` above 60, by city:

| city | pct_above_60_pandas | pct_above_60_numpy |
|---|---|---|
| Bengaluru | 30.2854 | 30.2854 |
| Mumbai | 30.1085 | 30.1085 |
| Delhi | 30.7197 | 30.7197 |
| Hyderabad | 29.1979 | 29.1979 |
| Pune | 30.0204 | 30.0204 |


## 5. NumPy exercise

To show the same tables can be built with plain NumPy, I turned city and weather into True/False masks (one column per city, one per weather type). Multiplying these masks as matrices gives the sum of delivery times and the number of orders for every city-weather pair at once, so no loop over rows is needed. Mean = sum / count:

| city | clear | rain | heavy_rain |
|---|---|---|---|
| Bengaluru | 51.683 | 57.988 | 65.616 |
| Mumbai | 51.495 | 58.150 | 64.611 |
| Delhi | 51.388 | 57.213 | 64.714 |
| Hyderabad | 51.418 | 56.650 | 65.839 |
| Pune | 51.621 | 57.215 | 67.694 |

The NumPy and pandas results agree almost perfectly. The biggest difference is **3.55e-15** for the per-city percentages and **2.84e-14** for the 5x3 matrix, far below the required 1e-6 (checked with an assert).


## 6. Exploratory analysis (training set)

Skewness before and after a `log1p` transform:

| column | skew_raw | skew_log1p |
|---|---|---|
| delivery_time_min | 0.7171 | -0.0730 |
| order_value_inr | 10.5761 | 0.6739 |

Order value is very lopsided (skewness 10.58). Most baskets are a few hundred rupees, but a handful of huge orders stretch the right tail. Taking the log brings it down to 0.67. Delivery time is only a little skewed (0.72, and -0.07 after the log). Since the skew is small and the business wants errors in minutes, I kept delivery time on its normal scale for the ETA model.

Three features most correlated with `delivery_time_min` (Pearson r, merged training set):

| feature | pearson_r |
|---|---|
| distance_km | 0.7820 |
| prep_time_min | 0.3703 |
| avg_prep_min | 0.3310 |

No surprise here: `distance_km` is by far the strongest, because longer trips simply take longer. `prep_time_min` and `avg_prep_min` come next. These two are related: a restaurant's usual prep time (`avg_prep_min`) largely decides how long each of its orders spends in the kitchen.

Data-quality summary. I counted each problem on the raw file after removing duplicates, so no row is counted twice. The 400 duplicates themselves were a separate problem, fixed in step 1.

| dimension | defect | rows_affected | fixed_by |
|---|---|---|---|
| accuracy | items = 0 (25) and distance_km = -1 (15) | 40 | cleaning step 4 |
| completeness | empty distance/prep/rider_load cells (1200) + weather text 'NA' (240) | 1,440 | step 2 (NA -> missing); imputation after split |
| consistency | day-first dates (2400); city case/space/'Bangalore' (1438); value as text 'INR x,xxx' (1200) | 5,038 | step 2 (city) and step 3 (date, value) |
| timeliness | timestamps outside 2026-01-01..2026-04-30 (0); in the future (0) | 0 | none needed - none found, 0 rows |


## 7. Hypothesis tests (imputed training set, alpha = 0.05)


### Test 1 - clear vs rain delivery time

| item | value |
|---|---|
| Normality check | Shapiro-Wilk on 500 random rows each (seed 42): clear W=0.9658, p=2.17e-09; rain W=0.9823, p=9.23e-06 |
| H0 | Delivery times in clear and rainy weather come from the same distribution (no difference in typical delivery time) |
| H1 | The two distributions differ (two-sided) |
| Test chosen | Mann-Whitney U test - at least one sample rejects normality, so a rank-based test is used |
| Test statistic | 89128.50 |
| p-value | 4e-15 |
| Sample means | clear 51.50 min, rain 58.28 min |
| Decision | Reject H0: rain orders take reliably longer, so the ETA must include weather. |


### Test 2 - delivery time across the five cities

| item | value |
|---|---|
| H0 | Delivery time has the same distribution (same central value) in all five cities |
| H1 | At least one city differs |
| Test chosen | Kruskal-Wallis H - chosen because the normality check in test 1 argues against ANOVA |
| Test statistic | 2.994 |
| p-value | 0.5589 |
| City means (min) | Bengaluru 54.11, Mumbai 54.00, Delhi 53.73, Hyderabad 53.51, Pune 54.17 |
| Decision | Do not reject H0: no evidence that cities differ - one delivery-time model and one service promise can be used across cities; city adds little on its own. |


### Test 3 - payment mode vs cancellation (chi-square test of independence)

Observed frequencies:

| payment_mode | not_cancelled (0) | cancelled (1) |
|---|---|---|
| card | 1,841 | 96 |
| cod | 1,574 | 247 |
| upi | 4,653 | 245 |
| wallet | 874 | 38 |

Expected frequencies under independence:

| payment_mode | not_cancelled (0) | cancelled (1) |
|---|---|---|
| card | 1,810.3 | 126.7 |
| cod | 1,701.9 | 119.1 |
| upi | 4,577.5 | 320.5 |
| wallet | 852.3 | 59.7 |

| item | value |
|---|---|
| H0 | Payment mode and cancellation are independent |
| H1 | Payment mode and cancellation are associated |
| Test statistic | chi-square = 182.22, dof = 3 |
| p-value | 2.92e-39 |
| Cancel rate by mode | card 0.050, cod 0.136, upi 0.050, wallet 0.042 |
| Decision | Reject H0: cancellation rates differ by payment mode (cash on delivery stands out), so payment mode is a useful risk signal. |

A word of caution: this shows that payment mode and cancellation are *linked*, not that cash on delivery *causes* cancellations. People who pick COD may differ in other ways (bigger orders, longer distances, less commitment to the order), and a table like this cannot separate those effects.


### Test 4 - 95% confidence interval of mean delivery time

x-bar = 53.917 min, s = 14.557, n = 9,568; CI = x-bar +/- 1.96 s / sqrt(n) = **[53.625, 54.208] minutes**.

How to read this: if I drew many samples and built an interval this way each time, about 95% of those intervals would contain the true average delivery time. It does not mean there is a 95% chance the true mean is inside this particular interval. It is also about the *average*: single orders vary much more widely than this narrow range.

Type I error for test 1: deciding that rain slows deliveries when it actually does not. We would then pad rainy-day ETAs for no reason.

Type II error for test 1: deciding rain makes no difference when it really does. Rainy-day ETAs would then be too optimistic and customers would be let down.
