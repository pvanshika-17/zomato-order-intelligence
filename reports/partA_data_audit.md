# Part A - Data foundation and statistical audit

All figures below are produced by `scripts/partA_clean_and_audit.py` (run: `PYTHONPATH=. python scripts/partA_clean_and_audit.py`). Generator self-report reproduced exactly: 12,400 raw rows, 12,000 unique order_id, 400 exact duplicates, clean cancel rate 0.0653.


## 1. Cleaning-step log

Missing cells = total missing values across `distance_km`, `prep_time_min`, `rider_load` and `weather`. Rows 5-6 cover the training and test sets together (after the split).

| step | rows | missing_cells |
|---|---|---|
| 0. raw file | 12,400 | 1,245 |
| 1. remove exact duplicates | 12,000 | 1,200 |
| 2. standardise strings (city, NA weather) | 12,000 | 1,440 |
| 3. correct types (value, timestamp) | 12,000 | 1,440 |
| 4. remove impossible values (items=0, distance<0) | 11,960 | 1,437 |
| 5. outlier flag (IQR fences from train; rows kept) | 11,960 | 1,437 |
| 6. impute (train medians / mode applied to both) | 11,960 | 0 |

Cleaned row count: **11,960**. Step 1 removes the 400 exact duplicates; step 2 raises the missing count by 240 because the text `NA` in `weather` becomes a real missing value; step 3 changes types only; step 4 removes 40 impossible rows (their 3 missing cells go with them). `order_value_inr` and `items` are not altered, so the extreme baskets survive for Part C.

Timestamp parsing: the year-first strings are parsed with `%Y-%m-%d %H:%M` and the day-first strings with `%d/%m/%Y %H:%M`, each subset with its own explicit format, so no day/month swap can happen.


## 2. Assertion checks (all pass)

No duplicate rows; `city` has exactly Bengaluru, Mumbai, Delhi, Hyderabad, Pune; `items >= 1`; `distance_km > 0` wherever present; every `order_ts` parsed and inside 2026-01-01 00:00 to 2026-04-30 23:59; `order_value_inr` numeric.


## 3. Split, outlier flag and imputation (training-only statistics)

Stratified 80/20 split on `cancelled`, seed 42: train **9,568** rows (cancel rate 0.0654), test **2,392** rows (cancel rate 0.0656). The split is done *before* any statistic is computed; the test set is never used for a fence, median, mode, skewness or test statistic.

| item | value |
|---|---|
| IQR fences learned on train (order_value_inr) | Q1=404.0, Q3=1066.0, IQR=662.0, lower=-589.0, upper=2059.0 |
| rows flagged is_value_outlier = 1 (train) | 124 |
| rows flagged is_value_outlier = 1 (test) | 30 |
| imputation medians (train) | distance_km=3.56, prep_time_min=18.2, rider_load=2.0 |
| imputation mode for weather (train) | clear |
| missing cells before imputation (train / test) | 1148 / 289 |
| missing cells after imputation (train / test) | 0 / 0 |

Flagged rows are kept (not removed or capped). `data/train.csv` and `data/test.csv` keep their missing values so that the Part B pipelines impute inside cross-validation; `data/*_imputed.csv` are used for the statistics below and for Part C.


## 4. Merge and grouped tables (imputed training set)

Left joins on `restaurant_id` (indicator `_merge_restaurant`) and `customer_id` (indicator `_merge_customer`); `customers.city` is dropped before merging. Rows with `left_only`: restaurant **0**, customer **0** (merged rows = 9,568).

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

Boolean masks `city == c` (n x 5) and `weather == w` (n x 3) are combined with matrix products (`(city_mask * eta).T @ weather_mask` gives the sums, `city_mask.T @ weather_mask` the counts) - no loop over rows.

| city | clear | rain | heavy_rain |
|---|---|---|---|
| Bengaluru | 51.683 | 57.988 | 65.616 |
| Mumbai | 51.495 | 58.150 | 64.611 |
| Delhi | 51.388 | 57.213 | 64.714 |
| Hyderabad | 51.418 | 56.650 | 65.839 |
| Pune | 51.621 | 57.215 | 67.694 |

Maximum absolute difference against pandas: per-city percentage **3.55e-15**, 5x3 matrix **2.84e-14** (both < 1e-6, asserted).


## 6. Exploratory analysis (training set)

Skewness before and after a `log1p` transform:

| column | skew_raw | skew_log1p |
|---|---|---|
| delivery_time_min | 0.7171 | -0.0730 |
| order_value_inr | 10.5761 | 0.6739 |

`order_value_inr` is strongly right-skewed (10.58) because of the injected very large baskets; the log transform pulls it to 0.67. `delivery_time_min` is only mildly right-skewed (0.72); the log brings it to -0.07. Because the skew is mild and the business metric is RMSE in minutes, the ETA model keeps the raw target.

Three features most correlated with `delivery_time_min` (Pearson r, merged training set):

| feature | pearson_r |
|---|---|
| distance_km | 0.7820 |
| prep_time_min | 0.3703 |
| avg_prep_min | 0.3310 |

`distance_km` dominates (travel time grows with distance); `prep_time_min` and `avg_prep_min` follow. `avg_prep_min` (restaurant-level average) is correlated because it drives the order-level preparation time.

Data-quality table (counts measured on the raw file after removing the exact duplicates; the duplicates themselves, 400 rows, are a consistency/uniqueness defect fixed by step 1):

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

Association is not causation: customers who choose cash on delivery may differ in other ways (order size, distance, commitment), and this observational table cannot separate the payment method from those confounders.


### Test 4 - 95% confidence interval of mean delivery time

x-bar = 53.917 min, s = 14.557, n = 9,568; CI = x-bar +/- 1.96 s / sqrt(n) = **[53.625, 54.208] minutes**.

Interpretation: if we repeated this sampling many times, about 95% of intervals built this way would contain the true mean delivery time; it is *not* a 95% probability statement about this one interval, and it says nothing about the spread of individual orders.

Type I error for test 1: concluding that rain changes delivery time when in reality it does not (we would add an unnecessary weather buffer to ETAs). Type II error for test 1: concluding there is no rain effect when there really is one (rainy-day ETAs would be systematically too optimistic).
