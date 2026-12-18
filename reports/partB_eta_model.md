# Part B Stage 1 - Delivery-time (ETA) regression

Every number here comes from `PYTHONPATH=. python scripts/partB_eta.py`, using the Part A split: `data/train.csv` (9,568 orders) and `data/test.csv` (2,392 orders).

One rule runs through the whole stage. Every decision (which k, which penalty, which settings, which model) is made with 5-fold cross-validation on the training set or on one fixed validation split carved out of it. The test set is opened only once, at the very end, to score the single model I picked. That keeps the final number honest.


## 1. Problem framing

The business wants to "show customers a delivery time they can trust". In ML terms that is a regression problem: for each order, predict `delivery_time_min` at the moment the customer checks out.

| item | value |
|---|---|
| Business brief | Show customers a delivery time they can trust |
| ML problem | Supervised regression: predict `delivery_time_min` (minutes from order to delivery) for each order at checkout |
| Success metric | RMSE in minutes (punishes big misses more, and big misses are what destroy trust); MAE and R-squared shown too |
| Baseline | predict the training-set mean (53.92 min) for every order |
| Baseline test RMSE (reporting figure) | 14.750 min |
| Success criterion | final test RMSE <= 70% of baseline, i.e. <= 10.325 min (a 30% reduction) |
| Result (FINAL row of experiment log) | test RMSE 5.580 min = 62.2% below baseline -> **MEETS** the target |

So the bar was to get under 10.32 minutes, and the final model reaches 5.58. That is well past the target.


## 2. Features, pipeline and leakage register

All feature engineering lives in one function, `build_features(df, freq_counts)` in `src/features.py`. It:

- **(a)** joins each order to its restaurant (cuisine, rating, average prep time, price tier);
- **(b)** pulls the hour out of the timestamp and adds an `is_peak` flag for 19:00-21:59;
- **(c)** turns the hour into `hour_sin` and `hour_cos`, so the model knows 23:00 and 00:00 are neighbours, not 23 hours apart;
- **(d)** adds `rest_freq`, how many training orders that restaurant had (0 for a restaurant never seen in training);
- **(e)** adds `distance_x_rain` (distance multiplied by a rain flag, because rain hurts long trips more) and `distance_band` (0-2, 2-5, 5-10, 10+ km).

This function is the **first step of every saved pipeline**, wrapped as `FunctionTransformer(build_features, kw_args={'freq_counts': freq_counts})`. After it comes the usual preprocessing: fill gaps with the median (numbers) or the most common value (categories), scale the numbers, and one-hot encode the categories, ignoring categories never seen before. Linear models use `drop='first'` so the dummy columns are not redundant; tree models and kNN keep all of them.

Why this design matters: every statistic (medians, scaling, categories) is learned only when the pipeline is fitted, so only from training data. The restaurant counts are computed once from the training set. They contain no information about the target, so they cannot leak it, and they are saved *inside* the pipeline file, so the live API uses exactly the same counts instead of recomputing them from incoming requests.

Rank check for the linear models: the design matrix plus an intercept has rank **31**, and it has **31** columns, so it has full column rank and every coefficient can be estimated uniquely.

Leakage register. These columns of `orders.csv` are **not** used as model inputs, and here is why:

| column | decision | reason |
|---|---|---|
| order_id | excluded | just an identifier; it would only let the model memorise rows |
| customer_id | excluded | identifier and personal data; too many unique values to generalise |
| restaurant_id | transformed | used only through the joined restaurant attributes and the training frequency count |
| delivery_time_min | excluded (target) | this is what we are predicting |
| cancelled | excluded | an outcome recorded after the order; unknown when the ETA is shown |
| refund_issued | excluded | recorded after the outcome (it is 1 for every cancellation), so pure leakage |
| prep_time_min | excluded | the real kitchen time is only known once the food is ready, i.e. after the ETA is shown; I use the restaurant's usual `avg_prep_min` instead |
| rider_load | kept | the dispatch system already knows how many orders the rider has when the customer checks out |
| is_value_outlier | excluded | my own Part A audit flag; a live order would not have it |

The `prep_time_min` decision costs some accuracy, because it is a strong predictor. But using it would mean the model relies on information it cannot have at checkout. It would look great offline and then fail in production.


## 3. Linear regression and k-nearest neighbours

For kNN I tried every odd k from 3 to 31 with 5-fold cross-validation (features scaled first, because kNN works with distances):

| k | mean_cv_rmse | std_cv_rmse |
|---|---|---|
| 3 | 7.9805 | 0.2272 |
| 5 | 7.5682 | 0.2218 |
| 7 | 7.3787 | 0.2217 |
| 9 | 7.3032 | 0.2233 |
| 11 | 7.2870 | 0.2180 |
| 13 | 7.2701 | 0.1989 |
| 15 | 7.2639 | 0.2013 |
| 17 | 7.2660 | 0.1970 |
| 19 | 7.2777 | 0.2058 |
| 21 | 7.2945 | 0.2172 |
| 23 | 7.3156 | 0.2263 |
| 25 | 7.3404 | 0.2391 |
| 27 | 7.3571 | 0.2305 |
| 29 | 7.3665 | 0.2282 |
| 31 | 7.3834 | 0.2278 |

k = **15** gives the lowest average error. Smaller k overreacts to noisy neighbours; larger k smooths away real differences.

The three biggest linear-regression coefficients are below. Numeric features are scaled, so their coefficient means 'minutes per one standard deviation'. For a category, the coefficient is the extra minutes compared with the dropped baseline category, not an absolute effect.

| feature | coefficient | meaning |
|---|---|---|
| cat__weather_heavy_rain | 14.029 | +14.03 min relative to baseline category weather = clear |
| num__distance_km | 11.538 | +11.54 min per 1 SD increase |
| cat__weather_rain | 5.960 | +5.96 min relative to baseline category weather = clear |

In plain words: heavy rain adds about 14 minutes compared with clear weather, rain adds about 6, and each standard deviation of extra distance adds about 11.5 minutes. The baseline (dropped) categories are the alphabetically first ones: city Bengaluru, weather clear, payment card, cuisine Biryani, distance band 0-2km.


## 4. Regularisation

I tuned Ridge, Lasso and ElasticNet over 13 penalty strengths between 0.0001 and 100 (log-spaced), with 5-fold CV:

| model | chosen | cv_rmse | zero_coefs | n_coefs |
|---|---|---|---|---|
| ridge | {"alpha": 1.0} | 5.4164 | 0 | 30 |
| lasso | {"alpha": 0.01} | 5.4138 | 10 | 30 |
| elasticnet | {"alpha": 0.0031622776601683794, "l1_ratio": 0.8} | 5.4155 | 3 | 30 |

Average CV error for each penalty strength:

| alpha | ridge_cv_rmse | lasso_cv_rmse |
|---|---|---|
| 0.0001 | 5.4164 | 5.4163 |
| 0.0003 | 5.4164 | 5.4162 |
| 0.0010 | 5.4164 | 5.4157 |
| 0.0032 | 5.4164 | 5.4144 |
| 0.0100 | 5.4164 | 5.4138 |
| 0.0316 | 5.4164 | 5.4179 |
| 0.1000 | 5.4164 | 5.4606 |
| 0.3162 | 5.4164 | 5.7786 |
| 1.0000 | 5.4164 | 6.4877 |
| 3.1623 | 5.4164 | 8.6740 |
| 10.0000 | 5.4175 | 13.5031 |
| 31.6228 | 5.4267 | 14.5551 |
| 100.0000 | 5.4808 | 14.5551 |

With its best penalty, Lasso sets **10** coefficients to exactly zero: `num__items`, `num__rating`, `num__hour_sin`, `num__rest_freq`, `cat__city_Delhi`, `cat__city_Mumbai`, `cat__city_Pune`, `cat__payment_mode_cod`, `cat__payment_mode_wallet`, `cat__cuisine_Pizza`. A zeroed category means 'no different from the baseline category'; a zeroed number means the feature adds nothing once the others are known. This matches how the data was made: in the generator, delivery time does not depend on items, payment mode or city, and Lasso found that on its own.

Why Lasso can zero things out but Ridge cannot: Lasso's penalty |w| has a sharp corner at zero, so the best solution often lands exactly on zero. Ridge's penalty w-squared is smooth and flat at zero, so it only shrinks coefficients towards zero and never quite reaches it.


## 5. Tree ensembles

| item | value |
|---|---|
| Random forest | 200 trees, min_samples_leaf=10, max_features=0.5, fitted on the 80% part of the training set |
| Out-of-bag R-squared | 0.8368 |
| R-squared on the ETA validation split (20%) | 0.8350 |
| Test R-squared (reporting figure only) | 0.8328 |
| XGBoost early stopping | lr 0.05, depth 4, patience 50 on the ETA validation split -> best iteration **156** |

The out-of-bag score and the validation score are almost the same. So the forest's built-in out-of-bag estimate is a reliable, free check, with no extra data needed.

The five most important random-forest features, measured two ways:

| rank | impurity_feature | impurity | permutation_feature | permutation_rmse_increase |
|---|---|---|---|---|
| 1 | num__distance_km | 0.4491 | num__distance_km | 6.7377 |
| 2 | num__avg_prep_min | 0.1238 | num__avg_prep_min | 2.7353 |
| 3 | cat__distance_band_5-10km | 0.0739 | num__distance_x_rain | 0.8404 |
| 4 | cat__distance_band_10km+ | 0.0712 | num__rider_load | 0.5982 |
| 5 | num__distance_x_rain | 0.0670 | num__is_peak | 0.4993 |

The two lists can disagree. Impurity importance is measured on training data and favours continuous features with many possible split points. Permutation importance shuffles one feature on held-out data and measures how much worse the predictions get, which is closer to 'how much does the model really need this?'.


## 6. Validation protocol, tuning and experiment log

Two tuning methods were used. An **exhaustive grid search** tried every k for kNN (and every penalty for the regularised models). A **randomised search** sampled 24 XGBoost settings, each scored with 5-fold CV. Early stopping was used only in the one validation-split fit above, never inside cross-validation (XGBoost would crash there because the folds have no validation set). Every run is logged with `data_version` = the SHA-256 fingerprint of `data/train.csv` = `00e17bb4d25310fac693d2bebc54a64cba72cacb88742595b17b18d3ea43919d`, so anyone can confirm which data produced it.

Randomised search, best 5 settings:

| rank | cv_rmse | params |
|---|---|---|
| 1 | 5.5286 | {"colsample_bytree": 0.5115, "learning_rate": 0.0482, "max_depth": 3.0, "min_child_weight": 16.0, "n_estimators": 339.0, "reg_lambda": 0.1518, "subsample": 0.8474} |
| 2 | 5.5331 | {"colsample_bytree": 0.9316, "learning_rate": 0.0647, "max_depth": 3.0, "min_child_weight": 1.0, "n_estimators": 197.0, "reg_lambda": 0.5516, "subsample": 0.8675} |
| 3 | 5.5425 | {"colsample_bytree": 0.6763, "learning_rate": 0.0249, "max_depth": 4.0, "min_child_weight": 9.0, "n_estimators": 467.0, "reg_lambda": 0.2781, "subsample": 0.6479} |
| 4 | 5.5564 | {"colsample_bytree": 0.618, "learning_rate": 0.0215, "max_depth": 4.0, "min_child_weight": 9.0, "n_estimators": 356.0, "reg_lambda": 0.7163, "subsample": 0.6102} |
| 5 | 5.5579 | {"colsample_bytree": 0.9609, "learning_rate": 0.013, "max_depth": 5.0, "min_child_weight": 8.0, "n_estimators": 487.0, "reg_lambda": 1.2006, "subsample": 0.8347} |

Full experiment log (`experiments/experiment_log.csv`). The test columns are empty everywhere except the FINAL row:

| run_id | model | cv_rmse_mean | cv_rmse_std | val_rmse | test_rmse | test_mae | test_r2 | notes |
|---|---|---|---|---|---|---|---|---|
| R01 | mean_baseline | 14.5551 | 0.2913 | 14.3093 |  |  |  | predicts training mean |
| R02 | linear_regression | 5.4164 | 0.1691 | 5.4133 |  |  |  | OLS, drop='first' |
| R03 | knn_k15 | 7.2639 | 0.2013 | 7.1577 |  |  |  | k chosen by exhaustive 5-fold grid search over odd k 3..31 |
| R04 | ridge | 5.4164 | 0.1692 | 5.4127 |  |  |  | penalty chosen by 5-fold CV over logspace(-4,2,13) |
| R05 | lasso | 5.4138 | 0.1691 | 5.4078 |  |  |  | penalty chosen by 5-fold CV over logspace(-4,2,13) |
| R06 | elasticnet | 5.4155 | 0.1691 | 5.4088 |  |  |  | penalty chosen by 5-fold CV over logspace(-4,2,13) |
| R07 | random_forest | 5.8809 | 0.1748 | 5.8112 |  |  |  | 200 trees, min_samples_leaf=10, max_features=0.5 (size-constrained) |
| R08 | xgboost_default | 5.5746 | 0.1744 | 5.5508 |  |  |  | 300 trees, lr 0.05, depth 4 |
| R09 | xgboost_early_stop_iters | 5.5595 | 0.1752 | 5.5264 |  |  |  | n_estimators = best_iteration+1 (157) from early stopping on the ETA validation split |
| R10 | xgboost_random_top1 | 5.5286 | 0.1797 | 5.4983 |  |  |  | randomised search (24 configs), rank 1 |
| R11 | xgboost_random_top2 | 5.5331 | 0.1830 | 5.5073 |  |  |  | randomised search (24 configs), rank 2 |
| R12 | xgboost_random_top3 | 5.5425 | 0.1769 | 5.5349 |  |  |  | randomised search (24 configs), rank 3 |
| FINAL | lasso | 5.4138 | 0.1691 | 5.4078 | 5.5805 | 4.1490 | 0.8568 | chosen by lowest cv_rmse_mean among 11 runs; refit on full training set; test used once |

The winner is **lasso**, with the lowest average CV error (5.4138). I refitted it on the full training set and scored it once on test: RMSE **5.580**, MAE **4.149**, R-squared **0.8568**.

It may seem surprising that a simple linear model beats XGBoost and the random forest. The reason is that delivery time in this data is mostly a *sum* of effects (distance + weather + load + peak hour). A linear model captures that shape directly, while trees have to approximate straight lines with many small steps.


## 7. Residual and segment analysis (test set)

Residual = actual minus predicted. On average it is **0.009** min, so the model is not systematically early or late. Its standard deviation is **5.582** min.

| city | orders | rmse | resid_mean | resid_std |
|---|---|---|---|---|
| Bengaluru | 518 | 5.281 | 0.018 | 5.286 |
| Delhi | 450 | 5.479 | 0.165 | 5.483 |
| Hyderabad | 426 | 5.430 | -0.063 | 5.436 |
| Mumbai | 525 | 5.425 | 0.195 | 5.427 |
| Pune | 473 | 6.258 | -0.290 | 6.258 |

Distance bands: short < 3 km, medium 3 to < 7 km, long >= 7 km. Orders with no recorded distance get their own row.

| band | orders | rmse | resid_mean | resid_std |
|---|---|---|---|---|
| short (<3 km) | 943 | 4.346 | 0.063 | 4.348 |
| medium (3-7 km) | 1,027 | 4.957 | -0.252 | 4.953 |
| long (>=7 km) | 331 | 6.311 | 0.250 | 6.316 |
| distance missing | 91 | 14.165 | 1.516 | 14.162 |

The errors clearly **get wider as the distance grows** (residual SD 4.35 -> 4.95 -> 6.32 min). Long trips meet more traffic surprises. So instead of promising an exact minute, the app should show a range that widens with distance, for example '45-55 min' for a short trip and a wider window for a long one.

In everyday terms, a typical estimate is off by about **4.1 minutes** (MAE; RMSE 5.6 min). Quoting the same average time to everyone would be off by 14.7 min.

Limitations: the model cannot see the real kitchen time or live traffic, so it is weakest on long trips. It is especially weak when the distance is missing (RMSE 14.17 min, because it has to fall back on the median distance). It was trained on four months of synthetic data, so it would need re-checking before use in a new city or season.


## 8. Artefact

The final pipeline is saved as `models/eta_pipeline.joblib` with `joblib.dump(..., compress=3)`. It is **3.6 KB**, well under the 25 MB limit. SHA-256: `f1fbab1f00a01c74b316efe12d5f27d677d6237bb8e9d43b389e091f0e16d652`. As a check, I reloaded it and predicted the first five test orders: 50.09, 58.96, 57.55, 37.32, 58.09 min.

**Security note:** a joblib/pickle file can run arbitrary code when it is loaded. Never load a model file from a source you do not trust, and check the SHA-256 above before loading this one.
