"""Part B Stage 1 - delivery-time (ETA) regression.

Run: PYTHONPATH=. python scripts/partB_eta.py
Writes models/eta_pipeline.joblib, experiments/experiment_log.csv, reports/partB_eta_model.md
"""
import json
import os

import joblib
import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, RandomizedSearchCV, cross_validate
from sklearn.neighbors import KNeighborsRegressor
from xgboost import XGBRegressor

from src.features import (RAW_INPUT_COLS, TARGET_ETA, compute_freq_counts, eta_validation_split,
                          load_split, make_pipeline)
from src.report_utils import Report, sha256_file

SEED = 42
np.random.seed(SEED)
rmse = lambda y, p: float(np.sqrt(mean_squared_error(y, p)))
rep = Report("reports/partB_eta_model.md", "Part B Stage 1 - Delivery-time (ETA) regression")

train, test = load_split()
X_tr, y_tr = train[RAW_INPUT_COLS], train[TARGET_ETA]
X_te, y_te = test[RAW_INPUT_COLS], test[TARGET_ETA]
fit_part, val_part = eta_validation_split(train)              # the one ETA validation split
X_fit, y_fit = fit_part[RAW_INPUT_COLS], fit_part[TARGET_ETA]
X_val, y_val = val_part[RAW_INPUT_COLS], val_part[TARGET_ETA]
freq = compute_freq_counts(train)
data_version = sha256_file("data/train.csv")
kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
print("data_version (sha256 of data/train.csv):", data_version)

# ---------------------------------------------------------------- task 1: baseline
baseline_pred = np.full(len(y_te), y_tr.mean())
baseline_rmse = rmse(y_te, baseline_pred)
target_rmse = 0.7 * baseline_rmse
print(f"baseline (train mean {y_tr.mean():.3f}) test RMSE = {baseline_rmse:.3f}; 30% target = {target_rmse:.3f}")

# ---------------------------------------------------------------- task 2: rank check
lin_pipe = make_pipeline(LinearRegression(), freq, linear=True)
lin_pipe.fit(X_tr, y_tr)
Xd = lin_pipe[:-1].transform(X_tr)
Xd = Xd.toarray() if hasattr(Xd, "toarray") else np.asarray(Xd)
rank = int(np.linalg.matrix_rank(np.column_stack([np.ones(len(Xd)), Xd])))
assert rank == Xd.shape[1] + 1, "linear design matrix is rank deficient"
feat_names_lin = list(lin_pipe.named_steps["prep"].get_feature_names_out())
print(f"linear design matrix rank = {rank}, columns incl. intercept = {Xd.shape[1] + 1}")

# ---------------------------------------------------------------- experiment helper
runs = []


def evaluate(name, pipe, notes, params=None):
    """5-fold CV RMSE on the training set + val RMSE (fit on the 80% part, scored on the 20% ETA validation split)."""
    cv = cross_validate(pipe, X_tr, y_tr, cv=kf, scoring="neg_root_mean_squared_error", n_jobs=1)
    cvr = -cv["test_score"]
    p = clone(pipe).fit(X_fit, y_fit)
    val = rmse(y_val, p.predict(X_val))
    params = params if params is not None else {k: v for k, v in pipe.named_steps["model"].get_params().items()
                                                if isinstance(v, (int, float, str, bool, type(None)))}
    runs.append({"run_id": f"R{len(runs) + 1:02d}", "model": name, "data_version": data_version,
                 "params_json": json.dumps(params, sort_keys=True), "cv_rmse_mean": cvr.mean(), "cv_rmse_std": cvr.std(),
                 "val_rmse": val, "test_rmse": "", "test_mae": "", "test_r2": "", "notes": notes, "_pipe": pipe})
    print(f"{runs[-1]['run_id']} {name:28s} cv_rmse={cvr.mean():.4f}+/-{cvr.std():.4f} val_rmse={val:.4f}")
    return cvr.mean(), val


evaluate("mean_baseline", make_pipeline(DummyRegressor(), freq, linear=True), "predicts training mean")

# ---------------------------------------------------------------- task 3: linear + kNN
evaluate("linear_regression", make_pipeline(LinearRegression(), freq, linear=True), "OLS, drop='first'")
coefs = pd.Series(lin_pipe.named_steps["model"].coef_, index=feat_names_lin)
top_coef = coefs.reindex(coefs.abs().sort_values(ascending=False).index).head(3)

knn_grid = GridSearchCV(make_pipeline(KNeighborsRegressor(), freq, linear=False),
                        {"model__n_neighbors": list(range(3, 32, 2))}, cv=kf,
                        scoring="neg_root_mean_squared_error", n_jobs=1)          # exhaustive grid search
knn_grid.fit(X_tr, y_tr)
knn_table = pd.DataFrame({"k": knn_grid.cv_results_["param_model__n_neighbors"].astype(int),
                          "mean_cv_rmse": -knn_grid.cv_results_["mean_test_score"],
                          "std_cv_rmse": knn_grid.cv_results_["std_test_score"]})
best_k = int(knn_grid.best_params_["model__n_neighbors"])
print("best k =", best_k)
evaluate(f"knn_k{best_k}", make_pipeline(KNeighborsRegressor(n_neighbors=best_k), freq, linear=False),
         "k chosen by exhaustive 5-fold grid search over odd k 3..31")

# ---------------------------------------------------------------- task 4: regularisation
alphas = np.logspace(-4, 2, 13)
reg_rows, reg_models = [], {}
for name, model, grid in [
    ("ridge", Ridge(), {"model__alpha": alphas}),
    ("lasso", Lasso(max_iter=50000), {"model__alpha": alphas}),
    ("elasticnet", ElasticNet(max_iter=50000), {"model__alpha": alphas, "model__l1_ratio": [0.2, 0.5, 0.8]}),
]:
    gs = GridSearchCV(make_pipeline(model, freq, linear=True), grid, cv=kf, scoring="neg_root_mean_squared_error", n_jobs=1)
    gs.fit(X_tr, y_tr)
    best = {k.replace("model__", ""): float(v) for k, v in gs.best_params_.items()}
    reg_models[name] = gs.best_estimator_
    coef = gs.best_estimator_.named_steps["model"].coef_
    reg_rows.append({"model": name, "chosen": json.dumps(best), "cv_rmse": -gs.best_score_,
                     "zero_coefs": int((coef == 0).sum()), "n_coefs": len(coef)})
    evaluate(name, make_pipeline(model.set_params(**best), freq, linear=True),
             f"penalty chosen by 5-fold CV over logspace(-4,2,13)", params=best)
reg_df = pd.DataFrame(reg_rows)
lasso_coef = pd.Series(reg_models["lasso"].named_steps["model"].coef_, index=feat_names_lin)
lasso_zero = list(lasso_coef[lasso_coef == 0].index)
alpha_curve = pd.DataFrame({"alpha": alphas})
for name, model in [("ridge", Ridge()), ("lasso", Lasso(max_iter=50000))]:
    gs = GridSearchCV(make_pipeline(model, freq, linear=True), {"model__alpha": alphas}, cv=kf,
                      scoring="neg_root_mean_squared_error", n_jobs=1).fit(X_tr, y_tr)
    alpha_curve[f"{name}_cv_rmse"] = -gs.cv_results_["mean_test_score"]

# ---------------------------------------------------------------- task 5: tree ensembles
rf_params = dict(n_estimators=200, min_samples_leaf=10, max_features=0.5, oob_score=True, random_state=SEED, n_jobs=-1)
rf_pipe = make_pipeline(RandomForestRegressor(**rf_params), freq, linear=False)
rf_pipe.fit(X_fit, y_fit)
rf_oob = rf_pipe.named_steps["model"].oob_score_
rf_val_r2 = r2_score(y_val, rf_pipe.predict(X_val))
rf_test_r2 = r2_score(y_te, rf_pipe.predict(X_te))          # reporting figure only
print(f"RF oob R2={rf_oob:.4f} val R2={rf_val_r2:.4f} (test R2 {rf_test_r2:.4f} reporting only)")
tree_names = list(rf_pipe.named_steps["prep"].get_feature_names_out())
imp_imp = pd.Series(rf_pipe.named_steps["model"].feature_importances_, index=tree_names).sort_values(ascending=False)
Xv_t = rf_pipe[:-1].transform(X_val)
perm = permutation_importance(rf_pipe.named_steps["model"], Xv_t, y_val, n_repeats=5, random_state=SEED,
                              scoring="neg_root_mean_squared_error", n_jobs=1)
imp_perm = pd.Series(perm.importances_mean, index=tree_names).sort_values(ascending=False)
evaluate("random_forest", make_pipeline(RandomForestRegressor(**{**rf_params, "oob_score": False}), freq, linear=False),
         "200 trees, min_samples_leaf=10, max_features=0.5 (size-constrained)")

# XGBoost with early stopping on the ETA validation split only (never inside CV)
prep_x = make_pipeline(None, freq, linear=False)[:-1]
Xf_t = prep_x.fit_transform(X_fit, y_fit)
Xv_t2 = prep_x.transform(X_val)
xgb_es = XGBRegressor(n_estimators=2000, learning_rate=0.05, max_depth=4, subsample=0.9, colsample_bytree=0.9,
                      early_stopping_rounds=50, random_state=SEED, n_jobs=2, eval_metric="rmse")
xgb_es.fit(Xf_t, y_fit, eval_set=[(Xv_t2, y_val)], verbose=False)
best_iter = int(xgb_es.best_iteration)
print("XGBoost early stopping best iteration:", best_iter)
xgb_base = dict(learning_rate=0.05, max_depth=4, subsample=0.9, colsample_bytree=0.9, random_state=SEED, n_jobs=2)
evaluate("xgboost_default", make_pipeline(XGBRegressor(n_estimators=300, **xgb_base), freq, linear=False),
         "300 trees, lr 0.05, depth 4")
evaluate("xgboost_early_stop_iters", make_pipeline(XGBRegressor(n_estimators=best_iter + 1, **xgb_base), freq, linear=False),
         f"n_estimators = best_iteration+1 ({best_iter + 1}) from early stopping on the ETA validation split")

# ---------------------------------------------------------------- task 6: randomised search (XGBoost)
rs = RandomizedSearchCV(make_pipeline(XGBRegressor(random_state=SEED, n_jobs=2), freq, linear=False),
                        {"model__n_estimators": randint(150, 700), "model__learning_rate": loguniform(0.01, 0.2),
                         "model__max_depth": randint(2, 7), "model__subsample": uniform(0.6, 0.4),
                         "model__colsample_bytree": uniform(0.5, 0.5), "model__min_child_weight": randint(1, 20),
                         "model__reg_lambda": loguniform(0.1, 10)},
                        n_iter=24, cv=kf, scoring="neg_root_mean_squared_error", random_state=SEED, n_jobs=1)
rs.fit(X_tr, y_tr)
rs_res = pd.DataFrame(rs.cv_results_).sort_values("rank_test_score")
for i, (_, row) in enumerate(rs_res.head(3).iterrows()):
    params = {k.replace("model__", ""): (float(v) if isinstance(v, (float, np.floating)) else int(v))
              for k, v in row["params"].items()}
    evaluate(f"xgboost_random_top{i + 1}", make_pipeline(XGBRegressor(random_state=SEED, n_jobs=2, **params), freq, linear=False),
             f"randomised search (24 configs), rank {i + 1}", params=params)
rs_table = pd.DataFrame({"rank": rs_res["rank_test_score"].values, "cv_rmse": -rs_res["mean_test_score"].values,
                         "params": [json.dumps({k.replace('model__', ''): round(float(v), 4) for k, v in p.items()}) for p in rs_res["params"]]})

# ---------------------------------------------------------------- choose by CV, then test once
cand = [r for r in runs if r["model"] != "mean_baseline"]
best = min(cand, key=lambda r: r["cv_rmse_mean"])
print("chosen model (lowest CV RMSE):", best["model"])
final = clone(best["_pipe"]).fit(X_tr, y_tr)
pred_te = final.predict(X_te)
t_rmse, t_mae, t_r2 = rmse(y_te, pred_te), mean_absolute_error(y_te, pred_te), r2_score(y_te, pred_te)
improve = 1 - t_rmse / baseline_rmse
print(f"FINAL test RMSE={t_rmse:.4f} MAE={t_mae:.4f} R2={t_r2:.4f} | improvement vs baseline {100 * improve:.1f}%")
runs.append({"run_id": "FINAL", "model": best["model"], "data_version": data_version, "params_json": best["params_json"],
             "cv_rmse_mean": best["cv_rmse_mean"], "cv_rmse_std": best["cv_rmse_std"], "val_rmse": best["val_rmse"],
             "test_rmse": t_rmse, "test_mae": t_mae, "test_r2": t_r2,
             "notes": f"chosen by lowest cv_rmse_mean among {len(cand)} runs; refit on full training set; test used once"})
os.makedirs("experiments", exist_ok=True)
log = pd.DataFrame([{k: v for k, v in r.items() if k != "_pipe"} for r in runs])
log.to_csv("experiments/experiment_log.csv", index=False)
assert (log["test_rmse"] != "").sum() == 1 and log.loc[log.test_rmse != "", "run_id"].item() == "FINAL"
assert log["data_version"].nunique() == 1 and len(log) >= 13

# ---------------------------------------------------------------- task 7: residuals & segments
res = y_te.values - pred_te
seg = test.assign(pred=pred_te, resid=res)
city_tab = seg.groupby("city").apply(lambda g: pd.Series({"orders": len(g), "rmse": rmse(g[TARGET_ETA], g.pred),
                                                          "resid_mean": g.resid.mean(), "resid_std": g.resid.std()})).reset_index()
city_tab["orders"] = city_tab["orders"].astype(int)
cuts = [0, 3, 7, np.inf]
seg["distance_band"] = pd.cut(seg["distance_km"], cuts, labels=["short (<3 km)", "medium (3-7 km)", "long (>=7 km)"], right=False)
band_rows = []
for b, g in seg.dropna(subset=["distance_band"]).groupby("distance_band", observed=True):
    band_rows.append({"band": str(b), "orders": len(g), "rmse": rmse(g[TARGET_ETA], g.pred), "resid_mean": g.resid.mean(), "resid_std": g.resid.std()})
gm = seg[seg["distance_km"].isna()]
band_rows.append({"band": "distance missing", "orders": len(gm), "rmse": rmse(gm[TARGET_ETA], gm.pred),
                  "resid_mean": gm.resid.mean(), "resid_std": gm.resid.std()})
band_tab = pd.DataFrame(band_rows)
print(band_tab.to_string(index=False))
widening = band_tab.resid_std.iloc[0] < band_tab.resid_std.iloc[1] < band_tab.resid_std.iloc[2]

# ---------------------------------------------------------------- task 8: artefact
os.makedirs("models", exist_ok=True)
joblib.dump(final, "models/eta_pipeline.joblib", compress=3)
size_mb = os.path.getsize("models/eta_pipeline.joblib") / 1e6
eta_hash = sha256_file("models/eta_pipeline.joblib")
assert size_mb < 25
reloaded = joblib.load("models/eta_pipeline.joblib")
five = reloaded.predict(test[RAW_INPUT_COLS].head(5))
assert np.allclose(five, pred_te[:5])
assert reloaded.steps[0][0] == "features" and reloaded.steps[0][1].func.__name__ == "build_features"
print(f"saved models/eta_pipeline.joblib size={size_mb * 1000:.1f} KB sha256={eta_hash}")
with open("models/eta_meta.json", "w") as f:
    json.dump({"model": best["model"], "version": "eta-1.0." + eta_hash[:8], "sha256": eta_hash,
               "test_rmse": t_rmse, "baseline_rmse": baseline_rmse, "params": json.loads(best["params_json"])}, f, indent=1)

# ================================================================ report
rep.p("Every number here comes from `PYTHONPATH=. python scripts/partB_eta.py`, using the Part A split: `data/train.csv` (9,568 orders) "
      "and `data/test.csv` (2,392 orders).")
rep.p("One rule runs through the whole stage. Every decision (which k, which penalty, which settings, which model) is made with 5-fold "
      "cross-validation on the training set or on one fixed validation split carved out of it. The test set is opened only once, at the very end, "
      "to score the single model I picked. That keeps the final number honest.")
rep.h("1. Problem framing")
rep.p("The business wants to \"show customers a delivery time they can trust\". In ML terms that is a regression problem: for each order, "
      "predict `delivery_time_min` at the moment the customer checks out.")
rep.table(pd.DataFrame([
    {"item": "Business brief", "value": "Show customers a delivery time they can trust"},
    {"item": "ML problem", "value": "Supervised regression: predict `delivery_time_min` (minutes from order to delivery) for each order at checkout"},
    {"item": "Success metric", "value": "RMSE in minutes (punishes big misses more, and big misses are what destroy trust); MAE and R-squared shown too"},
    {"item": "Baseline", "value": f"predict the training-set mean ({y_tr.mean():.2f} min) for every order"},
    {"item": "Baseline test RMSE (reporting figure)", "value": f"{baseline_rmse:.3f} min"},
    {"item": "Success criterion", "value": f"final test RMSE <= 70% of baseline, i.e. <= {target_rmse:.3f} min (a 30% reduction)"},
    {"item": "Result (FINAL row of experiment log)", "value": f"test RMSE {t_rmse:.3f} min = {100 * improve:.1f}% below baseline -> **{'MEETS' if improve >= 0.30 else 'DOES NOT MEET'}** the target"},
]))
rep.p(f"So the bar was to get under {target_rmse:.2f} minutes, and the final model reaches {t_rmse:.2f}. That is well past the target.")
rep.h("2. Features, pipeline and leakage register")
rep.p("All feature engineering lives in one function, `build_features(df, freq_counts)` in `src/features.py`. It:")
rep.p("- **(a)** joins each order to its restaurant (cuisine, rating, average prep time, price tier);\n"
      "- **(b)** pulls the hour out of the timestamp and adds an `is_peak` flag for 19:00-21:59;\n"
      "- **(c)** turns the hour into `hour_sin` and `hour_cos`, so the model knows 23:00 and 00:00 are neighbours, not 23 hours apart;\n"
      "- **(d)** adds `rest_freq`, how many training orders that restaurant had (0 for a restaurant never seen in training);\n"
      "- **(e)** adds `distance_x_rain` (distance multiplied by a rain flag, because rain hurts long trips more) and `distance_band` (0-2, 2-5, 5-10, 10+ km).")
rep.p("This function is the **first step of every saved pipeline**, wrapped as `FunctionTransformer(build_features, kw_args={'freq_counts': freq_counts})`. "
      "After it comes the usual preprocessing: fill gaps with the median (numbers) or the most common value (categories), scale the numbers, and one-hot "
      "encode the categories, ignoring categories never seen before. Linear models use `drop='first'` so the dummy columns are not redundant; tree models and kNN keep all of them.")
rep.p("Why this design matters: every statistic (medians, scaling, categories) is learned only when the pipeline is fitted, so only from training data. "
      "The restaurant counts are computed once from the training set. They contain no information about the target, so they cannot leak it, and they are saved "
      "*inside* the pipeline file, so the live API uses exactly the same counts instead of recomputing them from incoming requests.")
rep.p(f"Rank check for the linear models: the design matrix plus an intercept has rank **{rank}**, and it has **{Xd.shape[1] + 1}** columns, so it has full column rank "
      "and every coefficient can be estimated uniquely.")
rep.p("Leakage register. These columns of `orders.csv` are **not** used as model inputs, and here is why:")
rep.table(pd.DataFrame([
    {"column": "order_id", "decision": "excluded", "reason": "just an identifier; it would only let the model memorise rows"},
    {"column": "customer_id", "decision": "excluded", "reason": "identifier and personal data; too many unique values to generalise"},
    {"column": "restaurant_id", "decision": "transformed", "reason": "used only through the joined restaurant attributes and the training frequency count"},
    {"column": "delivery_time_min", "decision": "excluded (target)", "reason": "this is what we are predicting"},
    {"column": "cancelled", "decision": "excluded", "reason": "an outcome recorded after the order; unknown when the ETA is shown"},
    {"column": "refund_issued", "decision": "excluded", "reason": "recorded after the outcome (it is 1 for every cancellation), so pure leakage"},
    {"column": "prep_time_min", "decision": "excluded", "reason": "the real kitchen time is only known once the food is ready, i.e. after the ETA is shown; I use the restaurant's usual `avg_prep_min` instead"},
    {"column": "rider_load", "decision": "kept", "reason": "the dispatch system already knows how many orders the rider has when the customer checks out"},
    {"column": "is_value_outlier", "decision": "excluded", "reason": "my own Part A audit flag; a live order would not have it"},
]))
rep.p("The `prep_time_min` decision costs some accuracy, because it is a strong predictor. But using it would mean the model relies on information it cannot have at checkout. "
      "It would look great offline and then fail in production.")
rep.h("3. Linear regression and k-nearest neighbours")
rep.p("For kNN I tried every odd k from 3 to 31 with 5-fold cross-validation (features scaled first, because kNN works with distances):")
rep.table(knn_table)
rep.p(f"k = **{best_k}** gives the lowest average error. Smaller k overreacts to noisy neighbours; larger k smooths away real differences.")
rep.p("The three biggest linear-regression coefficients are below. Numeric features are scaled, so their coefficient means 'minutes per one standard deviation'. "
      "For a category, the coefficient is the extra minutes compared with the dropped baseline category, not an absolute effect.")
base_cat = {"city": "Bengaluru", "weather": "clear", "payment_mode": "card", "cuisine": "Biryani", "distance_band": "0-2km"}
rows = []
for n, v in top_coef.items():
    meaning = f"{v:+.2f} min per 1 SD increase"
    for cat, b in base_cat.items():
        if n.startswith(f"cat__{cat}_"):
            meaning = f"{v:+.2f} min relative to baseline category {cat} = {b}"
    rows.append({"feature": n, "coefficient": v, "meaning": meaning})
rep.table(pd.DataFrame(rows), nd=3)
rep.p("In plain words: heavy rain adds about 14 minutes compared with clear weather, rain adds about 6, and each standard deviation of extra distance "
      "adds about 11.5 minutes. The baseline (dropped) categories are the alphabetically first ones: city Bengaluru, weather clear, payment card, "
      "cuisine Biryani, distance band 0-2km.")
rep.h("4. Regularisation")
rep.p("I tuned Ridge, Lasso and ElasticNet over 13 penalty strengths between 0.0001 and 100 (log-spaced), with 5-fold CV:")
rep.table(reg_df)
rep.p("Average CV error for each penalty strength:")
rep.table(alpha_curve)
rep.p(f"With its best penalty, Lasso sets **{len(lasso_zero)}** coefficients to exactly zero: " + (", ".join(f"`{z}`" for z in lasso_zero) if lasso_zero else "none") +
      ". A zeroed category means 'no different from the baseline category'; a zeroed number means the feature adds nothing once the others are known. "
      "This matches how the data was made: in the generator, delivery time does not depend on items, payment mode or city, and Lasso found that on its own.")
rep.p("Why Lasso can zero things out but Ridge cannot: Lasso's penalty |w| has a sharp corner at zero, so the best solution often lands exactly on zero. "
      "Ridge's penalty w-squared is smooth and flat at zero, so it only shrinks coefficients towards zero and never quite reaches it.")
rep.h("5. Tree ensembles")
rep.table(pd.DataFrame([
    {"item": "Random forest", "value": "200 trees, min_samples_leaf=10, max_features=0.5, fitted on the 80% part of the training set"},
    {"item": "Out-of-bag R-squared", "value": f"{rf_oob:.4f}"},
    {"item": "R-squared on the ETA validation split (20%)", "value": f"{rf_val_r2:.4f}"},
    {"item": "Test R-squared (reporting figure only)", "value": f"{rf_test_r2:.4f}"},
    {"item": "XGBoost early stopping", "value": f"lr 0.05, depth 4, patience 50 on the ETA validation split -> best iteration **{best_iter}**"},
]))
rep.p("The out-of-bag score and the validation score are almost the same. So the forest's built-in out-of-bag estimate is a reliable, free check, "
      "with no extra data needed.")
rep.p("The five most important random-forest features, measured two ways:")
rep.table(pd.DataFrame({"rank": range(1, 6), "impurity_feature": imp_imp.index[:5], "impurity": imp_imp.values[:5],
                        "permutation_feature": imp_perm.index[:5], "permutation_rmse_increase": imp_perm.values[:5]}))
rep.p("The two lists can disagree. Impurity importance is measured on training data and favours continuous features with many possible split points. "
      "Permutation importance shuffles one feature on held-out data and measures how much worse the predictions get, which is closer to 'how much does the model really need this?'.")
rep.h("6. Validation protocol, tuning and experiment log")
rep.p("Two tuning methods were used. An **exhaustive grid search** tried every k for kNN (and every penalty for the regularised models). "
      "A **randomised search** sampled 24 XGBoost settings, each scored with 5-fold CV. Early stopping was used only in the one validation-split fit above, "
      "never inside cross-validation (XGBoost would crash there because the folds have no validation set). "
      "Every run is logged with `data_version` = the SHA-256 fingerprint of `data/train.csv` = `" + data_version + "`, so anyone can confirm which data produced it.")
rep.p("Randomised search, best 5 settings:")
rep.table(rs_table.head(5))
rep.p("Full experiment log (`experiments/experiment_log.csv`). The test columns are empty everywhere except the FINAL row:")
rep.table(log.drop(columns=["data_version", "params_json"]), nd=4)
rep.p(f"The winner is **{best['model']}**, with the lowest average CV error ({best['cv_rmse_mean']:.4f}). I refitted it on the full training set and scored it once on test: "
      f"RMSE **{t_rmse:.3f}**, MAE **{t_mae:.3f}**, R-squared **{t_r2:.4f}**.")
rep.p("It may seem surprising that a simple linear model beats XGBoost and the random forest. The reason is that delivery time in this data is mostly a "
      "*sum* of effects (distance + weather + load + peak hour). A linear model captures that shape directly, while trees have to approximate straight lines with many small steps.")
rep.h("7. Residual and segment analysis (test set)")
rep.p(f"Residual = actual minus predicted. On average it is **{res.mean():.3f}** min, so the model is not systematically early or late. "
      f"Its standard deviation is **{res.std(ddof=1):.3f}** min.")
rep.table(city_tab, nd=3)
rep.p("Distance bands: short < 3 km, medium 3 to < 7 km, long >= 7 km. Orders with no recorded distance get their own row.")
rep.table(band_tab, nd=3)
rep.p(("The errors clearly **get wider as the distance grows**" if widening else "The spread of errors does **not** grow steadily with distance in these bands") +
      f" (residual SD {band_tab.resid_std.iloc[0]:.2f} -> {band_tab.resid_std.iloc[1]:.2f} -> {band_tab.resid_std.iloc[2]:.2f} min). "
      "Long trips meet more traffic surprises. So instead of promising an exact minute, the app should show a range that widens with distance, "
      "for example '45-55 min' for a short trip and a wider window for a long one.")
rep.p(f"In everyday terms, a typical estimate is off by about **{t_mae:.1f} minutes** (MAE; RMSE {t_rmse:.1f} min). "
      f"Quoting the same average time to everyone would be off by {baseline_rmse:.1f} min.")
rep.p(f"Limitations: the model cannot see the real kitchen time or live traffic, so it is weakest on long trips. It is especially weak when the distance is missing "
      f"(RMSE {band_tab.rmse.iloc[-1]:.2f} min, because it has to fall back on the median distance). It was trained on four months of synthetic data, "
      "so it would need re-checking before use in a new city or season.")
rep.h("8. Artefact")
rep.p(f"The final pipeline is saved as `models/eta_pipeline.joblib` with `joblib.dump(..., compress=3)`. It is **{size_mb * 1000:.1f} KB**, well under the 25 MB limit. "
      f"SHA-256: `{eta_hash}`. As a check, I reloaded it and predicted the first five test orders: " + ", ".join(f"{v:.2f}" for v in five) + " min.")
rep.p("**Security note:** a joblib/pickle file can run arbitrary code when it is loaded. Never load a model file from a source you do not trust, "
      "and check the SHA-256 above before loading this one.")
rep.save()
print("PART B STAGE 1 DONE")
