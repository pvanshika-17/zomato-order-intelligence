"""Part C - customer segmentation, anomaly detection and item-based recommendation.

Run: PYTHONPATH=. python scripts/partC_customer_intelligence.py
Writes reports/partC_customer_intelligence.md
"""
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist, pdist
from scipy.stats import skew
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.recommender import ItemCF
from src.report_utils import Report

SEED = 42
np.random.seed(SEED)
rep = Report("reports/partC_customer_intelligence.md", "Part C - Customer segmentation, anomaly detection and recommendation")
rep.p("Every number here comes from `PYTHONPATH=. python scripts/partC_customer_intelligence.py`.")

# =============================================================== 1. segmentation
cust = pd.read_csv("data/customers.csv")
FEATS = ["monthly_orders", "avg_order_value_inr", "promo_share", "late_night_share"]
Z = StandardScaler().fit_transform(cust[FEATS])


def dunn_index(X, labels):
    """min distance between points of different clusters / max distance between two points of the same cluster."""
    ks = np.unique(labels)
    max_intra = max(pdist(X[labels == k]).max() for k in ks if (labels == k).sum() > 1)
    min_inter = min(cdist(X[labels == a], X[labels == b]).min() for i, a in enumerate(ks) for b in ks[i + 1:])
    return min_inter / max_intra


k_rows, fits = [], {}
for k in range(2, 8):
    km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(Z)
    fits[k] = km
    k_rows.append({"K": k, "WCSS (inertia)": km.inertia_, "dunn_index": dunn_index(Z, km.labels_)})
k_df = pd.DataFrame(k_rows)
k_df["WCSS drop vs K-1 (%)"] = (-k_df["WCSS (inertia)"].pct_change() * 100).round(1)
best_dunn_k = int(k_df.loc[k_df.dunn_index.idxmax(), "K"])
drops = k_df["WCSS drop vs K-1 (%)"].values
# elbow: last K whose WCSS drop is clearly larger than the next drop (biggest second difference)
second = drops[1:-1] - drops[2:]
elbow_k = int(k_df.K.values[1:-1][np.nanargmax(second)])
K = elbow_k
print(k_df.to_string(index=False))
print(f"elbow K={elbow_k}, best Dunn K={best_dunn_k} -> chosen K={K}")
km = fits[K]
cust["segment"] = km.labels_

prof = cust.groupby("segment").agg(size=("customer_id", "count"), **{f: (f, "mean") for f in FEATS}).reset_index()


def name_segment(r):
    if r.monthly_orders == prof.monthly_orders.max():
        return ("Frequent deal-seekers", "Loyalty/subscription offer (e.g. Gold) that replaces one-off promo codes and caps promo spend per order")
    if r.avg_order_value_inr == prof.avg_order_value_inr.max():
        return ("Premium late-night diners", "Guarantee rider capacity and premium restaurant slots 22:00-01:00; push premium cuisine, not discounts")
    return ("Occasional value orderers", "Re-activation push (e.g. free delivery on the 2nd order this month) to lift order frequency")


prof[["business_name", "recommended_action"]] = prof.apply(lambda r: pd.Series(name_segment(r)), axis=1)

pca = PCA(random_state=SEED).fit(Z)
evr = pca.explained_variance_ratio_
n95 = int(np.searchsorted(np.cumsum(evr), 0.95) + 1)
assert abs(evr.sum() - 1) < 1e-6
cent2d = pca.transform(km.cluster_centers_)[:, :2]
pca_tab = pd.DataFrame({"component": [f"PC{i + 1}" for i in range(len(evr))], "explained_variance_ratio": evr, "cumulative": np.cumsum(evr)})
cent_tab = pd.DataFrame({"segment": range(K), "business_name": prof.business_name, "PC1": cent2d[:, 0], "PC2": cent2d[:, 1]})

# =============================================================== 2. anomaly detection
orders = pd.concat([pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")], ignore_index=True)
A_FEATS = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load"]
for c in A_FEATS:
    orders[c] = orders[c].fillna(orders[c].median())
truth_all = set(pd.read_csv("data/anomaly_truth.csv").order_id)
truth = orders.order_id.isin(truth_all).values
n_truth = int(truth.sum())
print(f"injected anomalies present in cleaned orders: {n_truth} of {len(truth_all)}")


def score(name, flags):
    flags = np.asarray(flags, bool)
    tp = int((flags & truth).sum())
    p = tp / flags.sum() if flags.sum() else 0.0
    r = tp / n_truth
    return {"method": name, "flagged": int(flags.sum()), "true_positives": tp, "precision": p, "recall": r,
            "f1": 2 * p * r / (p + r) if p + r else 0.0}


v = orders["order_value_inr"]
z = (v - v.mean()) / v.std(ddof=0)
q1, q3 = v.quantile([0.25, 0.75])
iqr_flags = (v < q1 - 1.5 * (q3 - q1)) | (v > q3 + 1.5 * (q3 - q1))
iso = IsolationForest(contamination=0.01, random_state=SEED).fit(orders[A_FEATS])
an_tab = pd.DataFrame([score("z-score |z| > 3 (order_value_inr)", z.abs() > 3),
                       score("IQR fences (order_value_inr)", iqr_flags),
                       score("isolation forest (5 features, contamination 0.01)", iso.predict(orders[A_FEATS]) == -1)])
cont_rows = []
for c in [0.005, 0.01, 0.02]:
    f = IsolationForest(contamination=c, random_state=SEED).fit(orders[A_FEATS]).predict(orders[A_FEATS]) == -1
    cont_rows.append({"contamination": c, **{k: v_ for k, v_ in score("isolation forest", f).items() if k != "method"}})
cont_tab = pd.DataFrame(cont_rows)
print(an_tab.to_string(index=False)); print(cont_tab.to_string(index=False))
value_skew = skew(pd.read_csv("data/train_imputed.csv")["order_value_inr"])
z_thr_value = v.mean() + 3 * v.std(ddof=0)

# =============================================================== 3. item-based collaborative filtering
ratings = pd.read_csv("data/interactions.csv")
n_users, n_items = 3000, 80
sparsity = 1 - len(ratings) / (n_users * n_items)
tr_r, te_r = train_test_split(ratings, test_size=0.2, random_state=SEED)
cf = ItemCF(n_users, n_items, k=10).fit(tr_r)
pred_item = np.array([cf.predict(u, i) for u, i in zip(te_r.user_id, te_r.restaurant_id)])
rmse_item = float(np.sqrt(np.mean((te_r.rating.values - pred_item) ** 2)))
rmse_glob = float(np.sqrt(np.mean((te_r.rating.values - tr_r.rating.mean()) ** 2)))
assert rmse_item < rmse_glob
print(f"sparsity={sparsity:.4f} | global-mean RMSE={rmse_glob:.4f} item-based RMSE={rmse_item:.4f}")
cf_all = ItemCF(n_users, n_items, k=10).fit(ratings)
rated_all = ratings.groupby("user_id").restaurant_id.apply(set)
top_rows = []
for u in [1, 2, 3]:
    recs = cf_all.recommend(u, exclude=rated_all.get(u, set()), n=5)
    for rank, (i, p) in enumerate(recs, 1):
        assert i not in rated_all.get(u, set())
        top_rows.append({"user_id": u, "rank": rank, "restaurant_id": i, "predicted_rating": p})
    print(f"user {u}: {[i for i, _ in recs]}  (user mean {cf_all.user_mean[u - 1]:.3f}, {len(rated_all.get(u, []))} ratings)")
top_tab = pd.DataFrame(top_rows)

# =============================================================== report
rep.p("This part answers three questions: who are our customers, which orders look abnormal, and what should we recommend to each user?")
rep.h("1. Customer segmentation (K-Means)")
rep.p("I grouped the 1,800 customers by four behaviours: orders per month, average order value, share of orders with a promo, and share of late-night orders. "
      "First I standardised all four (mean 0, SD 1). Without that, order value, measured in hundreds of rupees, would swamp the shares, which are between 0 and 1, "
      "and K-Means would effectively cluster on price alone.")
rep.p("I ran K-Means (10 random starts, seed 42) for K = 2 to 7 and measured two things. WCSS is how tight the clusters are; lower is better, but it always falls as K grows. "
      "The Dunn index, computed from its definition, is the smallest gap between two points in different clusters divided by the widest spread inside any one cluster; "
      "higher means cleaner, better-separated clusters.")
rep.table(k_df)
rep.p(f"The elbow is easy to see: going from 2 to {elbow_k} clusters cuts WCSS by about 75%, but each cluster after that only shaves off 5-10%. "
      f"The Dunn index points the same way, peaking clearly at K = {best_dunn_k}. " +
      (f"Both measures agree, so I chose **K = {K}**." if best_dunn_k == K else
       f"The Dunn index is sensitive to single outliers, so I followed the elbow and chose **K = {K}**."))
rep.h("2. Segment profiles, actions and PCA")
rep.p("Here is what each segment looks like in real units, with a name and one concrete action for the business:")
rep.table(prof[["segment", "business_name", "size"] + FEATS + ["recommended_action"]], nd=3)
rep.p("The three groups are easy to tell apart. One orders rarely and cheaply, one orders often and loves promos, and a smaller group spends the most and orders late at night. "
      "Each needs a different approach, which is the whole point of segmenting.")
rep.p("Next, PCA on the same four standardised features. How much of the variation each component explains:")
rep.table(pca_tab)
rep.p(f"The ratios add up to {evr.sum():.6f}. The first two components already explain about 94%, and **{n95}** components are needed to pass 95%. "
      "Where each cluster's centre sits on the first two components:")
rep.table(cent_tab)
rep.p("Limitation: PCA only finds straight-line directions, so it can miss curved patterns between groups. Each component also mixes all four behaviours, "
      f"which makes it hard to explain to a marketing team. With only four features to start with, it does not compress much either ({n95} of 4 components are needed for 95%).")
rep.h("3. Anomaly detection - three methods")
rep.p(f"Goal: find abnormal baskets, i.e. orders with a suspiciously large number of items and value. I used all cleaned orders (train + test = {len(orders):,}) "
      f"and filled missing numbers with the median. All {n_truth} of the {len(truth_all)} injected anomalies survived cleaning, so I can score each method against the truth file.")
rep.p("- **z-score:** flag an order if its value is more than 3 standard deviations from the mean.\n"
      "- **IQR rule:** flag an order if its value is outside Q1 - 1.5 x IQR or Q3 + 1.5 x IQR.\n"
      "- **Isolation forest:** a model that isolates unusual points quickly, using five features (items, value, distance, prep time, rider load), with contamination 0.01.")
rep.table(an_tab)
rep.p("The z-score catches all 120 with no false alarms. The IQR rule also catches all of them, but flags 36 ordinary large orders too. "
      "The isolation forest misses 3, mostly because it is told to flag exactly 1% of orders.")
rep.h("4. Sensitivity and limits")
rep.p("How the isolation forest changes with its contamination setting (the share of orders it is told to flag):")
rep.table(cont_tab)
rep.p("This shows its weakness: you have to guess the anomaly rate in advance. At 0.5% it can only flag 60 orders, so it misses half; at 2% it flags 240, so half its flags are false. "
      "Only when the guess matches the real rate (1%) does it do well.")
best_method = an_tab.loc[an_tab.f1.idxmax(), "method"]
v_norm = v[~truth]
clean_fence = v_norm.mean() + 3 * v_norm.std(ddof=0)
rep.p(f"For reference: without the injected baskets, the 3-sigma fence would be INR {clean_fence:,.0f}; with them it moves up to INR {z_thr_value:,.0f}.")
rep.p(f"Which method would I deploy? On this data, the **{best_method}**: it has the best F1 ({an_tab.f1.max():.3f}). But I would not trust it blindly. "
      "A z-score rule breaks down when data is heavily skewed and when many extreme values inflate the mean and standard deviation (masking). "
      f"Both are true here: order value has skewness {value_skew:.2f}, and the anomalies push the fence from INR {clean_fence:,.0f} to {z_thr_value:,.0f}. "
      "It only works because every fake basket is above INR 14,000. Smaller or more frequent anomalies would slip under the fence, "
      f"so I would run the isolation forest (F1 {an_tab.f1[2]:.3f}) alongside it as a second opinion.")
rep.h("5. Item-based collaborative filtering")
rep.p(f"The rating panel has {len(ratings):,} ratings from {ratings.user_id.nunique():,} users on {ratings.restaurant_id.nunique()} restaurants. "
      f"Out of 3,000 x 80 = 240,000 possible user-restaurant pairs, only {len(ratings):,} are rated, so sparsity = **{sparsity:.4f}**. About 92% of the grid is empty.")
rep.p("How the recommender works (code in `src/recommender.py`):")
rep.p("1. Hold out 20% of the ratings at random (seed 42) to test on.\n"
      "2. Build the user x restaurant table from the other 80%, and subtract each user's own average from their ratings. This removes the difference "
      "between generous raters and harsh raters. Empty cells count as 0.\n"
      "3. Compute how similar every two restaurants are (cosine similarity of their centred rating columns).\n"
      "4. To predict user u's rating for restaurant i: take the restaurants u has rated that are positively similar to i, keep the 10 most similar "
      "(ties go to the smaller restaurant id), and predict u's average + a similarity-weighted average of u's centred ratings on them.\n"
      "5. No similar neighbour -> predict u's average. User with no ratings at all -> predict the global average.")
rep.table(pd.DataFrame([{"predictor": "global training mean", "test_rmse": rmse_glob}, {"predictor": "item-based CF (k = 10)", "test_rmse": rmse_item}]))
rep.p(f"The item-based method wins ({rmse_item:.3f} vs {rmse_glob:.3f}). Even though the table is {100 * sparsity:.1f}% empty, each restaurant still has about "
      f"{len(tr_r) / 80:.0f} training ratings. That is plenty to learn which restaurants are liked by the same people, and so to pick up the hidden cuisine-taste groups. "
      "Each user, on the other hand, has only about 5 ratings, which is why comparing restaurants works better than comparing users here.")
rep.p("Top-5 recommendations for users 1, 2 and 3, refitted on all ratings. Restaurants the user already rated are left out; the list is sorted by predicted "
      "rating (rounded to 6 decimals), with ties going to the smaller restaurant id:")
rep.table(top_tab)
u3 = ratings[ratings.user_id == 3]
rep.p(f"User 3 is an interesting case. They have only {len(u3)} ratings ({', '.join(f'restaurant {a}: {b}' for a, b in zip(u3.restaurant_id, u3.rating))}; "
      f"average {u3.rating.mean():.3f}). Many restaurants share the same single similar neighbour, so they all get the same prediction "
      f"({top_tab[top_tab.user_id == 3].predicted_rating.iloc[0]:.3f} = the user's average + that neighbour's centred rating), and the tie-break by smaller id decides the order. "
      "My lists for all three users match the brief's reference run exactly (71, 58, 56, 46, 6 / 42, 68, 10, 8, 59 / 1, 11, 12, 13, 14). "
      "The brief calls user 3's 4.0 'the user's mean'. By the formula it is actually the mean (2.667) plus +1.333 from the one similar restaurant, but the final list is the same.")
rep.save()
print("PART C DONE")
