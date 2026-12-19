# Part C - Customer segmentation, anomaly detection and recommendation

Every number here comes from `PYTHONPATH=. python scripts/partC_customer_intelligence.py`.

This part answers three questions: who are our customers, which orders look abnormal, and what should we recommend to each user?


## 1. Customer segmentation (K-Means)

I grouped the 1,800 customers by four behaviours: orders per month, average order value, share of orders with a promo, and share of late-night orders. First I standardised all four (mean 0, SD 1). Without that, order value, measured in hundreds of rupees, would swamp the shares, which are between 0 and 1, and K-Means would effectively cluster on price alone.

I ran K-Means (10 random starts, seed 42) for K = 2 to 7 and measured two things. WCSS is how tight the clusters are; lower is better, but it always falls as K grows. The Dunn index, computed from its definition, is the smallest gap between two points in different clusters divided by the widest spread inside any one cluster; higher means cleaner, better-separated clusters.

| K | WCSS (inertia) | dunn_index | WCSS drop vs K-1 (%) |
|---|---|---|---|
| 2 | 3,587.0425 | 0.1740 | nan |
| 3 | 900.6426 | 0.3342 | 74.9000 |
| 4 | 811.7905 | 0.0108 | 9.9000 |
| 5 | 741.7513 | 0.0138 | 8.6000 |
| 6 | 702.1487 | 0.0282 | 5.3000 |
| 7 | 667.2131 | 0.0282 | 5.0000 |

The elbow is easy to see: going from 2 to 3 clusters cuts WCSS by about 75%, but each cluster after that only shaves off 5-10%. The Dunn index points the same way, peaking clearly at K = 3. Both measures agree, so I chose **K = 3**.


## 2. Segment profiles, actions and PCA

Here is what each segment looks like in real units, with a name and one concrete action for the business:

| segment | business_name | size | monthly_orders | avg_order_value_inr | promo_share | late_night_share | recommended_action |
|---|---|---|---|---|---|---|---|
| 0 | Premium late-night diners | 338 | 5.076 | 647.268 | 0.150 | 0.402 | Guarantee rider capacity and premium restaurant slots 22:00-01:00; push premium cuisine, not discounts |
| 1 | Occasional value orderers | 842 | 3.063 | 280.618 | 0.101 | 0.054 | Re-activation push (e.g. free delivery on the 2nd order this month) to lift order frequency |
| 2 | Frequent deal-seekers | 620 | 9.008 | 421.314 | 0.451 | 0.097 | Loyalty/subscription offer (e.g. Gold) that replaces one-off promo codes and caps promo spend per order |

The three groups are easy to tell apart. One orders rarely and cheaply, one orders often and loves promos, and a smaller group spends the most and orders late at night. Each needs a different approach, which is the whole point of segmenting.

Next, PCA on the same four standardised features. How much of the variation each component explains:

| component | explained_variance_ratio | cumulative |
|---|---|---|
| PC1 | 0.5341 | 0.5341 |
| PC2 | 0.4046 | 0.9387 |
| PC3 | 0.0337 | 0.9724 |
| PC4 | 0.0276 | 1.0000 |

The ratios add up to 1.000000. The first two components already explain about 94%, and **3** components are needed to pass 95%. Where each cluster's centre sits on the first two components:

| segment | business_name | PC1 | PC2 |
|---|---|---|---|
| 0 | Premium late-night diners | 1.4340 | 2.2305 |
| 1 | Occasional value orderers | -1.5106 | 0.0398 |
| 2 | Frequent deal-seekers | 1.2697 | -1.2700 |

Limitation: PCA only finds straight-line directions, so it can miss curved patterns between groups. Each component also mixes all four behaviours, which makes it hard to explain to a marketing team. With only four features to start with, it does not compress much either (3 of 4 components are needed for 95%).


## 3. Anomaly detection - three methods

Goal: find abnormal baskets, i.e. orders with a suspiciously large number of items and value. I used all cleaned orders (train + test = 11,960) and filled missing numbers with the median. All 120 of the 120 injected anomalies survived cleaning, so I can score each method against the truth file.

- **z-score:** flag an order if its value is more than 3 standard deviations from the mean.
- **IQR rule:** flag an order if its value is outside Q1 - 1.5 x IQR or Q3 + 1.5 x IQR.
- **Isolation forest:** a model that isolates unusual points quickly, using five features (items, value, distance, prep time, rider load), with contamination 0.01.

| method | flagged | true_positives | precision | recall | f1 |
|---|---|---|---|---|---|
| z-score |z| > 3 (order_value_inr) | 120 | 120 | 1.0000 | 1.0000 | 1.0000 |
| IQR fences (order_value_inr) | 156 | 120 | 0.7692 | 1.0000 | 0.8696 |
| isolation forest (5 features, contamination 0.01) | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |

The z-score catches all 120 with no false alarms. The IQR rule also catches all of them, but flags 36 ordinary large orders too. The isolation forest misses 3, mostly because it is told to flag exactly 1% of orders.


## 4. Sensitivity and limits

How the isolation forest changes with its contamination setting (the share of orders it is told to flag):

| contamination | flagged | true_positives | precision | recall | f1 |
|---|---|---|---|---|---|
| 0.0050 | 60 | 60 | 1.0000 | 0.5000 | 0.6667 |
| 0.0100 | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |
| 0.0200 | 240 | 120 | 0.5000 | 1.0000 | 0.6667 |

This shows its weakness: you have to guess the anomaly rate in advance. At 0.5% it can only flag 60 orders, so it misses half; at 2% it flags 240, so half its flags are false. Only when the guess matches the real rate (1%) does it do well.

For reference: without the injected baskets, the 3-sigma fence would be INR 2,056; with them it moves up to INR 9,183.

Which method would I deploy? On this data, the **z-score |z| > 3 (order_value_inr)**: it has the best F1 (1.000). But I would not trust it blindly. A z-score rule breaks down when data is heavily skewed and when many extreme values inflate the mean and standard deviation (masking). Both are true here: order value has skewness 10.58, and the anomalies push the fence from INR 2,056 to 9,183. It only works because every fake basket is above INR 14,000. Smaller or more frequent anomalies would slip under the fence, so I would run the isolation forest (F1 0.975) alongside it as a second opinion.


## 5. Item-based collaborative filtering

The rating panel has 19,694 ratings from 2,996 users on 80 restaurants. Out of 3,000 x 80 = 240,000 possible user-restaurant pairs, only 19,694 are rated, so sparsity = **0.9179**. About 92% of the grid is empty.

How the recommender works (code in `src/recommender.py`):

1. Hold out 20% of the ratings at random (seed 42) to test on.
2. Build the user x restaurant table from the other 80%, and subtract each user's own average from their ratings. This removes the difference between generous raters and harsh raters. Empty cells count as 0.
3. Compute how similar every two restaurants are (cosine similarity of their centred rating columns).
4. To predict user u's rating for restaurant i: take the restaurants u has rated that are positively similar to i, keep the 10 most similar (ties go to the smaller restaurant id), and predict u's average + a similarity-weighted average of u's centred ratings on them.
5. No similar neighbour -> predict u's average. User with no ratings at all -> predict the global average.

| predictor | test_rmse |
|---|---|
| global training mean | 1.1751 |
| item-based CF (k = 10) | 1.0055 |

The item-based method wins (1.005 vs 1.175). Even though the table is 91.8% empty, each restaurant still has about 197 training ratings. That is plenty to learn which restaurants are liked by the same people, and so to pick up the hidden cuisine-taste groups. Each user, on the other hand, has only about 5 ratings, which is why comparing restaurants works better than comparing users here.

Top-5 recommendations for users 1, 2 and 3, refitted on all ratings. Restaurants the user already rated are left out; the list is sorted by predicted rating (rounded to 6 decimals), with ties going to the smaller restaurant id:

| user_id | rank | restaurant_id | predicted_rating |
|---|---|---|---|
| 1 | 1 | 71 | 2.4691 |
| 1 | 2 | 58 | 2.3439 |
| 1 | 3 | 56 | 2.2886 |
| 1 | 4 | 46 | 2.2824 |
| 1 | 5 | 6 | 2.2787 |
| 2 | 1 | 42 | 4.7815 |
| 2 | 2 | 68 | 4.7236 |
| 2 | 3 | 10 | 4.6988 |
| 2 | 4 | 8 | 4.6801 |
| 2 | 5 | 59 | 4.6446 |
| 3 | 1 | 1 | 4.0000 |
| 3 | 2 | 11 | 4.0000 |
| 3 | 3 | 12 | 4.0000 |
| 3 | 4 | 13 | 4.0000 |
| 3 | 5 | 14 | 4.0000 |

User 3 is an interesting case. They have only 3 ratings (restaurant 2: 2, restaurant 28: 4, restaurant 39: 2; average 2.667). Many restaurants share the same single similar neighbour, so they all get the same prediction (4.000 = the user's average + that neighbour's centred rating), and the tie-break by smaller id decides the order. My lists for all three users match the brief's reference run exactly (71, 58, 56, 46, 6 / 42, 68, 10, 8, 59 / 1, 11, 12, 13, 14). The brief calls user 3's 4.0 'the user's mean'. By the formula it is actually the mean (2.667) plus +1.333 from the one similar restaurant, but the final list is the same.
