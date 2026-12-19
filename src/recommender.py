"""Item-based collaborative filtering with mean-centred cosine similarity (Part C)."""
import numpy as np


class ItemCF:
    def __init__(self, n_users, n_items, k=10):
        self.n_users, self.n_items, self.k = n_users, n_items, k

    def fit(self, ratings):
        """ratings: DataFrame with user_id (1-based), restaurant_id (1-based), rating."""
        u = ratings.user_id.values - 1
        i = ratings.restaurant_id.values - 1
        r = ratings.rating.values.astype(float)
        R = np.zeros((self.n_users, self.n_items))
        M = np.zeros((self.n_users, self.n_items), bool)
        R[u, i], M[u, i] = r, True
        cnt = M.sum(1)
        self.global_mean = float(r.mean())
        self.has_ratings = cnt > 0
        self.user_mean = np.where(cnt > 0, R.sum(1) / np.maximum(cnt, 1), self.global_mean)
        C = np.where(M, R - self.user_mean[:, None], 0.0)          # mean-centred; unrated = 0
        norms = np.linalg.norm(C, axis=0)
        denom = np.outer(norms, norms)
        self.sim = np.divide(C.T @ C, denom, out=np.zeros((self.n_items, self.n_items)), where=denom > 0)
        self.C, self.M = C, M
        return self

    def predict(self, user_id, item_id):
        u, i = user_id - 1, item_id - 1
        if u < 0 or u >= self.n_users or not self.has_ratings[u]:
            return self.global_mean
        rated = np.where(self.M[u])[0]
        rated = rated[rated != i]
        s = self.sim[i, rated]
        keep = s > 0
        rated, s = rated[keep], s[keep]
        if len(rated) == 0:
            return float(self.user_mean[u])
        order = np.lexsort((rated, -s))[: self.k]                   # highest similarity, ties -> smaller id
        rated, s = rated[order], s[order]
        return float(self.user_mean[u] + (s * self.C[u, rated]).sum() / np.abs(s).sum())

    def recommend(self, user_id, exclude, n=5):
        cands = [(i, self.predict(user_id, i)) for i in range(1, self.n_items + 1) if i not in exclude]
        cands.sort(key=lambda t: (-round(t[1], 6), t[0]))
        return [(i, round(p, 6)) for i, p in cands[:n]]
