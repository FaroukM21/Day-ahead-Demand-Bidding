import numpy as np
import pandas as pd

T = 96


def load_history(path, BVF, exclude_dates=None, filter_above_bvf=True):
    df = pd.read_json(path)
    df = df[["start_date", "price"]]
    df["price"] = pd.to_numeric(df["price"])
    df["start_date"] = pd.to_datetime(df["start_date"])
    df["date"] = df["start_date"].dt.normalize()
    if exclude_dates is not None:
        ex = {pd.Timestamp(d).normalize() for d in exclude_dates}
        df = df[~df["date"].isin(ex)]
    df["step"] = (df["start_date"].dt.hour * 4
                  + df["start_date"].dt.minute // 15).astype(int)
    piv = df.pivot_table(index="date", columns="step", values="price",
                         aggfunc="mean").reindex(columns=range(T))
    piv = piv.dropna(axis=0)
    X = np.asarray(piv, dtype=np.float64)
    days = [str(d.date()) for d in piv.index]
    if filter_above_bvf:
        keep = ((X - BVF) > 0).any(axis=1)
        X = X[keep]
        days = [d for d, k in zip(days, keep) if k]
    return X, days


def load_test_days(csv_path):
    d = pd.read_csv(csv_path)
    ts = pd.to_datetime(d["start_date"])
    d["date"] = ts.dt.normalize()
    d["step"] = (ts.dt.hour * 4 + ts.dt.minute // 15).astype(int)
    piv = d.pivot_table(index="date", columns="step", values="price",
                        aggfunc="mean").reindex(columns=range(T))
    piv = piv.ffill(axis=1).bfill(axis=1).dropna(axis=0)
    return np.asarray(piv, dtype=np.float64), [str(x.date()) for x in piv.index]


def _with_validity(fit, X, BVF, k, max_k=None):
    kk = k
    max_k = max_k or min(len(X), max(2 * k, k + 8))
    while True:
        centers, labels = fit(kk)
        valid = centers.max(axis=1) > BVF
        if valid.sum() >= k:
            break
        if kk >= max_k:
            break
        kk += 1
    freq = np.bincount(labels, minlength=kk) / len(labels)
    keep = sorted((i for i in range(kk) if valid[i]),
                  key=lambda i: -freq[i])[:k]
    f = freq[keep] if len(keep) else freq
    return centers[keep], f / f.sum()


def m_kmeans(X, BVF, k, random_state=1234, **kw):
    from sklearn.cluster import KMeans

    def fit(kk):
        km = KMeans(n_clusters=kk, random_state=random_state, n_init=10).fit(X)
        return km.cluster_centers_, km.labels_

    return _with_validity(fit, X, BVF, k)


def m_kmedoids(X, BVF, k, random_state=1234, **kw):
    from kmedoids import KMedoids

    def fit(kk):
        km = KMedoids(n_clusters=kk, metric="euclidean", method="fasterpam",
                      max_iter=1000, random_state=random_state).fit(X)
        return np.asarray(km.cluster_centers_), km.labels_

    return _with_validity(fit, X, BVF, k)


def _pairwise_window_dist(seqs, dist_fn):
    n = len(seqs)
    D = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            D[i, j] = D[j, i] = float(dist_fn(seqs[i], seqs[j])[0])
    return D


def _pam(D, k, random_state=1234, max_iter=100, cand=None):
    rng = np.random.default_rng(random_state)
    M = D.shape[0]
    pool = np.arange(M) if cand is None else np.asarray(sorted(set(cand)))
    medoids = [int(rng.choice(pool))]
    dmin = D[:, medoids[0]].copy()
    for _ in range(1, k):
        rest = pool[~np.isin(pool, medoids)]
        nxt = int(rest[np.argmax(dmin[rest])])
        medoids.append(nxt)
        dmin = np.minimum(dmin, D[:, nxt])
    assign = np.argmin(D[:, medoids], axis=1)
    cost = float(D[np.arange(M), np.array(medoids)[assign]].sum())
    for _ in range(max_iter):
        best_cost, best_swap = cost, None
        for mi, m in enumerate(medoids):
            for o in pool:
                if o in medoids:
                    continue
                trial = medoids.copy()
                trial[mi] = int(o)
                c = float(D[:, trial].min(axis=1).sum())
                if c + 1e-9 < best_cost:
                    best_cost, best_swap = c, (mi, int(o))
        if best_swap is None:
            break
        mi, o = best_swap
        medoids[mi] = o
        cost = best_cost
    return sorted(medoids)


def m_kmedoids_custom(X, BVF, k, random_state=1234, valid_idx=None,
                      **kw):
    from window_metric import SeqCache, window_distance

    cache = SeqCache(BVF, max_windows=kw.get("max_windows", 3))
    seqs = [cache.get(p) for p in X]
    D = _pairwise_window_dist(seqs, window_distance).astype(float)
    med = _pam(D, k, random_state=random_state, cand=valid_idx)
    return X[np.array(med)], np.ones(k) / k


def m_moments(X, BVF, k, random_state=1234, iters=300, w_prof=1.0, **kw):
    rng = np.random.default_rng(random_state)
    X2, X3 = X ** 2, X ** 3
    cnt = (X > BVF).astype(np.float64)
    rc = cnt.sum(axis=1)

    flat = X.ravel()
    t_prof = X.mean(axis=0)
    t_std = float(flat.std())
    t_skew = float(((flat - flat.mean()) ** 3).mean() / max(t_std, 1e-9) ** 3)
    t_pa = float(cnt.sum() / cnt.size)

    def cost(s1, s2, s3, csum, axis=-1):
        n = k
        mu = (s1 / n).mean(axis=axis)
        var = np.maximum((s2 / n).mean(axis=axis) - mu ** 2, 1e-12)
        m3 = ((s3 / n).mean(axis=axis) - 3 * mu * (s2 / n).mean(axis=axis)
              + 2 * mu ** 3)
        std, skew = np.sqrt(var), m3 / var ** 1.5
        prof = s1 / n
        pa = csum / (n * T)
        d_prof = np.abs(prof - t_prof).sum(axis=axis)
        return (w_prof * d_prof + 3.0 * np.abs(std / t_std - 1.0)
                + 0.5 * np.abs(skew - t_skew) + 10.0 * np.abs(pa - t_pa))

    idx = list(rng.choice(len(X), k, replace=False))
    s1, s2, s3 = X[idx].sum(axis=0), X2[idx].sum(axis=0), X3[idx].sum(axis=0)
    cs = rc[idx].sum()
    for _ in range(iters):
        chosen = set(idx)
        rest = np.array([j for j in range(len(X)) if j not in chosen])
        if len(rest) == 0:
            break
        best_c, best = float(cost(s1, s2, s3, cs)), None
        for p in range(k):
            i = idx[p]
            c = cost(s1 - X[i] + X[rest], s2 - X2[i] + X2[rest],
                     s3 - X3[i] + X3[rest], cs - rc[i] + rc[rest])
            j = int(np.argmin(c))
            if c[j] < best_c - 1e-12:
                best_c, best = float(c[j]), (p, int(rest[j]))
        if best is None:
            break
        p, j = best
        i = idx[p]
        idx[p] = j
        s1 = s1 - X[i] + X[j]
        s2 = s2 - X2[i] + X2[j]
        s3 = s3 - X3[i] + X3[j]
        cs = cs - rc[i] + rc[j]
    sel = np.asarray(idx)
    return X[sel], np.ones(k) / k


def m_moments_milp(X, BVF, k, random_state=1234, w_prof=1.0, w_std=3.0,
                   w_skew=0.5, w_pa=10.0, time_limit=60.0, verbose=False,
                   **kw):
    import gurobipy as gp
    from gurobipy import GRB

    M, Tt = X.shape
    X2 = (X ** 2).sum(axis=1)
    X3 = (X ** 3).sum(axis=1)
    A3 = (np.abs(X) ** 3).sum(axis=1)
    cnt = (X > BVF).sum(axis=1).astype(float)
    t_prof = X.mean(axis=0)
    T_s2 = max(float(X2.mean() * k), 1e-9)
    T_s3 = float(X3.mean() * k)
    S_s3 = max(float(A3.mean() * k), 1e-9)
    T_cs = float(cnt.mean() * k)

    m = gp.Model("moments_milp")
    m.setParam("OutputFlag", 1 if verbose else 0)
    m.setParam("TimeLimit", time_limit)
    b = m.addVars(M, vtype=GRB.BINARY, name="b")
    m.addConstr(gp.quicksum(b[i] for i in range(M)) == k)
    u1 = m.addVars(Tt, lb=0.0, name="u1")
    for t in range(Tt):
        s1 = gp.quicksum(b[i] * float(X[i, t]) for i in range(M))
        m.addConstr(u1[t] >= s1 / k - float(t_prof[t]))
        m.addConstr(u1[t] >= float(t_prof[t]) - s1 / k)
    s2 = gp.quicksum(b[i] * float(X2[i]) for i in range(M))
    u2 = m.addVar(lb=0.0, name="u2")
    m.addConstr(u2 >= (s2 - T_s2) / T_s2)
    m.addConstr(u2 >= (T_s2 - s2) / T_s2)
    s3 = gp.quicksum(b[i] * float(X3[i]) for i in range(M))
    u3 = m.addVar(lb=0.0, name="u3")
    m.addConstr(u3 >= (s3 - T_s3) / S_s3)
    m.addConstr(u3 >= (T_s3 - s3) / S_s3)
    cs = gp.quicksum(b[i] * float(cnt[i]) for i in range(M))
    upa = m.addVar(lb=0.0, name="upa")
    m.addConstr(upa >= cs / (k * Tt) - float(cnt.sum() / cnt.size))
    m.addConstr(upa >= float(cnt.sum() / cnt.size) - cs / (k * Tt))
    m.setObjective(w_prof * gp.quicksum(u1[t] for t in range(Tt))
                   + w_std * u2 + w_skew * u3 + w_pa * upa, GRB.MINIMIZE)
    m.optimize()
    if m.status not in (GRB.OPTIMAL, GRB.TIME_LIMIT, GRB.SUBOPTIMAL):
        raise RuntimeError(f"moments_milp : statut Gurobi {m.status}")
    sel = np.array([i for i in range(M) if b[i].X > 0.5])
    if len(sel) != k:
        order = np.argsort([-b[i].X for i in range(M)])[:k]
        sel = np.sort(np.asarray(order))
    return X[sel], np.ones(k) / k


def _cover_select(Dtc, k, random_state=1234, max_rounds=20):
    M, C = Dtc.shape
    rng = np.random.default_rng(random_state)
    sel, cur = [], np.full(M, np.inf)
    for _ in range(min(k, C)):
        best, best_gain = None, -1.0
        for c in range(C):
            if c in sel:
                continue
            gain = float(np.maximum(cur - Dtc[:, c], 0.0).sum())
            gain *= rng.uniform(0.9, 1.1)
            if gain > best_gain:
                best, best_gain = c, gain
        sel.append(best)
        cur = np.minimum(cur, Dtc[:, best])
    base = float(Dtc[:, sel].min(axis=1).sum())
    for _ in range(max_rounds):
        improved = False
        for a in range(len(sel)):
            for c in range(C):
                if c in sel:
                    continue
                trial = sel.copy()
                trial[a] = c
                v = float(Dtc[:, trial].min(axis=1).sum())
                if v + 1e-9 < base:
                    sel, base, improved = trial, v, True
        if not improved:
            break
    return sorted(sel)


def m_da_scaled(X, BVF, k, random_state=1234, beta_min=0.1, beta_max=3.0,
                beta_step=0.05, preheat=2, **kw):
    from window_metric import SeqCache, CURTAIL

    cache = SeqCache(BVF, preheat,
                     max_windows=kw.get("max_windows", 3))
    base = X.mean(axis=0)
    mu = float(base.mean())
    cand_p, cand_s, cand_b = [], [], []
    b = beta_min
    while b <= beta_max + 1e-12:
        p = mu + float(b) * (base - mu)
        s = cache.get(p)
        if int((s == CURTAIL).sum()) >= 1:
            cand_p.append(p)
            cand_s.append(s)
            cand_b.append(round(float(b), 4))
        b += beta_step
    ref = [cache.get(p) for p in X]
    A = np.asarray(cand_s, dtype=np.int8)[None, :, :]
    B = np.asarray(ref, dtype=np.int8)[:, None, :]
    Dtc = np.not_equal(B, A).sum(axis=2).astype(float)
    sel = _cover_select(Dtc, k, random_state=random_state)
    return (np.asarray([cand_p[c] for c in sel]),
            np.ones(len(sel)) / len(sel))


def m_sample(X, BVF, k, random_state=1234, **kw):
    rng = np.random.default_rng(random_state)
    sel = rng.choice(len(X), k, replace=False)
    return X[sel], np.ones(k) / k


def m_milp_scen(X, BVF, k, random_state=1234, verbose=False, **kw):
    from MILP_scen_gen import getOptScenarios

    S, _ = getOptScenarios(np.asarray(X, dtype=float), BVF, k,
                           verbose=verbose,
                           max_windows=kw.get("max_windows", 3))
    return np.asarray(S, dtype=float), np.ones(len(S)) / len(S)


def _nb_runs(seq, attr):
    n, prev = 0, None
    for v in seq:
        if v == attr and prev != attr:
            n += 1
        prev = v
    return n


METHODS = {
    "kmeans": m_kmeans,
    "kmedoids": m_kmedoids,
    "kmedoids_custom": m_kmedoids_custom,
    "moments": m_moments,
    "moments_milp": m_moments_milp,
    "da_scaled": m_da_scaled,
    "sample": m_sample,
    "milp_scen": m_milp_scen,
}

LABELS = {
    "kmeans": "k-means (VQ/Lloyd)",
    "kmedoids": "k-medoids (Wasserstein)",
    "kmedoids_custom": "k-medoids custom fenetres",
    "moments": "Moment matching",
    "moments_milp": "Moment matching MILP",
    "da_scaled": "DA scaled beta",
    "sample": "Sample-and-evaluate",
    "milp_scen": "Selection MILP (p-median)",
}

ATTRS = {"curtail": 0, "preheat": 1, "confort": -1}
