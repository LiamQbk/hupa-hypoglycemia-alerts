"""Shared definitions: episodes, features, alert evaluation, LOPO models (preregistration items 12, 14, 16, 19)."""
import glob, os, pickle, warnings
import numpy as np, pandas as pd
from numba import njit
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
warnings.filterwarnings("ignore")
PUMP = ["0001","0002","0003","0004","0005","0006","0007","0016","0022","0025"]; MDI = ["0014","0017","0023","0024","0026","0027","0028"]
H1SET = PUMP + MDI
CGM = ["g","d15","d30","d60","m2h","sd2h","sin","cos"]
WEAR = ["hr_dev","hr_d15","steps30","steps60","cal30"]; INS = ["iob","cob","t_bolus","t_meal"]
CS = [1e-3, 1e-2, 1e-1, 1.0]           # L2 grid (inverse strength on standardised features)

def load(cache):
    return {os.path.basename(f)[4:8]: pickle.load(open(f, "rb")) for f in sorted(glob.glob(os.path.join(cache, "HUPA*.pkl")))}

@njit(cache=True)
def episodes(g, thr, step, maxgap=30, need=2):
    """-> list of (onset index, end index, ok). need = consecutive readings to open/close; ok=False if a gap > 30 min touches it."""
    n = len(g); out = []; idx = np.flatnonzero(~np.isnan(g)); k = 0; m = len(idx); mg = maxgap // step
    while k < m:
        if g[idx[k]] < thr:
            j = k; run = 1
            while run < need and j + 1 < m and g[idx[j+1]] < thr and idx[j+1] - idx[j] <= mg: j += 1; run += 1
            if run >= need:
                ok = k > 0 and idx[k] - idx[k-1] <= mg
                hi = 0; e = j; closed = False
                while e + 1 < m:
                    if idx[e+1] - idx[e] > mg: ok = False; break
                    e += 1
                    if g[idx[e]] >= thr: hi += 1
                    else: hi = 0
                    if hi >= need: closed = True; break
                if not closed and e + 1 >= m: ok = False
                out.append((idx[k], idx[e], ok)); k = e + 1; continue
        k += 1
    return out

@njit(cache=True)
def fire(raw, valid, refr):
    """raw alert condition -> alerts after a 30-min refractory period."""
    a = np.zeros(len(raw), np.bool_); last = -10**9
    for i in np.flatnonzero(raw & valid):
        if i - last >= refr: a[i] = True; last = i
    return a

class Pat:
    """One patient on a regular grid (step minutes) with episode bookkeeping."""
    def __init__(s, g, index, step=15, thr=70.0, hor=45):
        s.g = np.asarray(g, float); s.idx = index; s.step = step; s.thr = thr; n = len(s.g)
        need = 2 if step == 15 else 3
        s.ep = [e for e in episodes(s.g, thr, step, need=need)]
        have = ~np.isnan(s.g); cs = np.concatenate([[0], np.cumsum(have)])
        w = 30 // step; lo = np.maximum(np.arange(n) - w, 0); s.valid = have & (cs[np.arange(n) + 1] - cs[lo] >= 2)
        s.w = hor // step; hi = np.minimum(np.arange(n) + s.w + 1, n); s.fut = cs[hi] - cs[np.arange(n) + 1] > 0
        s.on = np.array([e[0] for e in s.ep if e[2]], int)
        y = np.zeros(n, bool); neu = np.zeros(n, bool)
        for a, b, ok in s.ep:
            (y if ok else neu)[max(0, a - s.w):a] = True
        s.y = y & s.valid; s.neutral = neu | ~s.fut | (s.g < thr)
        s.hour = index.hour.values; s.night = s.hour < 6; s.days = s.valid.sum() * step / 1440
        s.train = s.valid & ~s.neutral
    def alerts(s, raw): return fire(np.asarray(raw, bool), s.valid, 30 // s.step)
    def fa(s, raw):
        a = s.alerts(raw); return int((a & ~s.y & ~s.neutral).sum())
    def score(s, raw):
        a = s.alerts(raw); f = a & ~s.y & ~s.neutral
        lead = np.array([(lambda q: (s.w - q[0]) * s.step if len(q) else np.nan)(np.flatnonzero(a[o - s.w:o + 1])) if o >= s.w else np.nan for o in s.on], float)
        nt = s.night[s.on] if len(s.on) else np.zeros(0, bool); d15 = lead >= 15
        return dict(n_ep=len(s.on), n_ep_n=int(nt.sum()), tp=int(d15.sum()), tp_n=int((d15 & nt).sum()), det0=int((lead >= 0).sum()),
                    fa=int(f.sum()), fa_n=int((f & s.night).sum()), n_al=int(a.sum()), days=s.days, lead=lead,
                    ta=int((a & s.y & ~s.neutral).sum()))

def lag(g, k):
    """value k steps back; if missing, the oldest reading available inside that window."""
    r = g.shift(k)
    for j in range(k - 1, 0, -1): r = r.fillna(g.shift(j))
    return r.fillna(g)

def features(G, step=15, iob="iob4", carbf=1.0):
    q = 15 // step; g = G.g; X = pd.DataFrame(index=G.index)
    X["g"] = g
    for m in (15, 30, 60): X[f"d{m}"] = g - lag(g, m // step)
    X["m2h"] = g.rolling(120 // step, min_periods=2).mean(); X["sd2h"] = g.rolling(120 // step, min_periods=2).std()
    h = X.index.hour + X.index.minute / 60; X["sin"], X["cos"] = np.sin(2*np.pi*h/24), np.cos(2*np.pi*h/24)
    for c in WEAR: X[c] = G[c].values
    X["miss_wear"] = G["steps30"].isna().astype(float).values; X["miss_base"] = G["hr_dev"].isna().astype(float).values
    for c in WEAR: X[c] = X[c].fillna(X[c].median()).fillna(0.0)
    X["iob"] = G[iob].values; X["cob"] = G["cob"].values * carbf; X["t_bolus"] = G["t_bolus"].values; X["t_meal"] = G["t_meal"].values
    return X
MULTI = CGM + WEAR + ["miss_wear", "miss_base"] + INS

class LR:
    def __init__(s, C): s.C = C
    def fit(s, X, y, w):
        s.m = np.average(X, axis=0, weights=w); s.s = np.sqrt(np.average((X - s.m)**2, axis=0, weights=w)); s.s[s.s < 1e-9] = 1
        s.f = LogisticRegression(C=s.C, max_iter=300, tol=1e-5).fit((X - s.m) / s.s, y, sample_weight=w); return s
    def p(s, X): return s.f.predict_proba((X - s.m) / s.s)[:, 1]
class GB:
    def __init__(s, C=None): pass
    def fit(s, X, y, w):
        s.f = HistGradientBoostingClassifier(max_iter=150, learning_rate=.05, max_leaf_nodes=8, min_samples_leaf=100, l2_regularization=10, early_stopping=False, random_state=1).fit(X, y, sample_weight=w); return s
    def p(s, X): return s.f.predict_proba(X)[:, 1]

def cut(prob, P, ids, target, pooled=True):
    """probability cut-off whose false alerts per day on the given patients equal target (bisection on quantiles)."""
    allp = np.sort(np.concatenate([prob[i][P[i].train] for i in ids])); D = sum(P[i].days for i in ids)
    def rate(c):
        f = [P[i].fa(prob[i] > c) for i in ids]
        return sum(f) / D if pooled else np.mean([a / P[i].days for a, i in zip(f, ids)])
    lo, hi = 0, len(allp) - 1                       # rate(lo) high, rate(hi) low; start from the alarm-dense end
    lo = int(len(allp) * .5)
    for _ in range(16):
        mid = (lo + hi) // 2
        if rate(allp[mid]) > target: lo = mid
        else: hi = mid
    return allp[hi]
def ref_rate(P, ids, thr=80, pooled=True):
    f = [P[i].fa(P[i].g < thr) for i in ids]
    return sum(f) / sum(P[i].days for i in ids) if pooled else np.mean([a / P[i].days for a, i in zip(f, ids)])

def fit_on(M, P, X, ids, cols, C):
    xs, ys, ws = [], [], []
    for i in ids:
        t = P[i].train; xs.append(X[i][cols].values[t]); ys.append(P[i].y[t]); ws.append(np.full(t.sum(), 1.0 / t.sum()))
    w = np.concatenate(ws); return M(C).fit(np.concatenate(xs), np.concatenate(ys), w * len(w) / w.sum())
def predict(m, P, X, ids, cols):
    out = {}
    for i in ids:
        v = P[i].valid; q = np.zeros(len(v)); q[v] = m.p(X[i][cols].values[v]); out[i] = q
    return out
def metric(P, prob, c, ids):
    s = [P[i].score(prob[i] > c) for i in ids]; r = [a["tp"] / a["n_ep"] for a in s if a["n_ep"]]
    return np.mean(r) if r else np.nan

def fold(args):
    """one outer fold: choose C by inner LOPO, fit, set cut-off on training patients, return held-out probabilities."""
    P, X, ids, test, cols, kind, pooled, thr_ref, Cfix = args
    tr = [i for i in ids if i != test]; M = LR if kind == "lr" else GB; tgt = ref_rate(P, tr, thr_ref, pooled)
    C = Cfix
    if kind == "lr" and C is None:
        sc = []
        for c in CS:
            pr = {}
            for j in tr: pr.update(predict(fit_on(M, P, X, [k for k in tr if k != j], cols, c), P, X, [j], cols))
            sc.append(metric(P, pr, cut(pr, P, tr, tgt, pooled), tr))
        C = CS[int(np.nanargmax(np.round(sc, 4)))]
    m = fit_on(M, P, X, tr, cols, C); pt = predict(m, P, X, tr, cols); th = cut(pt, P, tr, tgt, pooled)
    ep = sum(int(P[i].y.sum()) for i in tr)
    co = m.f.coef_[0] if kind == "lr" else None
    return test, predict(m, P, X, [test], cols)[test], th, C, ep, co, m
