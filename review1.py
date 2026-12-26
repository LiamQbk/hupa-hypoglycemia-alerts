"""Post hoc analyses added after review, part 1: detection and models. python review1.py <cache> <resdir>"""
import sys, json
from run_h3 import *
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from scipy import stats
P, X = R0.build(); F = {k: pickle.load(open(f"{res}/{k}.pkl", "rb")) for k in ("main", "gb")}; O = {}
f = F["main"]; S = strat(P, f, ids); n_ep = np.array([len(P[i].on) for i in ids]); dy = np.array([P[i].days for i in ids])
q = lambda x: [float(v) for v in np.percentile(x, [50, 25, 75, 0, 100])]
# 1. sensitivity at a fixed held-out false-alert rate, and partial area (common shift of the cut-off; rates averaged over patients)
tr30 = {i: P[i].g + 2 * (P[i].g - lag(pd.Series(P[i].g), 1).values) for i in ids}
def curve(raws):
    fa, se = [], []
    for r in raws:
        s = [P[i].score(r(i)) for i in ids]; fa.append([a["fa"] / a["days"] for a in s]); se.append([a["tp"] / a["n_ep"] for a in s])
    return np.array(fa), np.array(se)
mt = np.geomspace(.15, 200, 90); K = {}
for k in ("main", "gb"):
    for m in ("cgm", "multi"):
        r = F[k]; lo = lambda p: np.log(np.clip(p, 1e-9, 1 - 1e-9) / (1 - np.clip(p, 1e-9, 1 - 1e-9)))
        K[(k, m)] = curve([lambda i, d=d: lo(r[(m, i)]["p"]) > lo(r[(m, i)]["th"]) + d for d in np.linspace(-3.5, 6, 100)])
K[("main", "trend")] = curve([lambda i, t=t: tr30[i] < t for t in np.arange(40, 101, 1.)][::-1])
K[("main", "thr")] = curve([lambda i, t=t: P[i].g < t for t in np.arange(70, 101, 1.)][::-1])
xs = np.linspace(0, 3, 121)
def at(k, w, x):
    fa, se = K[k]; a, b = fa @ w, se @ w; o = np.argsort(a, kind="stable"); return np.interp(x, np.r_[0, a[o]], np.r_[0, np.maximum.accumulate(b[o])])
w0 = np.full(17, 1 / 17); rg = np.random.default_rng(11); W = np.array([np.bincount(rg.integers(0, 17, 17), minlength=17) / 17 for _ in range(2000)])
O["fixedfa"] = {}
for k in K:
    e = at(k, w0, xs); O["fixedfa"]["_".join(k)] = {**{str(x): 100 * float(np.interp(x, xs, e)) for x in (.5, 1, 1.5, 2, 2.5)}, "pauc3": 100 * float(np.trapezoid(e, xs) / 3)}
for nm, a, b in (("lr", ("main", "multi"), ("main", "cgm")), ("gb", ("gb", "multi"), ("gb", "cgm")), ("cgm_trend", ("main", "cgm"), ("main", "trend")), ("multi_trend", ("main", "multi"), ("main", "trend"))):
    d = at(a, w0, xs) - at(b, w0, xs); Dd = np.array([at(a, w, xs) - at(b, w, xs) for w in W]); o = {}
    for x in (.5, 1, 1.5, 2, 2.5): j = int(round(x / 3 * 120)); o[str(x)] = [100 * float(d[j]), *(100 * np.quantile(Dd[:, j], [.025, .975])).tolist()]
    pa = np.trapezoid(Dd, xs, axis=1) / 3; o["pauc3"] = [100 * float(np.trapezoid(d, xs) / 3), *(100 * np.quantile(pa, [.025, .975])).tolist()]; O["fixedfa"]["diff_" + nm] = o
# 2. step-level discrimination and calibration
O["step"] = {}; cal = {}
for k in F:
    for m in ("cgm", "multi"):
        R = []; pp, yy, ww = [], [], []
        for i in ids:
            t = P[i].train; p_, y_ = F[k][(m, i)]["p"][t], P[i].y[t]; R.append((roc_auc_score(y_, p_), average_precision_score(y_, p_), brier_score_loss(y_, p_), y_.mean(), y_.mean() * (1 - y_.mean()))); pp.append(p_); yy.append(y_); ww.append(np.full(len(y_), 1 / len(y_)))
        R = np.array(R); pp, yy, ww = map(np.concatenate, (pp, yy, ww)); z = np.log(np.clip(pp, 1e-7, 1 - 1e-7) / (1 - np.clip(pp, 1e-7, 1 - 1e-7))); lr = LogisticRegression(C=1e6).fit(z[:, None], yy, sample_weight=ww * len(ww) / ww.sum())
        O["step"][f"{k}_{m}"] = dict(auc=R[:, 0].mean(), ap=R[:, 1].mean(), brier=R[:, 2].mean(), prev=R[:, 3].mean(), brier_null=R[:, 4].mean(), slope=float(lr.coef_[0, 0]), icpt=float(lr.intercept_[0]), auc_pp=R[:, 0].tolist())
        ed = np.array([0, .005, .01, .02, .05, .1, .2, .4, .6, .8, 1.0001]); b = np.digitize(pp, ed) - 1; cal[f"{k}_{m}"] = [(float(np.average(pp[b == j], weights=ww[b == j])), float(np.average(yy[b == j], weights=ww[b == j])), int((b == j).sum())) for j in range(len(ed) - 1) if (b == j).sum() > 30]
O["calbins"] = cal
for k in F: a, b = np.array(O["step"][f"{k}_multi"]["auc_pp"]), np.array(O["step"][f"{k}_cgm"]["auc_pp"]); O["step"][f"{k}_diff"] = boot(a - b)
# 3. gradient boosting: operating point, net benefit, permutation importance by group (held-out patients)
Sg = strat(P, F["gb"], ids); Ng = {k: counts(Sg, k) for k in ("T80", "trend", "cgm", "multi")}; Eg = {k: nb(Ng[k], .5, .1) for k in Ng}; N = {k: counts(S, k) for k in ("T70", "T80", "trend", "cgm", "multi")}; E = {k: nb(N[k], .5, .1) for k in N}
O["gb"] = dict(nb={k: boot(Eg[k]) for k in Eg}, multi_cgm=boot(Eg["multi"] - Eg["cgm"]), multi_T80=boot(Eg["multi"] - Eg["T80"]), gbmulti_lrcgm=boot(Eg["multi"] - E["cgm"]), gbmulti_lrcgm_det=boot([100 * (Sg["multi"][i]["tp"] - S["cgm"][i]["tp"]) / S["cgm"][i]["n_ep"] for i in ids]), gbmulti_lrcgm_fa=boot([Sg["multi"][i]["fa"] / dy[j] - S["cgm"][i]["fa"] / dy[j] for j, i in enumerate(ids)]), gbmulti_trend=boot(Eg["multi"] - E["trend"]))
GR = {"Glucose level and trend": ["g", "d15", "d30", "d60", "m2h", "sd2h"], "Time of day": ["sin", "cos"], "Heart rate": ["hr_dev", "hr_d15", "miss_base"], "Steps and calories": ["steps30", "steps60", "cal30", "miss_wear"], "Insulin on board, last bolus": ["iob", "t_bolus"], "Carbohydrates on board, last meal": ["cob", "t_meal"]}
O["perm"] = {}
for k in F:
    for gn, cols in GR.items():
        dd = []
        for i in ids:
            t = np.flatnonzero(P[i].train); x = X[i][MULTI].iloc[t].copy(); md = F[k][("multi", i)]["model"]; a0 = roc_auc_score(P[i].y[t], md.p(x.values)); v = []
            for r in range(3):
                x2 = x.copy(); pm = np.random.default_rng(r).permutation(len(t)); x2[cols] = x[cols].values[pm]; v.append(a0 - roc_auc_score(P[i].y[t], md.p(x2.values)))
            dd.append(np.mean(v))
        O["perm"][f"{k}|{gn}"] = float(np.mean(dd))
# 4. heterogeneity and influence
for nm, a, b in (("multi_cgm", "multi", "cgm"), ("multi_T80", "multi", "T80")):
    d = E[a] - E[b]; loo = [(np.delete(d, j).mean(), ids[j]) for j in range(17)]; k3 = np.argsort(-abs(d))[:3]; O["infl_" + nm] = dict(med=q(d), loo_min=min(loo), loo_max=max(loo), top3=[ids[j] for j in k3], wo_top3=boot(np.delete(d, k3)), wilcoxon=float(stats.wilcoxon(d).pvalue), share_loss_0006_0022_0025=float(sum(d[ids.index(i)] for i in ("0006", "0022", "0025")) / d.sum()))


O["corr"] = {}
tbr = np.array([100 * np.nanmean(P[i].g[~np.isnan(P[i].g)] < 70) for i in ids]); cv = np.array([100 * np.nanstd(P[i].g, ddof=1) / np.nanmean(P[i].g) for i in ids]); miss = np.array([100 * D[i]["G"].steps30[P[i].valid].isna().mean() for i in ids])
for nm, v in (("TBR", tbr), ("CV", cv), ("Record length, days", dy), ("Episodes per year", n_ep / dy * 365), ("Tracker not worn, %", miss)):
    O["corr"][nm] = {k: [float(x) for x in stats.spearmanr(v, E["multi"] - E[k])] for k in ("T80", "cgm")}
O["pp"] = {i: dict(days=float(dy[j]), miss=float(miss[j]), dT80=float(E["multi"][j] - E["T80"][j]), dcgm=float(E["multi"][j] - E["cgm"][j]), fa_multi=float(N["multi"][j, 2:].sum() / 365), fa_cgm=float(N["cgm"][j, 2:].sum() / 365), fa80=float(N["T80"][j, 2:].sum() / 365), det_multi=S["multi"][i]["tp"] / n_ep[j], det_cgm=S["cgm"][i]["tp"] / n_ep[j], n=int(n_ep[j]), bol=D[i]["n_bol"] / dy[j], carb=len(D[i]["carb"]) / dy[j]) for j, i in enumerate(ids)}
# 5. single readings < 70 as neutral
def neutral_version(p):
    c = Pat(p.g, p.idx); inep = np.zeros(len(c.g), bool)
    for a, b, ok in c.ep: inep[a:b + 1] = True
    single = np.flatnonzero((c.g < 70) & ~inep); nx = np.zeros(len(c.g), bool)
    for a in single: nx[max(0, a - 3):a] = True
    c.neutral = c.neutral | (nx & ~c.y); return c, len(single)
Pn = {i: neutral_version(P[i]) for i in P}; O["n_single"] = sum(Pn[i][1] for i in ids); Pn = {i: Pn[i][0] for i in Pn}
base = {k: sum(S[k][i]["fa"] for i in ids) for k in S}; Q = {}
for m, cols in (("cgm", CGM), ("multi", MULTI)):
    for i in ids:
        tr = [j for j in ids if j != i]; pt = predict(f[(m, i)]["model"], P, X, tr, cols); Q[(m, i)] = dict(p=f[(m, i)]["p"], th=cut(pt, Pn, tr, ref_rate(Pn, tr)))
Sn = strat(Pn, Q, ids); Nn = {k: counts(Sn, k) for k in ("T80", "trend", "cgm", "multi")}; En = {k: nb(Nn[k], .5, .1) for k in Nn}
O["single"] = dict(share_fa_removed={k: 1 - sum(strat(Pn, f, ids)[k][i]["fa"] for i in ids) / base[k] for k in ("T80", "trend", "cgm", "multi")}, det={k: float(np.mean([100 * Sn[k][i]["tp"] / Sn[k][i]["n_ep"] for i in ids])) for k in Nn}, fa={k: float(np.mean([Sn[k][i]["fa"] / dy[j] for j, i in enumerate(ids)])) for k in Nn}, nb={k: float(En[k].mean()) for k in En}, H1=boot([100 * (Sn["multi"][i]["tp"] - Sn["cgm"][i]["tp"]) / n_ep[j] for j, i in enumerate(ids)]), multi_T80=boot(En["multi"] - En["T80"]), multi_cgm=boot(En["multi"] - En["cgm"]))
# 6. why a 70 mg/dL rule can have lead >= 15 min: reading before onset
t70 = [(i, o, l) for i in ids for o, l in zip(P[i].on, S["T70"][i]["lead"]) if l >= 15]; O["t70"] = dict(n=len(t70), eq70=int(sum(any(P[i].g[o - int(l // 15)] == 70 for _ in [0]) for i, o, l in t70)), lead_reading=[float(P[i].g[o - int(l // 15)]) for i, o, l in t70])
# 7. trend rule on the 5-min Dexcom record
d = D["0027"]; x = d["dex"]; ix = pd.date_range(x.t.min().ceil("5min"), x.t.max().floor("5min"), freq="5min"); g = pd.Series(x.g.clip(40, 500).values, index=pd.DatetimeIndex(x.t).ceil("5min")); g = g[~g.index.duplicated(keep="last")].reindex(ix); Pd = Pat(g, ix, step=5); r5 = np.full(len(g), np.nan)
sl = lambda n: g.rolling(n + 1, min_periods=n + 1).apply(lambda v: np.polyfit(np.arange(n + 1) * 5., v, 1)[0], raw=True)
rules = {"T80": g < 80, "trend, readings 5 min apart": g + 6 * (g - lag(g, 1)) < 70, "trend, readings 15 min apart": g + 2 * (g - lag(g, 3)) < 70, "trend, regression over 15 min": g + 30 * sl(3) < 70}
O["dex"] = {k: (lambda s: dict(tp=s["tp"], n=s["n_ep"], fa=s["fa"] / s["days"], days=s["days"]))(Pd.score(v.fillna(False).values)) for k, v in rules.items()}
O["dex"]["libre_0027_trend"] = dict(tp=S["trend"]["0027"]["tp"], n=S["trend"]["0027"]["n_ep"], fa=S["trend"]["0027"]["fa"] / S["trend"]["0027"]["days"])
# 8. level 2 numbers
P2, X2 = R0.build(thr=54.); r2 = pickle.load(open(res + "/level2.pkl", "rb")); S2 = strat(P2, r2, ids, (54, 64)); O["lev2"] = dict(n=sum(len(P2[i].on) for i in ids), n_all=sum(len(P2[i].on) for i in P2), pts=sum(len(P2[i].on) > 0 for i in ids), pp={i: (S2["multi"][i]["tp"], S2["cgm"][i]["tp"], S2["cgm"][i]["n_ep"]) for i in ids if S2["cgm"][i]["n_ep"]}, pooled={k: sum(S2[k][i]["tp"] for i in ids) for k in ("cgm", "multi", "trend", "T64")}, trend_det=float(np.mean([100 * S2["trend"][i]["tp"] / S2["trend"][i]["n_ep"] for i in ids if S2["trend"][i]["n_ep"]])),
   lev1_model=float(np.mean([100 * np.mean([P[i].alerts(f[("cgm", i)]["p"] > f[("cgm", i)]["th"])[max(0, o - 12):o - 0].any() for o in P2[i].on]) for i in ids if len(P2[i].on)])))
json.dump(O, open(res + "/review1.json", "w"), indent=1, default=float)
c = {k: v for k, v in O.items() if k not in ("calbins",)}
for k, v in c.items(): print(k, json.dumps(v, default=lambda z: float(z))[:2600])
