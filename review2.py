"""Post hoc analyses added after review, part 2: sleep, valuation, cohort description. python review2.py <cache> <resdir>"""
import sys, json

from run_h3 import *
import run_h2 as R2
O = {}
# ---- sleep
T = R2.table(); S_ = T[T.stage == "stages"].copy(); P, X = R0.build()
def night(r):
    p = P[r.pid]; m = r.night + pd.Timedelta(days=1); k = (p.idx >= m) & (p.idx < m + pd.Timedelta(hours=6)); g = p.g[k]; al = p.idx[[e[0] for e in p.ep]] if p.ep else p.idx[:0]
    h = al[(al >= m) & (al < m + pd.Timedelta(hours=6))].hour
    return pd.Series(dict(early=int((h < 3).any()), late=int((h >= 3).any()), below=15. * (g < 70).sum(), depth=max(0., 70 - np.nanmin(g)) if (~np.isnan(g)).any() else np.nan))
S_ = pd.concat([S_, S_.apply(night, axis=1)], axis=1); S_.loc[S_.hypo.isna(), ["early", "late", "below", "depth"]] = np.nan; S_["below30"] = S_.below / 30; S_["depth10"] = S_.depth / 10
def two(d, xs, y="waso"):
    d = d.dropna(subset=[y] + xs).copy(); f = y + " ~ weekend"
    for x in xs: d[x + "_b"] = d.groupby("pid")[x].transform("mean"); d[x + "_w"] = d[x] - d[x + "_b"]; f += f" + {x}_w + {x}_b"
    r = R2.smf.mixedlm(f, d, groups="pid").fit(); c = r.conf_int(); o = {x: dict(est=r.params[x + "_w"], lo=c.loc[x + "_w", 0], hi=c.loc[x + "_w", 1], p=r.pvalues[x + "_w"], n=len(d), n_exp=int((d[x] > 0).sum())) for x in xs}
    return o
O["earlylate"] = two(S_, ["early", "late"]); O["earlylate_no27"] = two(S_[S_.pid != "0027"], ["early", "late"]); O["earlylate_eff"] = two(S_, ["early", "late"], "eff")
O["dose"] = {**two(S_, ["below30"]), **two(S_, ["depth10"])}
e = S_.dropna(subset=["waso", "hypo"]); O["n27"] = (int((e.pid == "0027").sum()), len(e), int(((e.pid == "0027") & (e.hypo == 1)).sum())); O["no_hypo_pts"] = [i for i, v in e.groupby("pid").hypo.nunique().items() if v < 2]; O["hypo_only"] = {i: float(e[e.pid == i].hypo.mean()) for i in O["no_hypo_pts"]}
fl = dict(all_nights=len(T), sleep_record=int((T.sleep == 1).sum())); k = T[T.sleep == 1]; fl["not3h"] = int(k.tst.isna().sum()); k = k[k.tst.notna()]; fl["nostages"] = int((k.stage != "stages").sum()); k = k[k.stage == "stages"]; fl["lowcgm"] = int(k.hypo.isna().sum()); k = k[k.hypo.notna()]; fl["nowaso"] = int(k.waso.isna().sum()); fl["final"] = int(k.waso.notna().sum()); O["flow_nights"] = fl
# ---- valuation
f = pickle.load(open(res + "/main.pkl", "rb")); S = strat(P, f, ids); N = {k: counts(S, k) for k in ("none", "T70", "T80", "trend", "cgm", "multi")}; EL1 = np.mean([len(P[i].on) / P[i].days * 365 for i in P]); V = {c: v_event(C[c], BASE, EL1) for c in C}
pairs = (("multi", "T80"), ("cgm", "T80"), ("trend", "T80"), ("multi", "cgm"), ("multi", "trend")); O["eur"] = {f"{a}_vs_{b}": {c: boot(nbm(N[a], .5, .1, V[c]) - nbm(N[b], .5, .1, V[c])) for c in C} for a, b in pairs}; O["ev"] = {f"{a}_vs_{b}": boot(nb(N[a], .5, .1) - nb(N[b], .5, .1)) for a, b in pairs}
d = (N["multi"] - N["T80"]).mean(0); O["delta"] = d.tolist(); O["split"] = {c: dict(tp=float(.5 * (d[:2] @ V[c])), fp=float(.1 * (d[2:] @ V[c])), cfa_day=.1 * V[c][0], cfa_night=.1 * V[c][1], cfa_mean=float(.1 * (d[2:] @ V[c]) / d[2:].sum())) for c in C}
O["cfa_qaly"] = float(.1 * (N["multi"].mean(0)[2:] @ V["PL"]) / N["multi"].mean(0)[2:].sum() / C["PL"]["wtp"]); ep = np.array([[(len(P[i].on) - P[i].night[P[i].on].sum()), P[i].night[P[i].on].sum()] for i in ids]) / np.array([P[i].days for i in ids])[:, None] * 365
U = lambda x: .0141 * np.maximum(x[:, 0], 0) ** .3393 + .0221 * np.maximum(x[:, 1], 0) ** .3277
O["posthoc"] = {}
for q in (1., .39):
    L = {k: U(q * (ep - .5 * N[k][:, :2] + .1 * N[k][:, 2:])) for k in N}; O["posthoc"][str(q)] = {f"{a}_vs_{b}": {c: boot((L[b] - L[a]) * C[c]["wtp"]) for c in C} for a, b in pairs}
# post hoc with the cost of a false alert separated from the value of an episode
L0 = {k: U(.39 * (ep - .5 * N[k][:, :2])) for k in N}; FP = {k: N[k][:, 2:].sum(1) for k in N}; O["sep"] = {}
for c in C:
    o = {}
    for a, b in pairs:
        g = (L0[b] - L0[a]) * C[c]["wtp"]; df = FP[a] - FP[b]; o[f"{a}_vs_{b}"] = dict(gain_tp=boot(g), dfp=float(df.mean()), breakeven=float(g.mean() / df.mean()), at={str(z): boot(g - z * df) for z in (0, .1, .25, .5, 1, 2, 5)})
    o["vs_none_breakeven"] = {k: float(((L0["none"] - L0[k]) * C[c]["wtp"]).mean() / FP[k].mean()) for k in ("T80", "trend", "cgm", "multi")}; O["sep"][c] = o
O["cfa_posthoc"] = {c: float(((U(.39 * (ep - .5 * N["multi"][:, :2])) - U(.39 * (ep - .5 * N["multi"][:, :2] + .1 * N["multi"][:, 2:]))) * -C[c]["wtp"]).mean() / FP["multi"].mean()) for c in C}
gr = np.linspace(.01, .5, 9801); m = {k: np.array([nb(N[k], .5, q).mean() for q in gr]) for k in ("T70", "T80", "trend", "cgm", "multi")}; x = lambda a, b: float(gr[np.argmax(m[a] < m[b])])
O["cross"] = dict(T80_T70=x("T80", "T70"), multi_T70=x("multi", "T70"), cgm_T70=x("cgm", "T70"), trend_T70=x("trend", "T70"), multi_T80=x("multi", "T80"), cgm_T80=x("cgm", "T80"), at=dict((str(q), {k: float(nb(N[k], .5, q).mean()) for k in m}) for q in (.2, .25)))
O["cost_share"] = {c: dict(prod=float(BASE["rsev"] / EL1 * (SHARE * LD).sum() * C[c]["day"]), direct=float(BASE["rsev"] / EL1 * (SHARE * C[c]["cost"]).sum()), qaly_day=.004 * C[c]["wtp"]) for c in C}
# ---- cohort
co = {}
for i in P:
    p = P[i]; g = p.g[~np.isnan(p.g)]; G = D[i]["G"]; v = p.valid; car = D[i]["carb"]
    co[i] = dict(days=p.days, span=(D[i]["end"] - D[i]["start"]).total_seconds() / 86400, cov=100 * np.mean(~np.isnan(p.g)), ep=len(p.on), eprate=len(p.on) / p.days * 365, tir=100 * np.mean((g >= 70) & (g <= 180)), tbr=100 * np.mean(g < 70), tbr54=100 * np.mean(g < 54), tar=100 * np.mean(g > 180), mean=g.mean(), cv=100 * g.std(ddof=1) / g.mean(), miss_hr=100 * G.hr_dev[v].isna().mean(), miss_wear=100 * G.steps30[v].isna().mean(), nbol=D[i]["n_bol"] / D[i]["G"].shape[0] * 96, ncarb=len(car) / D[i]["G"].shape[0] * 96, allep=len(p.ep), therapy=D[i]["therapy"], insulin=D[i]["insulin"], nights=int((e.pid == i).sum()))
P2, _ = R0.build(thr=54.); 
for i in P2: co[i]["ep54"] = len(P2[i].on)
O["cohort"] = co
json.dump(O, open(res + "/review2.json", "w"), indent=1, default=float)
for k, v in O.items():
    if k == "cohort": print(pd.DataFrame(v).T.to_string())
    else: print(k, json.dumps(v, default=float)[:3000])
