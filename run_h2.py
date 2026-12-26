"""H2: sleep and behaviour after nocturnal hypoglycaemia. python run_h2.py <cache> <out.json>"""
import sys, json
from scipy import optimize, special, stats
import statsmodels.formula.api as smf
from core import *
D = load(sys.argv[1]); DAY = pd.Timedelta(days=1)

def table(gap=90, thr=70., dstcut=False, stages_only=True, trunc=False):
    R = []
    for i, d in D.items():
        G = d["G"]; P = Pat(G.g, G.index, thr=thr); on = G.index[P.on]; allon = G.index[[e[0] for e in P.ep]] if P.ep else on
        N = d["nights"][gap]
        if not len(N): continue
        N = N.set_index("night_of"); nights = pd.date_range(N.index.min(), N.index.max())
        sc = d["scans"]; g = G.g; full = 0
        carb = d["carb"]
        for n in nights:
            m = n + DAY; w = g[m:m + pd.Timedelta(hours=5, minutes=59)]; cov = w.notna().sum() / 24
            r = dict(pid=i, night=n, cov=cov, therapy=d["therapy"])
            k = (allon >= m) & (allon < m + pd.Timedelta(hours=6)); r["hypo"] = int(k.any()) if cov >= .7 else np.nan
            r["weekend"] = int(n.dayofweek in (4, 5))
            r["al80"] = int((P.alerts(P.g < 80) & (G.index >= m) & (G.index < m + pd.Timedelta(hours=6))).sum())
            r["al75"] = int((P.alerts(P.g < 75) & (G.index >= m) & (G.index < m + pd.Timedelta(hours=6))).sum())
            if sc is not None: r["scans"] = int(((sc.t >= m) & (sc.t < m + pd.Timedelta(hours=6))).sum())
            if n in N.index:
                q = N.loc[n]; ok = q.tst_min >= 180
                r.update(sleep=1, stage=q.stage_type, waso=q.waso if ok else np.nan, tst=q.tst_min if ok else np.nan, eff=100 * q.efficiency if ok else np.nan)
                if pd.notna(q.sl_on):
                    z = g[q.sl_on - pd.Timedelta(minutes=60):q.sl_on]; r["bed"] = z.mean() if z.notna().sum() >= 2 else np.nan
                    if ok: r["hypo_sleep"] = int(((allon >= q.sl_on) & (allon < q.sl_off)).any()) if cov >= .7 else np.nan
            else: r["sleep"] = 0
            sh = d["steps_h"][m + pd.Timedelta(hours=12):m + pd.Timedelta(hours=21)]; r["steps_next"] = sh.sum() if sh.notna().sum() >= 8 else np.nan
            for a, h in (("tbr", w < 70),): r[a] = 100 * h.sum() / max(1, w.notna().sum())
            r["mg"] = w.mean(); R.append(r)
            if dstcut and i in ("0027", "0028") and any(abs(n - pd.Timestamp(x)) <= 7 * DAY for x in ("2020-10-25","2021-03-28","2021-10-31","2022-03-27")): R.pop()
    T = pd.DataFrame(R).sort_values(["pid", "night"])
    p = T[["pid", "night", "hypo"]].copy(); p["night"] += DAY; T = T.merge(p.rename(columns={"hypo": "hypo_prev"}), on=["pid", "night"], how="left")
    if trunc: T = T[~T.pid.isin(["0026","0027","0028"]) | (T.groupby("pid").cumcount() < 28)]
    return T

def mixed(T, y, x, cov="weekend", eqw=False):
    d = T.dropna(subset=[y, x]).copy(); d["b"] = d.groupby("pid")[x].transform("mean"); d["w"] = d[x] - d.b
    f = f"{y} ~ w + b + {cov}"; m0 = smf.mixedlm(f, d, groups="pid").fit(reml=False); slope = False; res = smf.mixedlm(f, d, groups="pid").fit()
    try:
        m1 = smf.mixedlm(f, d, groups="pid", re_formula="~w").fit(reml=False)
        lr = 2 * (m1.llf - m0.llf); pv = .5 * stats.chi2.sf(max(lr, 0), 1) + .5 * stats.chi2.sf(max(lr, 0), 2)
        if m1.converged and pv < .05:
            r1 = smf.mixedlm(f, d, groups="pid", re_formula="~w").fit()
            if r1.converged and np.isfinite(r1.bse["w"]): res, slope = r1, True
    except Exception: pv = np.nan
    ci = res.conf_int().loc["w"]
    ols = smf.ols(f"{y} ~ {x} + C(pid) + {cov}", d).fit(cov_type="cluster", cov_kwds={"groups": d.pid.astype(int)})
    c2 = ols.conf_int().loc[x]
    return dict(est=res.params["w"], lo=ci[0], hi=ci[1], p=res.pvalues["w"], n=len(d), n_exp=int(d[x].sum()), pts=int(d.pid.nunique()),
                pts_both=int((d.groupby("pid")[x].nunique() > 1).sum()), slope=slope, p_slope=pv, between=res.params["b"], mean_y=d[y].mean(),
                fe=ols.params[x], fe_lo=c2[0], fe_hi=c2[1], resid_skew=float(stats.skew(res.resid)))

def nbmixed(T, y, x):
    """negative-binomial random-intercept model, adaptive-free Gauss-Hermite quadrature (25 nodes)."""
    d = T.dropna(subset=[y, x]).copy(); d = d[d.groupby("pid")[y].transform("sum") >= 0]; d["b"] = d.groupby("pid")[x].transform("mean"); d["w"] = d[x] - d.b
    Xm = np.c_[np.ones(len(d)), d.w, d.b, d.weekend]; Y = d[y].values; g = pd.factorize(d.pid)[0]; z, wt = np.polynomial.hermite_e.hermegauss(41); lw = np.log(wt / wt.sum())
    def nll(t):
        b, s, a = t[:4], np.exp(t[4]), np.exp(t[5]); eta = (Xm @ b)[:, None] + s * z[None]; mu = np.exp(np.clip(eta, -20, 12)); r = 1 / a
        l = special.gammaln(Y + r)[:, None] - special.gammaln(r) - special.gammaln(Y + 1)[:, None] + r * np.log(r / (r + mu)) + Y[:, None] * np.log(mu / (r + mu))
        L = np.zeros((g.max() + 1, len(z))); np.add.at(L, g, l); return -special.logsumexp(L + lw, axis=1).sum()
    o = optimize.minimize(nll, np.r_[np.log(Y.mean() + .1), 0, 0, 0, 0, 0], method="BFGS"); e, h = np.eye(6), 1e-3
    H = np.array([[(nll(o.x+h*(e[i]+e[j]))-nll(o.x+h*(e[i]-e[j]))-nll(o.x-h*(e[i]-e[j]))+nll(o.x-h*(e[i]+e[j])))/(4*h*h) for j in range(6)] for i in range(6)])
    se = np.sqrt(np.linalg.inv(H)[1, 1]); b = o.x[1]
    return dict(rr=np.exp(b), lo=np.exp(b - 1.96 * se), hi=np.exp(b + 1.96 * se), p=2 * stats.norm.sf(abs(b / se)), n=len(d), n_exp=int(d[x].sum()), mean_y=Y.mean())

if __name__ == "__main__":
    O = {}; T = table(); T.to_csv(sys.argv[2].replace(".json", "_nights.csv"), index=False); S = T[T.stage == "stages"]
    O["main"] = mixed(S, "waso", "hypo")
    e = S.dropna(subset=["waso", "hypo"]); O["raw"] = e.groupby("hypo").waso.agg(["mean", "median", "std", "count"]).to_dict()
    pp = e.groupby(["pid", "hypo"]).waso.mean().unstack(); O["per_patient_diff"] = (pp[1] - pp[0]).dropna().round(1).to_dict()
    O["log"] = mixed(S.assign(lw=np.log(S.waso + 1)), "lw", "hypo")
    O["tst"], O["eff"] = mixed(S, "tst", "hypo"), mixed(S, "eff", "hypo"); O["steps"] = mixed(S, "steps_next", "hypo")
    O["bed"] = mixed(T, "bed", "hypo_prev"); O["scans"] = nbmixed(T, "scans", "hypo_prev"); O["scans_same"] = nbmixed(T, "scans", "hypo")
    O["sleepbased"] = mixed(S, "waso", "hypo_sleep"); A = T[T.stage.isin(["stages", "classic", "mixed"])].assign(cl=lambda z: (z.stage != "stages").astype(int))
    O["classic"] = mixed(A, "waso", "hypo", "weekend + cl")
    T2 = table(thr=54.); O["level2"] = mixed(T2[T2.stage == "stages"], "waso", "hypo")
    for gp in (60, 120): t = table(gap=gp); O[f"gap{gp}"] = mixed(t[t.stage == "stages"], "waso", "hypo")
    t = table(trunc=True); O["trunc28"] = mixed(t[t.stage == "stages"], "waso", "hypo"); t = table(dstcut=True); O["dst"] = mixed(t[t.stage == "stages"], "waso", "hypo")
    O["no0027"] = mixed(S[S.pid != "0027"], "waso", "hypo")
    O["al80"], O["al75"] = mixed(S, "waso", "al80"), mixed(S, "waso", "al75")
    m = T.dropna(subset=["hypo"]).groupby("sleep").agg(n=("hypo", "size"), hypo=("hypo", "mean"), tbr=("tbr", "mean"), mg=("mg", "mean")); O["missing"] = m.to_dict()
    # overtreatment
    ot = {}
    for i, d in D.items():
        G = d["G"]; P = Pat(G.g, G.index); c = d["carb"]
        if not len(c): continue
        n = k = kk = 0
        for o, e, ok in P.ep:
            if not ok: continue
            n += 1; hit = big = False
            for t in G.index[o:e + 1][(G.g.values[o:e + 1] < 70)]:
                for tc, v in zip(c.t, c.value):
                    if v > 20 and t < tc <= t + pd.Timedelta(minutes=30):
                        big = True; hit |= bool(G.g[tc:tc + pd.Timedelta(hours=2)].max() > 180)
            kk += big; k += hit
        ot[i] = (n, int(kk), int(k))
    O["overtreat"] = ot
    # Holm within RQ2 secondary family
    ps = {"tst": O["tst"]["p"], "eff": O["eff"]["p"], "bed": O["bed"]["p"], "scans": O["scans"]["p"]}; ks = sorted(ps, key=ps.get); r = 0; O["holm"] = {}
    for j, k in enumerate(ks): r = max(r, min(1, ps[k] * (len(ks) - j))); O["holm"][k] = r
    json.dump(O, open(sys.argv[2], "w"), indent=1, default=float)
    for k, v in O.items(): print(k, {a: (round(b, 3) if isinstance(b, float) else b) for a, b in v.items()} if isinstance(v, dict) else v)
