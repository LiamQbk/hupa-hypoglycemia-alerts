"""H1 evaluation. python eval_h1.py <cache> <resdir>"""
import sys, json, glob
import run_h1 as R0
from core import *
D = R0.D; B = 2000; res = sys.argv[2]
def boot(d, B=B, seed=1):
    d = np.asarray(d, float); d = d[~np.isnan(d)]; r = np.random.default_rng(seed); b = d[r.integers(0, len(d), (B, len(d)))].mean(1)
    return dict(est=d.mean(), lo=np.quantile(b, .025), hi=np.quantile(b, .975), n=len(d), p=min(1, 2 * min((b <= 0).mean(), (b >= 0).mean())))
def strat(P, f, ids, thr=(70, 80), nm=("cgm", "multi")):
    S = {}
    for t in thr: S[f"T{t}"] = {i: P[i].score(P[i].g < t) for i in ids}
    S["trend"] = {i: P[i].score(P[i].g + 2 * (P[i].g - lag(pd.Series(P[i].g), 1).values) < P[i].thr) for i in ids}
    for m in nm: S[m] = {i: P[i].score(f[(m, i)]["p"] > f[(m, i)]["th"]) for i in ids}
    return S
def summ(S, ids):
    T = {}
    for k, s in S.items():
        e = [i for i in ids if s[i]["n_ep"]]; T[k] = dict(det15=100*np.mean([s[i]["tp"]/s[i]["n_ep"] for i in e]), det0=100*np.mean([s[i]["det0"]/s[i]["n_ep"] for i in e]),
            fa_day=np.mean([s[i]["fa"]/s[i]["days"] for i in ids]), fa_pooled=sum(s[i]["fa"] for i in ids)/sum(s[i]["days"] for i in ids),
            far=100*np.nanmean([s[i]["fa"]/(s[i]["fa"]+s[i]["ta"]) if s[i]["fa"]+s[i]["ta"] else np.nan for i in ids]), det15_pooled=100*sum(s[i]["tp"] for i in ids)/sum(s[i]["n_ep"] for i in ids),
            lead=float(np.nanmedian(np.concatenate([s[i]["lead"][s[i]["lead"] >= 0] for i in ids]))), n_ep=sum(s[i]["n_ep"] for i in ids))
    return T
def diff(S, a, b, ids, k="tp"): return boot([100*(S[a][i][k]-S[b][i][k])/S[a][i]["n_ep"] if S[a][i]["n_ep"] else np.nan for i in ids])
if __name__ == "__main__":
    O = {}
    for f in sorted(glob.glob(res + "/*.pkl")):
        j = os.path.basename(f)[:-4]
        if j not in R0.J: continue
        kw, ids, *_ = R0.J[j]; P, X = R0.build(**kw); r = pickle.load(open(f, "rb"))
        S = strat(P, r, ids, (54, 64) if j == "level2" else (70, 80)); O[j] = dict(sum=summ(S, ids), H1=diff(S, "multi", "cgm", ids), H1_det0=diff(S, "multi", "cgm", ids, "det0"),
            fa_diff=boot([S["multi"][i]["fa"]/S["multi"][i]["days"]-S["cgm"][i]["fa"]/S["cgm"][i]["days"] for i in ids]))
        ref = [k for k in S if k.startswith("T")]
        O[j]["vs"] = {k: diff(S, "multi", k, ids) for k in ref + ["trend"]}; O[j]["cgm_vs"] = {k: diff(S, "cgm", k, ids) for k in ref + ["trend"]}
        O[j]["C"] = {m: [r[(m, i)]["C"] for i in ids] for m in ("cgm", "multi")}; O[j]["events_fold"] = [r[("multi", i)]["ev"] for i in ids]
        if j == "main":
            pickle.dump(S, open(res + "/scores_main.pk", "wb")); O["pp"] = {i: {k: (S[k][i]["tp"], S[k][i]["n_ep"], round(S[k][i]["fa"]/S[k][i]["days"], 2)) for k in S} for i in ids}
            O["coef"] = dict(zip(MULTI, np.mean([r[("multi", i)]["coef"] for i in ids], 0).round(3)))
            # descriptive curve: sensitivity vs false alerts per day, common cut-off shifts
            cur = {}
            for m in ("cgm", "multi"):
                q = []
                for t in np.geomspace(.5, 60, 25):
                    q.append((float(np.mean([P[i].fa(r[(m, i)]["p"] > min(.999, r[(m, i)]["th"]*t))/P[i].days for i in ids])), float(np.mean([(lambda s: s["tp"]/s["n_ep"])(P[i].score(r[(m, i)]["p"] > min(.999, r[(m, i)]["th"]*t))) for i in ids if len(P[i].on)]))))
                cur[m] = q
            cur["thr"] = [(float(np.mean([P[i].fa(P[i].g < t)/P[i].days for i in ids])), float(np.mean([(lambda s: s["tp"]/s["n_ep"])(P[i].score(P[i].g < t)) for i in ids if len(P[i].on)])), t) for t in range(70, 101, 5)]
            O["curve"] = cur
            # calibration of held-out risks (equal patient weight)
            cal = {}
            for m in ("cgm", "multi"):
                cal[m] = dict(mean_pred=float(np.mean([r[(m, i)]["p"][P[i].train].mean() for i in ids])), obs=float(np.mean([P[i].y[P[i].train].mean() for i in ids])))
            O["calib"] = cal
            # temporal split in the long records
            ts = {}
            for i in ("0026", "0027", "0028"):
                n = len(P[i].g); k = int(n * 2 / 3); G = D[i]["G"]; a, b = Pat(G.g[:k], G.index[:k]), Pat(G.g[k:], G.index[k:]); Xa, Xb = features(G)[:k], features(G)[k:]; o = {}
                for m, c in (("cgm", CGM), ("multi", MULTI)):
                    mm = fit_on(LR, {i: a}, {i: Xa}, [i], c, .1); pa = predict(mm, {i: a}, {i: Xa}, [i], c); th = cut(pa, {i: a}, [i], ref_rate({i: a}, [i])); pb = predict(mm, {i: b}, {i: Xb}, [i], c)[i]; s = b.score(pb > th); o[m] = (s["tp"], s["n_ep"], round(s["fa"]/s["days"], 2))
                s = b.score(b.g < 80); o["T80"] = (s["tp"], s["n_ep"], round(s["fa"]/s["days"], 2)); ts[i] = o
            O["temporal"] = ts
            # 5-min Dexcom record of 0027 with the 0027-fold models
            d = D["0027"]; x = d["dex"]; ix = pd.date_range(x.t.min().ceil("5min"), x.t.max().floor("5min"), freq="5min"); g = pd.Series(x.g.clip(40, 500).values, index=pd.DatetimeIndex(x.t).ceil("5min")); g = g[~g.index.duplicated(keep="last")].reindex(ix)
            # the Dexcom record lies outside the Fitbit window, so only CGM-based strategies can be run
            G5 = pd.DataFrame({"g": g}); Pd = Pat(G5.g, G5.index, step=5); gs = G5.g; Xd = pd.DataFrame({"g": gs}, index=ix)
            for mm_ in (15, 30, 60): Xd[f"d{mm_}"] = gs - lag(gs, mm_ // 5)
            Xd["m2h"], Xd["sd2h"] = gs.rolling(24, min_periods=2).mean(), gs.rolling(24, min_periods=2).std(); hh = ix.hour + ix.minute / 60; Xd["sin"], Xd["cos"] = np.sin(2*np.pi*hh/24), np.cos(2*np.pi*hh/24)
            o = {"T80": Pd.score(Pd.g < 80), "T70": Pd.score(Pd.g < 70)}; m = "cgm"; o[m] = Pd.score(predict(r[(m, "0027")]["model"], {0: Pd}, {0: Xd}, [0], CGM)[0] > r[(m, "0027")]["th"])
            O["dexcom"] = {k: dict(tp=s["tp"], n=s["n_ep"], fa=round(s["fa"]/s["days"], 2), days=round(s["days"], 1), lead=float(np.nanmedian(s["lead"]))) for k, s in o.items()}
    json.dump(O, open(res + "/h1.json", "w"), indent=1, default=float)
    f3 = lambda d: f"{d['est']:.2f} [{d['lo']:.2f}; {d['hi']:.2f}] n={d['n']} p={d['p']:.3f}"
    for j in O:
        if j in R0.J:
            print("==", j, "H1", f3(O[j]["H1"]), "| det0", f3(O[j]["H1_det0"]), "| fa", f3(O[j]["fa_diff"])); print(pd.DataFrame(O[j]["sum"]).T.round(2).to_string())
            print("  multi vs", {k: f3(v) for k, v in O[j]["vs"].items()}, "C", O[j]["C"]["multi"][:3], O[j]["C"]["cgm"][:3])
    for k in ("pp", "coef", "curve", "calib", "temporal", "dexcom"): print(k, O[k])
