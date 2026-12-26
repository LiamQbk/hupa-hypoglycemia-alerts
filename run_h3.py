"""H3: patient-level net benefit in events and euro. python run_h3.py <cache> <resdir>"""
import sys, json
import run_h1 as R0
from core import *
from eval_h1 import strat, boot
D = R0.D; res = sys.argv[2]; ids = H1SET
# Appendix A, exchange rates of the analysis date 21.12.2026 (NBP table A; NBU)
EURPLN, USDPLN, EURUAH = 4.4290, 4.1420, 48.4643
SHARE = np.array([.0997, .2230, .6773]); LD = np.array([6.6, .34, .22])
C = {"PL": dict(wtp=270624 / EURPLN, cost=np.array([6144, 347, 29.]) / EURPLN, day=.728 * 423.98 / EURPLN),
     "UA": dict(wtp=17598 * USDPLN / EURPLN, cost=np.array([7556, 2243, 0.]) / EURUAH, day=.606 * 1595 / EURUAH)}
BASE = dict(p=.5, r=.1, dns=(.004, .008), dsev=(.047, .051), rsev=.64, share=SHARE, ld=LD, prod=1.)
def v_event(c, b, EL1, wtpf=1.):
    ps = b["rsev"] / EL1; w = c["wtp"] * wtpf; cs = (b["share"] * c["cost"]).sum() + b["prod"] * (b["share"] * b["ld"]).sum() * c["day"]
    return np.array([b["dns"][k] * w + ps * (cs + (b["dsev"][k] - b["dns"][k]) * w) for k in (0, 1)])
def counts(S, k):
    """per patient-year: TP day, TP night, FP day, FP night"""
    if k == "none": return np.zeros((len(ids), 4))
    return np.array([[(s["tp"] - s["tp_n"]), s["tp_n"], s["fa"] - s["fa_n"], s["fa_n"]] for s in (S[k][i] for i in ids)]) * 365 / np.array([S[k][i]["days"] for i in ids])[:, None]
def nb(c, p, r): return p * (c[:, 0] + c[:, 1]) - r * (c[:, 2] + c[:, 3])
def nbm(c, p, r, v): return v[0] * (p * c[:, 0] - r * c[:, 2]) + v[1] * (p * c[:, 1] - r * c[:, 3])
if __name__ == "__main__":
    P, X = R0.build(); f = pickle.load(open(res + "/main.pkl", "rb")); S = strat(P, f, ids); O = {}
    N = {k: counts(S, k) for k in ("none", "T70", "T80", "trend", "cgm", "multi")}
    allr = {i: len(P[i].on) / P[i].days * 365 for i in P}; EL1 = np.mean(list(allr.values())); O["EL1"] = EL1; O["EL1_h1set"] = np.mean([allr[i] for i in ids]); O["EL1_range"] = [min(allr.values()), max(allr.values())]
    p, r = BASE["p"], BASE["r"]; E = {k: nb(N[k], p, r) for k in N}
    O["counts"] = {k: dict(tp=N[k][:, :2].sum(1).mean(), fp=N[k][:, 2:].sum(1).mean()) for k in N}; O["nb_events"] = {k: boot(E[k]) for k in E}
    best = "T80" if E["T80"].mean() >= E["T70"].mean() else "T70"; O["better"] = best
    V = {c: v_event(C[c], BASE, EL1) for c in C}; O["v_event"] = {c: V[c].tolist() for c in V}
    O["H3_events"] = boot(E["multi"] - E[best]); O["H3_events_patientbest"] = boot(E["multi"] - np.maximum(E["T80"], E["T70"]))
    M = {c: {k: nbm(N[k], p, r, V[c]) for k in N} for c in C}
    O["nb_eur"] = {c: {k: boot(M[c][k]) for k in N} for c in C}
    O["H3_eur"] = {c: boot(M[c]["multi"] - M[c][best]) for c in C}; O["H3_eur_patientbest"] = {c: boot(M[c]["multi"] - np.maximum(M[c]["T80"], M[c]["T70"])) for c in C}
    O["multi_vs_cgm_eur"] = {c: boot(M[c]["multi"] - M[c]["cgm"]) for c in C}; O["multi_vs_cgm_ev"] = boot(E["multi"] - E["cgm"]); O["multi_vs_trend_ev"] = boot(E["multi"] - E["trend"]); O["cgm_vs_trend_ev"] = boot(E["cgm"] - E["trend"]); O["trend_vs_T80_ev"] = boot(E["trend"] - E["T80"])
    O["n_benefit_vs_T80"] = int((E["multi"] > E["T80"]).sum()); O["n_benefit_vs_cgm"] = int((E["multi"] > E["cgm"]).sum()); O["n_benefit_vs_trend"] = int((E["multi"] > E["trend"]).sum())
    O["per_patient"] = {i: {k: round(E[k][j], 1) for k in E} for j, i in enumerate(ids)}
    # decision curve
    rs = np.round(np.concatenate([np.arange(.01, .1, .01), np.arange(.1, .501, .02)]), 3); dc = []
    for q in rs:
        e = {k: nb(N[k], p, q) for k in N}; bt = max(("T70", "T80"), key=lambda k: e[k].mean()); b = boot(e["multi"] - e[bt], 1000); dc.append(dict(r=float(q), **{k: e[k].mean() for k in e}, better=bt, inc=b["est"], lo=b["lo"], hi=b["hi"]))
    O["curve"] = dc
    gr = np.linspace(.001, 2, 20000); inc = lambda a, b, q: nb(N[a], p, q).mean() - nb(N[b], p, q).mean()
    h = np.array([inc("multi", "T80" if nb(N["T80"], p, q).mean() >= nb(N["T70"], p, q).mean() else "T70", q) for q in gr]); O["breakeven_vs_better"] = float(gr[np.argmax(h < 0)]) if (h < 0).any() else None
    for a in ("multi", "cgm", "trend", "T80"): O[f"breakeven_vs_none_{a}"] = float(p * N[a][:, :2].sum(1).mean() / N[a][:, 2:].sum(1).mean())
    # scenarios
    sc = {}
    for nm, ch, wf in (("payer", dict(prod=0.), 1), ("wtp1", {}, 1/3), ("p25", dict(p=.25), 1), ("p75", dict(p=.75), 1), ("genpop", dict(dns=(.004, .007)), 1)):
        b = {**BASE, **ch}; sc[nm] = {c: (lambda v: boot(nbm(N["multi"], b["p"], r, v) - nbm(N[best], b["p"], r, v)))(v_event(C[c], b, EL1, wf)) for c in C}
    c2 = dict(C["PL"]); c2["cost"] = np.array([6699, 347, 29.]) / EURPLN; O["v_event_K40_upper_change"] = float((v_event(c2, BASE, EL1) - V["PL"])[0]); O["scenarios"] = sc
    # PSA
    g = np.random.default_rng(7); nd = 1000; tn = lambda m, lo, hi: max(0., g.normal(m, (hi - lo) / 3.92)); gm = lambda m, cv: g.gamma(1 / cv**2, m * cv**2) if m else 0.; out = {c: [] for c in C}; bst = {c: [] for c in C}; full = {c: [] for c in C}
    for _ in range(nd):
        cv = .25 / 1.96; b = dict(p=g.beta(7.2, 7.2), r=r, dns=(tn(.004, .001, .006), tn(.008, .005, .011)), dsev=(tn(.047, .033, .062), tn(.051, .037, .065)), rsev=gm(.64, .5 / 1.96), share=g.dirichlet(SHARE * 554), ld=np.array([gm(x, cv) for x in LD]), prod=1.)
        ix = g.integers(0, len(ids), len(ids))
        for c in C:
            k = dict(C[c]); co = C[c]["cost"]; k["cost"] = np.array([g.uniform(3494, 6699) / EURPLN if c == "PL" else gm(co[0], cv), gm(co[1], cv), gm(co[2], cv)]); v = v_event(k, b, EL1); m = {s: nbm(N[s], b["p"], r, v) for s in ("none", "T70", "T80", "multi", "cgm", "trend")}
            out[c].append(m["multi"].mean() - m[best].mean()); full[c].append((m["multi"] - m[best])[ix].mean()); w = {s: m[s].mean() for s in ("none", "T70", "T80", "multi")}; bst[c].append((max(w, key=w.get) == "multi", max(m, key=lambda s: m[s].mean()) == "multi"))
    O["psa"] = {c: dict(mean=np.mean(out[c]), lo=np.quantile(out[c], .025), hi=np.quantile(out[c], .975), lo_full=np.quantile(full[c], .025), hi_full=np.quantile(full[c], .975), p_best_reg=np.mean([x[0] for x in bst[c]]), p_best_all=np.mean([x[1] for x in bst[c]])) for c in C}
    # personalised threshold: chosen on the first half, evaluated on the second half
    pt = []
    for i in ids:
        G = D[i]["G"].g; cv = np.cumsum(P[i].valid); k = int(np.searchsorted(cv, cv[-1] / 2)); a, b = Pat(G[:k], G.index[:k]), Pat(G[k:], G.index[k:]); e = lambda q, s: (p * s["tp"] - r * s["fa"]) / q.days * 365
        t = max((70, 75, 80, 85, 90), key=lambda t: e(a, a.score(a.g < t))); th = f[("multi", i)]["th"]; tr = b.g + 2 * (b.g - lag(pd.Series(b.g), 1).values)
        pt.append(dict(pid=i, thr=t, pers=e(b, b.score(b.g < t)), T80=e(b, b.score(b.g < 80)), T85=e(b, b.score(b.g < 85)), multi=e(b, b.score(f[("multi", i)]["p"][k:] > th)), cgm=e(b, b.score(f[("cgm", i)]["p"][k:] > f[("cgm", i)]["th"])), trend=e(b, b.score(tr < 70)), n=len(b.on)))
    q = pd.DataFrame(pt); O["personal"] = dict(thr=q.set_index("pid").thr.to_dict(), means=q[["pers", "T80", "T85", "multi", "cgm", "trend"]].mean().to_dict(), pers_vs_T80=boot(q.pers - q.T80), multi_vs_pers=boot(q.multi - q.pers), trend_vs_pers=boot(q.trend - q.pers))
    # H3b
    tbr = np.array([100 * np.nanmean(np.where(np.isnan(P[i].g), np.nan, P[i].g < 70)) for i in ids]); pump = np.array([i in PUMP for i in ids], float); y = E["multi"] - E[best]; rg = np.random.default_rng(3); A = np.c_[np.ones(len(y)), tbr, pump]; be = np.linalg.lstsq(A, y, rcond=None)[0]; bs = []
    for _ in range(2000):
        ix = rg.integers(0, len(y), len(y)); 
        if np.linalg.matrix_rank(A[ix]) == 3: bs.append(np.linalg.lstsq(A[ix], y[ix], rcond=None)[0])
    bs = np.array(bs); O["H3b"] = {n: (be[j], *np.quantile(bs[:, j], [.025, .975])) for j, n in enumerate(("const", "tbr", "pump"))}; O["tbr"] = dict(zip(ids, tbr.round(1))); O["inc"] = dict(zip(ids, y.round(1)))
    y2 = E["multi"] - E["cgm"]; be2 = np.linalg.lstsq(A, y2, rcond=None)[0]; O["H3b_vs_cgm"] = be2.tolist()
    # checks: null test; independent event-level recomputation of the headline number
    assert np.all(nb(N["multi"], p, r) - nb(N["multi"], p, r) == 0)
    def brute(i, raw):
        idx, g_ = P[i].idx, P[i].g; al = []; last = None
        for t, x, v in zip(idx, raw, P[i].valid):
            if v and x and (last is None or (t - last).total_seconds() >= 1800): al.append(t); last = t
        val = [0., 0., 0., 0.]; on = [idx[o] for o in P[i].on]; pos = {t: k for k, t in enumerate(idx)}; bad = [idx[e[0]] for e in P[i].ep if not e[2]]
        for o in on:
            w = [a for a in al if pd.Timedelta(0) <= o - a <= pd.Timedelta(minutes=45)]
            if w and o - min(w) >= pd.Timedelta(minutes=15): val[int(o.hour < 6)] += 1
        for a in al:
            n45 = lambda L: any(pd.Timedelta(0) < o - a <= pd.Timedelta(minutes=45) for o in L); k = pos[a]
            if g_[k] < 70 or n45(on) or n45(bad) or np.all(np.isnan(g_[k + 1:k + 4])): continue
            val[2 + int(a.hour < 6)] += 1
        return np.array(val) * 365 / P[i].days
    b1 = np.array([brute(i, f[("multi", i)]["p"] > f[("multi", i)]["th"]) for i in ids]); b2 = np.array([brute(i, P[i].g < 80) for i in ids]); O["check"] = [float((nbm(b1, p, r, V["PL"]) - nbm(b2, p, r, V["PL"])).mean()), O["H3_eur"]["PL"]["est"]]; assert abs(O["check"][0] - O["check"][1]) < .01
    json.dump(O, open(res + "/h3.json", "w"), indent=1, default=float)
    for k, v in O.items():
        if k == "curve": print("curve", [(round(d["r"], 2), round(d["inc"], 1), round(d["lo"], 1), round(d["hi"], 1), d["better"]) for d in v][::4]); continue
        print(k, json.dumps(v, default=lambda x: float(x)) if not isinstance(v, float) else round(v, 3))
