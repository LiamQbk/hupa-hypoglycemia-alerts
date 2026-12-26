"""H1: LOPO comparison, secondary models, robustness. python run_h1.py <cache> <out.pkl> <job>"""
import sys, time
from multiprocessing import Pool
from core import *
import os
D = load(sys.argv[1]); job = sys.argv[3] if len(sys.argv) > 3 else "main"
def build(iob="iob4", carbf=1., thr=70., trunc=False, dstcut=False):
    G = {i: D[i]["G"].copy() for i in D}
    if trunc:
        for i in ("0026", "0027", "0028"):
            v = G[i].g.notna().groupby(G[i].index.normalize()).sum(); dd = v[v >= 67].index[:28]; G[i] = G[i][G[i].index.normalize().isin(dd)]
            G[i] = G[i].reindex(pd.date_range(G[i].index[0], G[i].index[-1], freq="15min"))
            for c in ("iob3","iob4","iob5","cob"): G[i][c] = G[i][c].fillna(0)
            for c in ("t_bolus","t_meal"): G[i][c] = G[i][c].fillna(360)
    if dstcut:
        for i in ("0027", "0028"):
            for d in ("2020-10-25","2021-03-28","2021-10-31","2022-03-27"):
                k = abs(G[i].index - pd.Timestamp(d)) <= pd.Timedelta(days=7); G[i].loc[k, "g"] = np.nan
    return {i: Pat(G[i].g, G[i].index, thr=thr) for i in G}, {i: features(G[i], iob=iob, carbf=carbf) for i in G}
ALL = sorted(D)
# job: (build kwargs, ids, model kind, pooled matching, reference threshold, fixed C)
J = {"main": ({}, H1SET, "lr", True, 80, None), "eqw": ({}, H1SET, "lr", False, 80, .1), "gb": ({}, H1SET, "gb", True, 80, None),
     "all23": ({}, ALL, "lr", True, 80, .1), "level2": (dict(thr=54.), H1SET, "lr", True, 64, .1), "carb12": (dict(carbf=1.2), H1SET, "lr", True, 80, .1),
     "trunc28": (dict(trunc=True), H1SET, "lr", True, 80, .1), "ref70": ({}, H1SET, "lr", True, 70, .1), "iob3": (dict(iob="iob3"), H1SET, "lr", True, 80, .1),
     "iob5": (dict(iob="iob5"), H1SET, "lr", True, 80, .1), "nomdi3": ({}, [i for i in H1SET if i not in ("0024","0026","0028")], "lr", True, 80, .1),
     "dst": (dict(dstcut=True), H1SET, "lr", True, 80, .1)}
kw, ids, kind, pooled, ref, C = J[job]
P, X = build(**kw); sub = {i: X[i][MULTI].astype(np.float32 if kind == "gb" else float) for i in ids}; Ps = {i: P[i] for i in ids}
def go(a):
    name, cols, t = a; return (name,) + fold((Ps, sub, ids, t, cols, kind, pooled, ref, C))
if __name__ == "__main__":
    t0 = time.time(); out = {}
    tasks = [(n, c, t) for n, c in (("cgm", CGM), ("multi", MULTI)) for t in sorted(ids, key=lambda i: i == "0027")]
    with Pool(int(os.environ.get("NP", 4))) as pool:
        for r in pool.imap_unordered(go, tasks): out[(r[0], r[1])] = dict(p=r[2], th=r[3], C=r[4], ev=r[5], coef=r[6], model=r[7])
    pickle.dump(out, open(sys.argv[2], "wb")); print(job, "done", round(time.time() - t0), "s")
