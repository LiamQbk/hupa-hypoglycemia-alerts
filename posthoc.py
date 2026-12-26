"""Post hoc (not registered): value of the H3 increment with diminishing marginal disutility and under-reporting. python posthoc.py <cache> <resdir>"""
import sys, json
from run_h3 import *
P, X = R0.build(); f = pickle.load(open(res + "/main.pkl", "rb")); S = strat(P, f, ids); O = {}
ep = np.array([[(len(P[i].on) - P[i].night[P[i].on].sum()), P[i].night[P[i].on].sum()] for i in ids]) / np.array([P[i].days for i in ids])[:, None] * 365
U = lambda d, n: .0141 * np.maximum(d, 0) ** .3393 + .0221 * np.maximum(n, 0) ** .3277
O["utility_loss_linear"] = float((ep @ np.array([.004, .008])).mean()); O["utility_loss_dim"] = float(U(ep[:, 0], ep[:, 1]).mean())
for q in (1., .39):
    net = {k: np.c_[.5 * c[:, 0] - .1 * c[:, 2], .5 * c[:, 1] - .1 * c[:, 3]] for k in ("T80", "multi", "cgm", "trend") for c in [counts(S, k)]}
    L = {k: U(*(q * (ep - net[k])).T) for k in net}
    O[f"reported_{q}"] = {f"{a}_vs_{b}": {c: boot((L[b] - L[a]) * C[c]["wtp"]) for c in C} for a, b in (("multi", "T80"), ("multi", "cgm"), ("trend", "T80"))}
    O[f"loss_{q}"] = float(U(*(q * ep).T).mean())
json.dump(O, open(res + "/posthoc.json", "w"), indent=1); print(json.dumps(O, indent=0))
# net benefit of threshold 85, equal false-alert setting, per false alert per day
S85 = {i: P[i].score(P[i].g < 85) for i in ids}; print("T85 NB", np.mean([(.5 * s["tp"] - .1 * s["fa"]) / s["days"] * 365 for s in S85.values()]))
e = pickle.load(open(res + "/eqw.pkl", "rb")); Se = strat(P, e, ids); a = {k: nb(counts(Se, k), .5, .1) for k in ("T80", "cgm", "multi", "trend")}; print("eqw", {k: round(v.mean(), 1) for k, v in a.items()}, boot(a["multi"] - a["T80"]), boot(a["multi"] - a["cgm"]))
g = pickle.load(open(res + "/gb.pkl", "rb")); Sg = strat(P, g, ids); a = {k: nb(counts(Sg, k), .5, .1) for k in ("T80", "cgm", "multi", "trend")}; print("gb", {k: round(v.mean(), 1) for k, v in a.items()}, boot(a["multi"] - a["cgm"]))
# lead-time credit: count threshold alerts with lead 0 as useful at half value
print("n episodes/night share", ep.mean(0), "episodes total", sum(len(P[i].on) for i in P), "days", sum(P[i].days for i in P), sum(P[i].days for i in ids))
