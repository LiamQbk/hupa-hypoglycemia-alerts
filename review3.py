"""Checks for the second review round. python review3.py <cache> <resdir>"""
import sys, json
import io, contextlib
with contextlib.redirect_stdout(io.StringIO()):
    import review2 as Z
from review2 import *
O = {}
S0 = Z.S_; d27 = S0[S0.pid != "0027"]
O["depth_no27"] = {**two(d27, ["depth10"]), **two(d27, ["below30"])}
e = S0.dropna(subset=["waso", "hypo"]); O["exposed"] = dict(any_reading=int((e.below > 0).sum()), episode=int(e.hypo.sum()), any_without_episode=int(((e.below > 0) & (e.hypo == 0)).sum()), episode_without=int(((e.below == 0) & (e.hypo == 1)).sum()), both_halves=int(((e.early == 1) & (e.late == 1)).sum()), early=int(e.early.sum()), late=int(e.late.sum()))
h = S0[S0.hypo == 1]; O["depth_only_hypo_nights"] = two(h, ["depth10"]); O["depth_dist"] = e[e.below > 0].depth.describe().to_dict()
e2 = e.copy(); e2["depth_u54"] = (e2.depth > 16).astype(float); O["any54"] = two(e2, ["depth_u54"])
import warnings, statsmodels.formula.api as smf
def alt(d, x, y="waso"):
    d = d.dropna(subset=[y, x]).copy(); d["b"] = d.groupby("pid")[x].transform("mean"); d["w"] = d[x] - d["b"]; o = {}
    for me in ("bfgs", "powell", "cg"):
        r = smf.mixedlm(y + " ~ weekend + w + b", d, groups="pid").fit(method=me); c = r.conf_int(); o[me] = [r.params["w"], c.loc["w", 0], c.loc["w", 1], r.pvalues["w"], bool(r.converged)]
    return o
O["depth_no27_alt"] = alt(d27, "depth10"); O["depth_all_alt"] = alt(S0, "depth10")
from scipy.stats import spearmanr
_h1, _h3, _r1 = (json.load(open(f"{res}/{k}.json")) for k in ("h1", "h3", "review1")); PUMP = "0001 0002 0003 0004 0005 0006 0007 0011 0016 0018 0022 0025".split(); O["pump"] = {}
for nm, ex in (("all", ()), ("wo3", ("0006", "0022", "0025"))): B = [i for i in sorted(_h3["per_patient"]) if i not in ex]; q = spearmanr([i in PUMP for i in B], [_h3["per_patient"][i]["multi"] - _h3["per_patient"][i]["cgm"] for i in B]); O["pump"][nm] = [q.statistic, q.pvalue, len(B)]
T = Z.T; O["n"] = dict(all=len(T), scan_data=int(T.scans.notna().sum()), scans_and_prev=int((T.scans.notna() & T.hypo_prev.notna()).sum()), prev=int(T.hypo_prev.notna().sum()), al80=int((T[(T.stage == "stages")].waso.notna()).sum()), pts_noscan=[i for i, g in T.groupby("pid") if g.scans.isna().all()], first=int((T.groupby("pid").cumcount() == 0).sum()))
# average cost of a false alert under the post hoc utilities, r = 0.1, for each strategy and as a contrast ratio
W = C["PL"]["wtp"]; f0 = lambda k: U(.39 * (ep - .5 * N[k][:, :2])); f1 = lambda k: U(.39 * (ep - .5 * N[k][:, :2] + .1 * N[k][:, 2:])); FPk = {k: N[k][:, 2:].sum(1) for k in N}
O["cfa_own"] = {k: float(((f1(k) - f0(k)) * W).mean() / FPk[k].mean()) for k in ("T80", "trend", "cgm", "multi")}
O["cfa_contrast"] = {k: float((((f1(k) - f0(k)) - (f1("T80") - f0("T80"))) * W).mean() / (FPk[k] - FPk["T80"]).mean()) for k in ("trend", "cgm", "multi")}; O["dfp"] = {k: float((FPk[k] - FPk["T80"]).mean()) for k in ("trend", "cgm", "multi")}
O["at"] = {k: {str(z): float((((U(.39 * ep) - f0(k)) * W) - z * FPk[k]).mean()) for z in (2.2, 3, 6.4)} for k in ("T80", "cgm", "multi")}
f = pickle.load(open(res + "/main.pkl", "rb")); t = {}
for m in ("cgm", "multi"):
    pp = np.concatenate([f[(m, i)]["p"][P[i].train] for i in ids]); yy = np.concatenate([P[i].y[P[i].train] for i in ids]); k = pp > .6; t[m] = (float(k.mean()), float(pp[k].mean()), float(yy[k].mean()), int(k.sum()))
O["top"] = t
json.dump(O, open(res + "/review3.json", "w"), indent=1, default=float)
for k, v in O.items(): print(k, json.dumps(v, default=float))
