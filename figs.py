"""Figures 1-3. python figs.py <resdir> <outdir>"""
import sys, json
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
r, o = sys.argv[1:3]; h1, h2, h3 = (json.load(open(f"{r}/{k}.json")) for k in ("h1", "h2", "h3"))
INK, MUT, B, O, A = "#191919", "#666666", "#257de0", "#f47230", "#00b894"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.edgecolor": "#b5b5b5", "axes.labelcolor": INK, "xtick.color": MUT, "ytick.color": MUT, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#ececec", "grid.linewidth": .7, "axes.axisbelow": True, "legend.frameon": False})
def save(f, n): f.savefig(f"{o}/{n}.png", dpi=600, bbox_inches="tight", facecolor="white"); plt.close(f)
T = lambda ax, l, t: ax.set_title(f"{l}  {t}", loc="left", fontsize=9, color=INK, fontweight="bold")
NUM = lambda ax, i, d, x: ax.text(x, -i, f"{d['est']:.1f} ({d['lo']:.1f} to {d['hi']:.1f})".replace("-", "−"), va="center", fontsize=7, color=INK, clip_on=False)
# Figure 1
f, (a, b) = plt.subplots(1, 2, figsize=(9, 3.6), gridspec_kw=dict(width_ratios=[1.2, 1], wspace=.85)); c = h1["curve"]; s = h1["main"]["sum"]
for k, col, l in (("cgm", B, "CGM-only model"), ("multi", O, "Multimodal model")):
    q = np.array([x for x in c[k] if x[0] > 0]); a.plot(q[:, 0], 100 * q[:, 1], color=col, lw=2, label=l); a.plot(s[k]["fa_day"], s[k]["det15"], "o", ms=8, color=col, mec="white", mew=1.5)
t = np.array(c["thr"]); a.plot(t[:, 0], 100 * t[:, 1], "s--", ms=5, lw=1, color=MUT, label="Fixed threshold")
for x in t[:5]: a.annotate(f"{int(x[2])}", (x[0], 100 * x[1]), xytext=(7, 2) if x[2] == 70 else (5, -10), textcoords="offset points", fontsize=7.5, color=MUT)
a.plot(s["trend"]["fa_day"], s["trend"]["det15"], "D", ms=7, color=A, mec="white", mew=1.2, label="Two-point trend forecast", ls="none")
a.set_xlim(-.08, 5); a.set_ylim(0, 102); a.set_xlabel("False alerts per patient-day"); a.set_ylabel("Episodes detected ≥ 15 min ahead, %"); a.legend(loc="lower right", fontsize=7.5); T(a, "A", "Sensitivity against false alerts")
R = [("Primary analysis", "main"), ("Equal-weight matching", "eqw"), ("Gradient boosting", "gb"), ("All 23 patients", "all23"), ("Level 2 (< 54 mg/dL)", "level2"), ("First 28 days of long records", "trunc28"), ("Ration = 12 g", "carb12"), ("Insulin action 3 h", "iob3"), ("Insulin action 5 h", "iob5"), ("Without sparse insulin logs", "nomdi3"), ("Without DST weeks", "dst")]
b.axvspan(-5, 5, color="#f3f3f3", zorder=0); b.axvline(0, color="#8a8a8a", lw=1)
for i, (l, k) in enumerate(R): d = h1[k]["H1"]; NUM(b, i, d, 8.4); b.plot([d["lo"], d["hi"]], [-i, -i], color=INK if i == 0 else MUT, lw=2); b.plot(d["est"], -i, "o", ms=7 if i == 0 else 5.5, color=INK if i == 0 else MUT, mec="white")
b.set_yticks([-i for i in range(len(R))], [l for l, _ in R]); b.tick_params(axis="y", length=0, labelcolor=INK, labelsize=7.5); b.grid(axis="y", visible=False); b.set_xlim(-8, 8); b.set_xlabel("Multimodal − CGM-only, percentage points"); b.text(8.4, .75, "Estimate (95% CI)", fontsize=7, color=MUT); T(b, "B", "Added value of extra signals"); save(f, "Koshovyi_Figure_1")
# Figure 2
f, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.3), gridspec_kw=dict(width_ratios=[1.35, 1], wspace=.28)); d = pd.DataFrame(h3["curve"])
for k, col, l, ls in (("multi", O, "Multimodal model", "-"), ("cgm", B, "CGM-only model", (0, (6, 1.5))), ("trend", A, "Two-point trend forecast", "-."), ("T80", MUT, "Threshold 80 mg/dL", (0, (2.5, 2))), ("T70", "#a8a8a8", "Threshold 70 mg/dL", ":")): a.plot(d.r, d[k], color=col, lw=1.6 if k in ("T80", "T70") else 2, ls=ls, label=l)
a.axhline(0, color=INK, lw=.9); a.text(.41, 14, "no alerts", fontsize=7.5, color=MUT); a.axvline(.1, color="#b5b5b5", lw=1, ls=":"); a.text(.105, 203, "base case", fontsize=7.5, color=MUT); a.set_xlim(0, .5); a.set_ylim(-250, 215)
a.set_xlabel("Cost ratio r (false alert / prevented episode)"); a.set_ylabel("Net benefit, prevented-episode\nequivalents per patient-year"); a.legend(fontsize=7.5, loc="lower left"); T(a, "A", "Decision curve")
p = h3["per_patient"]; ids = sorted(p, key=lambda i: p[i]["multi"] - p[i]["T80"])
for j, i in enumerate(ids):
    x, y = p[i]["multi"] - p[i]["T80"], p[i]["multi"] - p[i]["cgm"]; b.plot([x, y], [j, j], color="#d9d9d9", lw=1.2, zorder=1); b.plot(x, j, "s", ms=5.5, color=MUT, mec="white", label="vs threshold 80" if j == 0 else None); b.plot(y, j, "o", ms=6, color=B, mec="white", label="vs CGM-only model" if j == 0 else None)
b.axvline(0, color="#8a8a8a", lw=1); b.set_yticks(range(len(ids)), ids); b.tick_params(axis="y", length=0, labelsize=7); b.grid(axis="y", visible=False); b.set_xlabel("Net-benefit difference, multimodal model\n(episode equivalents per patient-year)"); b.set_ylabel("Patient"); b.legend(fontsize=7.5, loc="upper left", bbox_to_anchor=(0, -.24), ncol=2, handletextpad=.2, columnspacing=1); T(b, "B", "Who gains?"); save(f, "Koshovyi_Figure_2")
# Figure 3
f, (a, b) = plt.subplots(1, 2, figsize=(8.6, 3.3), gridspec_kw=dict(width_ratios=[1, 1.15], wspace=.8)); N = pd.read_csv(f"{r}/h2_nights.csv", dtype={"pid": str}); N = N[(N.stage == "stages")].dropna(subset=["waso", "hypo"])
g = N.groupby(["pid", "hypo"]).waso.agg(["mean", "size"]).unstack(); q = g["mean"].dropna()
for i in q.index: a.plot([0, 1], q.loc[i], "-", color="#c4c4c4", lw=1); a.plot([0, 1], q.loc[i], "o", ms=5, color=MUT, mec="white", mew=.8)
a.set_xticks([0, 1], ["Without", "With"]); a.set_xlim(-.25, 1.25); a.set_ylim(0, None); a.set_xlabel("Nocturnal hypoglycemia (00:00–06:00)"); a.set_ylabel("Mean WASO, min"); a.grid(axis="x", visible=False); T(a, "A", f"Patient means (n = {len(q)})")
R = [("Primary (clock-based)", "main"), ("Onset during sleep", "sleepbased"), ("Level 2 (< 54 mg/dL)", "level2"), ("Classic nights included", "classic"), ("Merge gap 60 min", "gap60"), ("Merge gap 120 min", "gap120"), ("First 28 nights", "trunc28"), ("Without DST weeks", "dst"), ("Without patient 0027 *", "no0027"), ("Onset 00:00–02:59 *", "early"), ("Onset 03:00–05:59 *", "late")]; h2 = {**h2, **json.load(open(f"{r}/review2.json"))["earlylate"]}
b.axvspan(-10, 10, color="#f3f3f3", zorder=0); b.axvline(0, color="#8a8a8a", lw=1)
for i, (l, k) in enumerate(R): d = h2[k]; NUM(b, i, d, 12.6); b.plot([d["lo"], d["hi"]], [-i, -i], color=INK if i == 0 else MUT, lw=2); b.plot(d["est"], -i, "o", ms=7 if i == 0 else 5.5, color=INK if i == 0 else MUT, mec="white")
b.set_yticks([-i for i in range(len(R))], [l for l, _ in R]); b.tick_params(axis="y", length=0, labelcolor=INK, labelsize=7.5); b.grid(axis="y", visible=False); b.set_xlim(-12, 12); b.set_xlabel("Within-person difference in WASO, min"); b.text(12.6, .75, "Estimate (95% CI)", fontsize=7, color=MUT); T(b, "B", "Mixed-model estimates"); save(f, "Koshovyi_Figure_3")

# Supplement: flow diagram and calibration
v1, v2 = (json.load(open(f"{r}/review{k}.json")) for k in (1, 2)); fn = v2["flow_nights"]; co = v2["cohort"]; H = [i for i in h1["pp"]]
f, a = plt.subplots(figsize=(7.4, 5.4)); a.axis("off"); a.set_xlim(0, 10); a.set_ylim(0, 10)
def box(x, y, w, h, t, fc="white"): a.add_patch(plt.Rectangle((x - w / 2, y - h / 2), w, h, fc=fc, ec=MUT, lw=1, zorder=3)); a.text(x, y, t, ha="center", va="center", fontsize=7, color=INK, zorder=4)
def arr(x, y, x2, y2): a.annotate("", (x2, y2), (x, y), arrowprops=dict(arrowstyle="-|>", color=MUT, lw=1))
ea, ha = sum(c["allep"] for c in co.values()), sum(co[i]["allep"] for i in H); ee, he = sum(c["ep"] for c in co.values()), sum(co[i]["ep"] for i in H)
box(5, 9.4, 4.4, .8, "HUPA-UCM dataset: 25 patients"); arr(5, 9, 5, 7.85); box(8.2, 8.45, 3.2, .7, "Excluded: 2 patients with mostly\ninterpolated glucose", "#f3f3f3"); arr(5, 8.45, 6.6, 8.45); box(5, 7.45, 4.4, .8, "23 patients with usable CGM"); arr(3.6, 7.05, 2.4, 6.2); arr(6.4, 7.05, 7.6, 6.2)
box(2.4, 5.6, 4.3, 1.15, f"Alert analysis: 17 patients\n(6 excluded: insufficient numeric insulin data)\n{sum(co[i]['days'] for i in H):.0f} days of valid CGM"); arr(2.4, 5.02, 2.4, 4.3); box(2.4, 3.8, 4.3, .95, f"{ha} episodes <70 mg/dL detected"); arr(2.4, 3.32, 2.4, 1.6); box(3.6, 2.45, 2.1, .75, f"Excluded: {ha - he} touching\na gap >30 min", "#f3f3f3"); box(2.4, 1.1, 4.3, .95, f"{he} evaluable episodes")
box(7.6, 5.6, 4.3, 1.15, f"Sleep analysis: 23 patients\n{fn['all_nights']} calendar nights in the CGM period"); arr(7.6, 5.02, 7.6, 1.6)
box(7.6, 3.3, 4.3, 2.3, f"Excluded nights: {fn['all_nights'] - fn['final']}\nno Fitbit sleep record: {fn['all_nights'] - fn['sleep_record']}\nless than 3 h of sleep: {fn['not3h']}\nno sleep stages: {fn['nostages']}\nCGM coverage below 70%, 00:00–06:00: {fn['lowcgm']}", "#f3f3f3"); box(7.6, 1.1, 4.3, .95, f"{fn['final']} nights, {h2['main']['n_exp']} with nocturnal hypoglycemia"); save(f, "FigS1")
f, ax = plt.subplots(1, 2, figsize=(7, 3.3), sharey=True, gridspec_kw=dict(wspace=.12))
for a, k, t in zip(ax, ("main", "gb"), ("Logistic regression", "Gradient boosting")):
    a.plot([5e-4, 1], [5e-4, 1], color="#8a8a8a", lw=1)
    for m, col, l, mk in (("cgm", B, "CGM-only", "o"), ("multi", O, "Multimodal", "s")): q = np.array(v1["calbins"][f"{k}_{m}"]); a.plot(q[:, 0], q[:, 1], mk + "-", color=col, lw=1.4, ms=5, mec="white", label=l)
    a.set_xscale("log"); a.set_yscale("log"); a.set_xlabel("Predicted risk"); T(a, "AB"[k == "gb"], t)
ax[0].set_ylabel("Observed frequency"); ax[0].legend(fontsize=7.5); save(f, "FigS2")
