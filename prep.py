"""Step 1: read raw HUPA-UCM files, correct clocks, build the 15-min grid, nights and events (preregistration items 12-15).
Usage: python prep.py "<HUPA-UCM Diabetes Dataset>" <cache_dir>"""
import sys, os, glob, pickle
from multiprocessing import Pool
import numpy as np, pandas as pd
from hupa_io import read_patient, sleep_nights
NO_CGM = {"HUPA0009P", "HUPA0010P"}
T = pd.Timestamp; H1 = pd.Timedelta(hours=1)

def fix_clock(d, pid):
    """Libre clock -> Fitbit clock (item 13)."""
    if d is None or not len(d): return d
    d = d.copy()
    if pid == "HUPA0014P":
        d.loc[d.t < T("2018-11-09"), "t"] -= H1
    if pid == "HUPA0017P":
        d.loc[d.t >= T("2019-03-31 02:00"), "t"] += H1
    return d.sort_values("t").reset_index(drop=True)

def lin_on_board(grid, ev, hours):
    g = grid.values.astype("datetime64[s]").astype(float) / 3600; out = np.zeros(len(g))
    for t, v in zip(ev.t.values.astype("datetime64[s]").astype(float) / 3600, ev.value.values):
        i, j = np.searchsorted(g, t), np.searchsorted(g, t + hours)
        out[i:j] += v * (1 - (g[i:j] - t) / hours)
    return out

def since(grid, ts, cap=360):
    ts = np.sort(ts.values.astype("datetime64[s]").astype(float)); g = grid.values.astype("datetime64[s]").astype(float)
    if not len(ts): return np.full(len(g), float(cap))
    i = np.searchsorted(ts, g, side="right") - 1
    return np.where(i >= 0, np.minimum((g - ts[np.maximum(i, 0)]) / 60, cap), cap)

def one(a):
    root, pid, out = a
    pp = pd.read_csv(os.path.join(root, "Preprocessed", pid + ".csv"), sep=";", usecols=["time"], parse_dates=["time"])
    s, e = pp.time.min(), pp.time.max()
    P = read_patient(root, pid)
    for k in ("libre_hist", "libre_scan", "libre_events"): P[k] = fix_clock(P[k], pid)
    if pid == "HUPA0015P": e = min(e, T("2019-03-30 23:59:59"))
    grid = pd.date_range(s.ceil("15min"), e.floor("15min"), freq="15min")
    G = pd.DataFrame(index=grid)
    h = P["libre_hist"]; h = h[(h.t >= s) & (h.t <= e)] if h is not None else pd.DataFrame({"t": [], "g": []})
    g = pd.Series(h.g.clip(40, 500).values, index=pd.DatetimeIndex(h.t).ceil("15min"))
    G["g"] = g[~g.index.duplicated(keep="last")].reindex(grid)
    # wearable, minute level; information up to the grid time only
    hr = P["hr"]; hr = hr[(hr.hr >= 30) & (hr.hr <= 220)]
    mi = pd.date_range(s.floor("D") - pd.Timedelta(days=0), e.ceil("15min"), freq="min")
    m = hr.set_index("t").hr.resample("min").mean().reindex(mi); worn = m.notna()
    st = P["steps"].set_index("t").value.reindex(mi).where(worn); ca = P["cals"].set_index("t").value.reindex(mi).where(worn)
    def roll(x, n, f, mp=.5):
        r = getattr(x.rolling(n, min_periods=max(1, int(n * mp))), f)(); r.index = r.index + pd.Timedelta(minutes=1); return r.reindex(grid)
    hr30, hr15 = roll(m, 30, "mean"), roll(m, 15, "mean")
    band = m.index.hour // 3; base = pd.Series(np.nan, index=grid); days = grid.normalize()
    mv = m.values; md = m.index.normalize()
    for d in days.unique():
        w = (md >= d - pd.Timedelta(days=7)) & (md < d)
        if w.any():
            b = pd.Series(mv[w]).groupby(band[w]).median()
            k = days == d; base[k] = pd.Series(grid[k].hour // 3).map(b).values
    G["hr_dev"] = (hr30 - base).values; G["hr_d15"] = hr15.values - hr15.shift(1).values
    G["steps30"] = np.log1p(roll(st, 30, "mean") * 30); G["steps60"] = np.log1p(roll(st, 60, "mean") * 60); G["cal30"] = roll(ca, 30, "mean") * 30
    # insulin and carbohydrates: pump export if present, else manual entries
    ev, pu = P["libre_events"], P["pump"]
    E0 = pd.DataFrame({"t": pd.Series(dtype="datetime64[ns]"), "kind": [], "value": []})
    ev = E0 if ev is None else ev
    insrc = "none"; bol = E0
    if pu is not None and not P.get("pump_no_insulin"):
        bol = pu[(pu.kind == "bolus") & (pu.value > 0)]; insrc = "pump"
    elif (ev.kind == "rapid").sum() > 5: bol = ev[ev.kind == "rapid"]; insrc = "mdi"
    carb = pu[(pu.kind == "carbs") & (pu.value > 0)] if pu is not None else E0
    if not len(carb): carb = ev[(ev.kind == "carbs") & (ev.value > 0)]
    marks_b = pd.concat([bol.t, ev[ev.kind == "rapid_nonnum"].t]); marks_c = pd.concat([carb.t, ev[ev.kind == "carbs_nonnum"].t])
    bol, carb = bol.dropna(subset=["value"]), carb.dropna(subset=["value"])
    for h_ in (3, 4, 5): G[f"iob{h_}"] = lin_on_board(grid, bol, h_)
    G["cob"] = lin_on_board(grid, carb, 3); G["t_bolus"] = since(grid, marks_b); G["t_meal"] = since(grid, marks_c)
    # nights
    Ns = {}
    ep = P["sleep_episodes"]; ep = ep[(ep.end - ep.start) <= pd.Timedelta(hours=16)]
    for gap in (60, 90, 120):
        N = sleep_nights(ep, P["sleep_stages"], max_gap_min=gap)
        N = N[(N.night_of >= s.normalize()) & (N.night_of < e.normalize())].copy() if len(N) else N
        W = []
        for _, r in N.iterrows():
            q = P["sleep_stages"]; q = q[(q.start >= r.onset) & (q.end <= r.offset + pd.Timedelta(minutes=2))]
            z = q[~q.state.isin(["wake", "awake"])]
            if z.empty: W.append((pd.NaT, pd.NaT, np.nan)); continue
            a0, b0 = z.start.min(), z.end.max()
            tl = pd.date_range(a0, b0, freq="30s", inclusive="left"); aw = np.ones(len(tl), bool)
            tv = tl.values
            for x, y in zip(z.start.values, z.end.values): aw[np.searchsorted(tv, x):np.searchsorted(tv, y)] = False
            for x, y, u in zip(q.start.values, q.end.values, q.state):
                if u in ("wake", "awake"): aw[np.searchsorted(tv, x):np.searchsorted(tv, y)] = True
            W.append((a0, b0, aw.sum() / 2))
        N["sl_on"], N["sl_off"], N["waso"] = zip(*W) if W else ((), (), ())
        Ns[gap] = N
    sc = P["libre_scan"]; sc = sc[(sc.t >= s) & (sc.t <= e)] if sc is not None else sc
    steps_h = st.resample("h").sum(min_count=30)
    R = dict(pid=pid, start=s, end=e, G=G, insulin=insrc, carb=carb, nights=Ns, scans=sc, steps_h=steps_h, dex=P["dexcom"],
             n_bol=len(bol), therapy="pump" if pu is not None else "mdi")
    pickle.dump(R, open(os.path.join(out, pid + ".pkl"), "wb"))
    return pid, len(G), int(G.g.notna().sum()), insrc, len(bol), len(carb), len(Ns[90])

if __name__ == "__main__":
    root, out = sys.argv[1:3]; os.makedirs(out, exist_ok=True)
    pids = sorted((os.path.basename(p)[:-4] for p in glob.glob(os.path.join(root, "Preprocessed", "*.csv"))), key=lambda p: -(p > "HUPA0025P"))
    with Pool(4) as pool:
        for r in pool.imap_unordered(one, [(root, p, out) for p in pids if p not in NO_CGM]): print(*r, flush=True)
