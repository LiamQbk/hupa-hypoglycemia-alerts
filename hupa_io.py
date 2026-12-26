"""Читання сирих файлів HUPA-UCM (FreeStyle Libre – два формати експорту; Dexcom G6)."""
import csv, glob, os, re
import numpy as np, pandas as pd


def read_libre(f):
    """Повертає (історичні 15-хв покази, скани) як DataFrame[t, g]."""
    txt = open(f, encoding="utf-8-sig", errors="replace").read().replace("\r\n", "\n").replace("\r", "\n")
    lines = [l for l in txt.split("\n") if l.strip()]
    hi = next((i for i, l in enumerate(lines) if "Tipo de registro" in l), None)
    if hi is None:
        return None, None
    hdr = lines[hi]
    sep = "\t" if hdr.count("\t") > hdr.count(";") else (";" if ";" in hdr else ",")
    cols = next(csv.reader([hdr], delimiter=sep))
    find = lambda *keys: next(i for i, c in enumerate(cols) if any(k in c for k in keys))
    it, ity = find("Hora", "Sello de tiempo"), find("Tipo de registro")
    ih, isc = find("Histórico glucosa", "Historial de glucosa"), find("Glucosa leída", "Escaneo de glucosa")
    hist, scan = [], []
    for row in csv.reader(lines[hi + 1:], delimiter=sep):
        if len(row) <= max(it, ity, ih, isc):
            continue
        t = pd.to_datetime(row[it], errors="coerce", dayfirst="-" in row[it][:6] or "/" in row[it][:3])
        if pd.isna(t):
            continue
        ty = row[ity].strip()
        if ty == "0" and row[ih].strip():
            hist.append((t, float(row[ih].replace(",", "."))))
        elif ty == "1" and row[isc].strip():
            scan.append((t, float(row[isc].replace(",", "."))))
    h = pd.DataFrame(hist, columns=["t", "g"]).sort_values("t").drop_duplicates("t")
    s = pd.DataFrame(scan, columns=["t", "g"]).sort_values("t")
    return h.reset_index(drop=True), s.reset_index(drop=True)


def window_from_name(f):
    d = re.findall(r"(\d{4}-\d{2}-\d{2})", os.path.basename(f))
    if len(d) >= 2:
        return pd.Timestamp(d[0]), pd.Timestamp(d[1]) + pd.Timedelta(days=1)
    return None, None


def read_dexcom(f):
    d = pd.read_csv(f, sep=";", encoding="utf-8-sig", dtype=str)
    e = d[d.iloc[:, 2] == "Niveles estimados de glucosa"]
    t = pd.to_datetime(e.iloc[:, 1], errors="coerce")
    g = pd.to_numeric(e.iloc[:, 7].replace({"Bajo": "39", "Alto": "401"}), errors="coerce")
    eg = pd.DataFrame({"t": t, "g": g}).dropna().sort_values("t").drop_duplicates("t").reset_index(drop=True)
    alerts = d[d.iloc[:, 2] == "Alerta"].iloc[:, [3, 6, 7]]
    return eg, alerts


# ---------------------------------------------------------------------------
# Стаття 2: Fitbit, помпи, вуглеводи й інсулін (крок 1 – лише читання, без аналізу)
# Усі часи – наївний місцевий час пристрою (Мадрид, з переходом на літній час);
# годинники пристроїв між собою не синхронізовані (див. звіт покриття).
# ---------------------------------------------------------------------------

RACION_G = 10.0   # 1 «ración» (exchange) = 10 г вуглеводів – іспанська домовленість; перевірити з авторами набору


def _date_of(f):
    m = re.search(r"(\d{4}-\d{2}-\d{2})", os.path.basename(f))
    return pd.Timestamp(m.group(1)) if m else None


def _fitbit_files(pdir, kind):
    return sorted(glob.glob(os.path.join(pdir, "fitbit", f"*_{kind}_*.csv")))


def read_fitbit_minute(pdir, kind):
    """Хвилинні калорії ('cals') або кроки ('steps'): DataFrame[t, value].
    Файл – одна доба, у ньому лише час HH:MM:SS; дата – з назви файлу.
    Увага: Fitbit пише рядки й тоді, коли браслет не носили (кроки 0, калорії = базальний обмін),
    тому носіння визначати за пульсом (fitbit_wear)."""
    out = []
    for f in _fitbit_files(pdir, kind):
        d = pd.read_csv(f)
        if d.empty:
            continue
        t = _date_of(f) + pd.to_timedelta(d.iloc[:, 0].astype(str))
        out.append(pd.DataFrame({"t": t, "value": pd.to_numeric(d.iloc[:, 1], errors="coerce")}))
    if not out:
        return pd.DataFrame(columns=["t", "value"])
    return pd.concat(out).dropna().sort_values("t").drop_duplicates("t").reset_index(drop=True)


def read_fitbit_heart(pdir):
    """Пульс: DataFrame[t, hr] з нерівним кроком (зазвичай 1–15 с). Порожні файли (лише заголовок) пропускаються."""
    out = []
    for f in _fitbit_files(pdir, "heart"):
        d = pd.read_csv(f)
        if d.empty:
            continue
        t = _date_of(f) + pd.to_timedelta(d["Time"].astype(str))
        out.append(pd.DataFrame({"t": t, "hr": pd.to_numeric(d["Heart Rate"], errors="coerce")}))
    if not out:
        return pd.DataFrame(columns=["t", "hr"])
    return pd.concat(out).dropna().sort_values("t").drop_duplicates("t").reset_index(drop=True)


def fitbit_wear(hr, freq="1min"):
    """Маска носіння: True для хвилин, у яких є хоч один показ пульсу. Series з індексом-часом."""
    if hr.empty:
        return pd.Series(dtype=bool)
    s = hr.set_index("t")["hr"].resample(freq).count() > 0
    return s


_SLEEP_RE = re.compile(r"_sleep_(\d{4}-\d{2}-\d{2})_(night|nap_(\d+))(_summary)?\.csv$")


def read_fitbit_sleep(pdir):
    """Епізоди сну Fitbit. Повертає (episodes, stages).
    episodes: один рядок на файл *_summary – date_of_sleep (дата пробудження за Fitbit), kind ('night' – головний сон,
    'nap' – інші епізоди; «nap» Fitbit буває й нічним фрагментом), start, end, main, efficiency, minutes_* ,
    stage_type ('stages' – wake/light/deep/rem; 'classic' – asleep/restless/awake; старіші Fitbit і короткі епізоди).
    stages: рядки сегментів (episode_id, start, end, state) з файлів без _summary."""
    eps, stg = [], []
    for f in sorted(glob.glob(os.path.join(pdir, "fitbit", "*_sleep_*.csv"))):
        m = _SLEEP_RE.search(os.path.basename(f))
        if not m:
            continue
        kind = "night" if m.group(2) == "night" else "nap"
        eid = f"{m.group(1)}_{m.group(2)}"
        d = pd.read_csv(f)
        if m.group(4):
            for _, r in d.iterrows():
                classic = "Minutes Restless" in d.columns
                eps.append(dict(episode_id=eid, date_of_sleep=pd.Timestamp(r["Date"]), kind=kind,
                                start=pd.Timestamp(r["Start Time"]), end=pd.Timestamp(r["End Time"]),
                                main=str(r["MainSleep"]) == "True", efficiency=r["Efficiency"],
                                minutes_asleep=r["Minutes Asleep"], minutes_awake=r["Minutes Awake"],
                                minutes_in_bed=r["Minutes in Bed"],
                                minutes_light=r.get("Minutes Light", np.nan), minutes_deep=r.get("Minutes Deep", np.nan),
                                minutes_rem=r.get("Minutes REM", np.nan), minutes_restless=r.get("Minutes Restless", np.nan),
                                stage_type="classic" if classic else "stages"))
        else:
            if d.empty:
                continue
            st = pd.to_datetime(d["dateTime"])
            stg.append(pd.DataFrame({"episode_id": eid, "start": st, "end": st + pd.to_timedelta(d["Duration"], unit="s"),
                                     "state": d["State"].astype(str)}))
    E = pd.DataFrame(eps)
    if not E.empty:
        E = E.sort_values("start").reset_index(drop=True)
    S = pd.concat(stg).sort_values("start").reset_index(drop=True) if stg else pd.DataFrame(
        columns=["episode_id", "start", "end", "state"])
    return E, S


WAKE_STATES = {"wake", "awake", "restless"}


def sleep_nights(episodes, stages=None, evening_h=18, morning_h=12, max_gap_min=90, min_wake_bout_min=0):
    """Зводить епізоди сну в ночі. Кандидати ночі N (night_of = дата вечора) – епізоди, що ПОЧИНАЮТЬСЯ
    в [N evening_h:00; N+1 morning_h:00). Кандидати групуються в кластери з проміжком ≤ max_gap_min;
    ніч – кластер із головним сном (MainSleep), а якщо його немає – найдовший кластер. Решта епізодів – денний сон.
    Fitbit часто ділить ніч на «night» + «nap» (наприклад, 23:55–03:29 nap і 03:40–08:00 night), тому епізоди об'єднуються.
    Повертає одну стрічку на ніч: onset, offset, n_episodes, has_main, tst_min (сума Minutes Asleep), awake_min,
    in_bed_min, efficiency (tst / in_bed), gap_min (проміжки між епізодами), stage_type ('stages' | 'classic' | 'mixed'),
    wake_bouts (кількість сегментів wake/awake/restless ≥ min_wake_bout_min між засинанням і пробудженням; None без сегментів),
    deep_min, rem_min, light_min (лише 'stages'), n_other (епізоди-кандидати поза кластером).
    Пороги evening_h, morning_h, max_gap_min – робочі рішення кроку 1; закріпити в плані OSF."""
    if episodes is None or episodes.empty:
        return pd.DataFrame()
    E = episodes.copy()
    sh = E.start - pd.to_timedelta(evening_h, unit="h")
    E["night_of"] = sh.dt.normalize()
    E = E[(sh - E.night_of) < pd.Timedelta(hours=24 - evening_h + morning_h)]
    rows = []
    for n, g in E.groupby("night_of"):
        g = g.sort_values("start").reset_index(drop=True)
        cl = (g.start - g.end.cummax().shift()).dt.total_seconds().div(60).gt(max_gap_min).cumsum()
        if g.main.any():
            k = cl[g.main].iloc[0]
        else:
            k = g.groupby(cl).minutes_in_bed.sum().idxmax()
        n_other = int((cl != k).sum())
        g = g[cl == k]
        span = (g.end.max() - g.start.min()).total_seconds() / 60
        r = dict(night_of=n, onset=g.start.min(), offset=g.end.max(), n_episodes=len(g), has_main=bool(g.main.any()),
                 tst_min=g.minutes_asleep.sum(), awake_min=g.minutes_awake.sum(), in_bed_min=g.minutes_in_bed.sum(),
                 gap_min=max(0.0, span - g.minutes_in_bed.sum()),
                 stage_type=g.stage_type.iloc[0] if g.stage_type.nunique() == 1 else "mixed",
                 deep_min=g.minutes_deep.sum(min_count=1), rem_min=g.minutes_rem.sum(min_count=1),
                 light_min=g.minutes_light.sum(min_count=1), n_other=n_other)
        r["efficiency"] = r["tst_min"] / r["in_bed_min"] if r["in_bed_min"] else np.nan
        r["wake_bouts"] = None
        if stages is not None and not stages.empty:
            s = stages[stages.episode_id.isin(g.episode_id)]
            if len(s):
                w = s[s.state.isin(WAKE_STATES) & ((s.end - s.start) >= pd.Timedelta(minutes=min_wake_bout_min))]
                # сегменти неспання на самому початку й наприкінці ночі – не пробудження
                w = w[(w.start > r["onset"]) & (w.end < r["offset"])]
                r["wake_bouts"] = len(w)
        rows.append(r)
    return pd.DataFrame(rows)


# --------------------------- Libre: інсулін і вуглеводи ---------------------------

def read_libre_events(f, racion_g=RACION_G):
    """Ручні записи в зчитувачі / LibreLink: інсулін (тип 4) і їжа (тип 5), а також тест-смужка (тип 2)
    і зміни годинника (тип 6 у старому форматі, з колонками «Hora anterior/Hora actualizada»).
    Повертає DataFrame[t, kind, value, unit, src]: kind ∈ {rapid, long, carbs, carbs_nonnum, rapid_nonnum, strip, clock};
    вуглеводи переводяться в грами (раціони × racion_g)."""
    txt = open(f, encoding="utf-8-sig", errors="replace").read().replace("\r\n", "\n").replace("\r", "\n")
    lines = [l for l in txt.split("\n") if l.strip()]
    hi = next((i for i, l in enumerate(lines) if "Tipo de registro" in l), None)
    if hi is None:
        return pd.DataFrame(columns=["t", "kind", "value", "unit", "src"])
    hdr = lines[hi]
    sep = "\t" if hdr.count("\t") > hdr.count(";") else (";" if ";" in hdr else ",")
    cols = next(csv.reader([hdr], delimiter=sep))

    def col(*keys, exclude=()):
        return next((i for i, c in enumerate(cols) if any(k in c for k in keys) and not any(x in c for x in exclude)), None)
    it, ity = col("Hora", "Sello de tiempo", exclude=("anterior", "actualizada")), col("Tipo de registro")
    i_rap = col("Insulina de acción rápida (unidades)")
    i_rap_nn = col("Insulina de acción rápida sin valor numérico", "Insulina de acción rápida no numérica")
    i_long = col("Insulina de acción lenta (unidades)", "Insulina de acción larga (unidades)")
    i_g, i_r = col("Carbohidratos (gramos)"), col("Carbohidratos (raciones)", "Carbohidratos (porciones)")
    i_food_nn = col("Alimentos sin valor numérico", "Alimento no numérico")
    i_strip = col("Glucosa de la tira", "Tira reactiva")
    i_prev, i_new = col("Hora anterior"), col("Hora actualizada")
    num = lambda s: pd.to_numeric(str(s).replace(",", "."), errors="coerce")
    out = []
    for row in csv.reader(lines[hi + 1:], delimiter=sep):
        if len(row) <= max(it, ity):
            continue
        ty = row[ity].strip()
        if ty not in ("2", "4", "5", "6"):
            continue
        s = row[it]
        t = pd.to_datetime(s, errors="coerce", dayfirst="-" in s[:6] or "/" in s[:3])
        if pd.isna(t):
            continue
        g = lambda i: row[i].strip() if i is not None and i < len(row) else ""
        if ty == "4":
            if g(i_rap):
                out.append((t, "rapid", num(g(i_rap)), "U"))
            if g(i_long):
                out.append((t, "long", num(g(i_long)), "U"))
            if g(i_rap_nn) and not g(i_rap):
                out.append((t, "rapid_nonnum", np.nan, ""))
        elif ty == "5":
            if g(i_g):
                out.append((t, "carbs", num(g(i_g)), "g"))
            elif g(i_r):
                out.append((t, "carbs", num(g(i_r)) * racion_g, "g(rac)"))
            elif g(i_food_nn):
                out.append((t, "carbs_nonnum", np.nan, ""))
        elif ty == "2" and g(i_strip):
            out.append((t, "strip", num(g(i_strip)), "mg/dL"))
        elif ty == "6" and i_prev is not None and g(i_prev) and g(i_new):
            a = pd.to_datetime(g(i_prev), errors="coerce", dayfirst="/" in g(i_prev)[:3] and len(g(i_prev).split("/")[0]) <= 2)
            b = pd.to_datetime(g(i_new), errors="coerce", dayfirst="/" in g(i_new)[:3] and len(g(i_new).split("/")[0]) <= 2)
            out.append((t, "clock", (b - a).total_seconds() / 60 if pd.notna(a) and pd.notna(b) else np.nan, "min"))
    d = pd.DataFrame(out, columns=["t", "kind", "value", "unit"])
    d["src"] = "libre"
    return d.sort_values("t").drop_duplicates().reset_index(drop=True)


# --------------------------- Помпи ---------------------------

def _medtronic_time(d, h):
    """CareLink у HUPA пише дату трьома способами: 28/06/2018, 2018/06/28, 21/11/18."""
    d = d.strip()
    fmt = "%Y/%m/%d" if re.match(r"\d{4}/", d) else ("%d/%m/%y" if re.match(r"\d{1,2}/\d{1,2}/\d{2}$", d) else "%d/%m/%Y")
    return pd.to_datetime(d + " " + h.strip(), format=fmt + " %H:%M:%S", errors="coerce")


def read_medtronic(f, racion_g=RACION_G):
    """Експорт CareLink (Paradigm Veo 754, MiniMed 640G). Файл має секції «Pump» і (не завжди) «Sensor»,
    кожна зі своїм рядком заголовка Index;Date;Time;...; числа з десятковою крапкою.
    Повертає (events, sensor): events – DataFrame[t, kind, value, unit, src] з kind ∈
    {basal_rate (U/h, точка зміни), temp_basal (%, або U/h), temp_basal_dur (хв), bolus (U доставлено), bolus_type,
    carbs (г = exchanges × racion_g), bg_meter, suspend (подія), alarm}; sensor – DataFrame[t, g] (CGM Medtronic, якщо є)."""
    lines = open(f, encoding="utf-8-sig", errors="replace").read().replace("\r\n", "\n").replace("\r", "\n").split("\n")
    ev, sg = [], []
    cols = None
    for l in lines:
        if l.startswith("Index;"):
            cols = l.split(";")
            ix = {c: i for i, c in enumerate(cols)}
            continue
        if cols is None or not l.strip() or l.startswith("-------"):
            continue
        r = l.split(";")
        if len(r) < 3:
            continue
        t = _medtronic_time(r[1], r[2])
        if pd.isna(t):
            continue
        g = lambda c: r[ix[c]].strip() if c in ix and ix[c] < len(r) else ""
        v = lambda c: float(g(c)) if g(c) else None
        if g("Sensor Glucose (mg/dL)"):
            sg.append((t, v("Sensor Glucose (mg/dL)")))
        if g("Basal Rate (U/h)"):
            ev.append((t, "basal_rate", v("Basal Rate (U/h)"), "U/h"))
        if g("Temp Basal Amount"):
            ev.append((t, "temp_basal", v("Temp Basal Amount"), "%" if g("Temp Basal Type") == "Percent" else "U/h"))
            d = g("Temp Basal Duration (h:mm:ss)")
            if d:
                ev.append((t, "temp_basal_dur", pd.to_timedelta(d).total_seconds() / 60, "min"))
        if g("Bolus Volume Delivered (U)"):
            ev.append((t, "bolus", v("Bolus Volume Delivered (U)"), g("Bolus Type") or "U"))
        if g("BWZ Carb Input (exchanges)") and v("BWZ Carb Input (exchanges)"):
            ev.append((t, "carbs", v("BWZ Carb Input (exchanges)") * racion_g, "g(rac)"))
        if g("BG Reading (mg/dL)"):
            ev.append((t, "bg_meter", v("BG Reading (mg/dL)"), "mg/dL"))
        if g("Suspend"):
            ev.append((t, "suspend", np.nan, g("Suspend")))
        if g("Alarm"):
            ev.append((t, "alarm", np.nan, g("Alarm")))
    E = pd.DataFrame(ev, columns=["t", "kind", "value", "unit"])
    E["src"] = "medtronic"
    S = pd.DataFrame(sg, columns=["t", "g"]).sort_values("t").drop_duplicates("t").reset_index(drop=True)
    return E.sort_values("t").drop_duplicates().reset_index(drop=True), S


def read_roche(f):
    """Експорт Roche (Accu-Chek Combo / Insight, програма лікарні): Fecha (dd/mm/yyyy) + Hora (H:MM).
    Dosis Basal (UI/H) – точка зміни базалу; Unidades – болюс (Tipo de Bolo: Std/Ext/Multi або порожньо);
    Hidratos de Carbono – вуглеводи (у цих файлах – грами); Glucemia – глюкометр; Evento – Parada/Arranque (зупинка/запуск)
    і коди помилок/попереджень (E*, W*). Повертає DataFrame[t, kind, value, unit, src]."""
    d = pd.read_csv(f, sep=";", encoding="utf-8-sig", dtype=str).fillna("")
    t = pd.to_datetime(d["Fecha"] + " " + d["Hora"], format="%d/%m/%Y %H:%M", errors="coerce")
    num = lambda s: pd.to_numeric(s.str.replace(",", "."), errors="coerce")
    out = []
    for kind, c, unit in [("basal_rate", "Dosis Basal (UI/H)", "U/h"), ("bolus", "Unidades", "U"),
                          ("carbs", "Hidratos de Carbono", "g"), ("bg_meter", "Glucemia", "mg/dL")]:
        if c in d:
            x = num(d[c])
            m = x.notna() & t.notna()
            u = d["Tipo de Bolo"][m] if kind == "bolus" else unit
            out.append(pd.DataFrame({"t": t[m], "kind": kind, "value": x[m], "unit": u}))
    evc = [c for c in ("Eventos S.I.", "Evento") if c in d]
    if evc:
        e = d[evc].apply(lambda r: next((x for x in r if x), ""), axis=1)
        m = (e != "") & t.notna()
        ev = e[m]
        k = np.where(ev.isin(["Parada", "Arranque"]), "suspend", "alarm")
        out.append(pd.DataFrame({"t": t[m], "kind": k, "value": np.nan, "unit": ev}))
    E = pd.concat(out) if out else pd.DataFrame(columns=["t", "kind", "value", "unit"])
    E["src"] = "roche"
    return E.sort_values("t").drop_duplicates().reset_index(drop=True)


def basal_series(events, start, end, freq="5min"):
    """Ступінчастий базал (U/h) на сітці freq з точок зміни basal_rate; зупинки помпи (suspend
    USER_/ALARM_/NOTSEATED_SUSPEND, Parada) → 0 до наступного NORMAL_PUMPING/Arranque.
    Тимчасовий базал НЕ враховано (у Medtronic – відсоток із тривалістю; додати, якщо знадобиться для П1)."""
    idx = pd.date_range(pd.Timestamp(start).floor(freq), end, freq=freq)
    b = events[events.kind == "basal_rate"].drop_duplicates("t", keep="last").set_index("t")["value"]
    s = b.reindex(b.index.union(idx)).sort_index().ffill().reindex(idx)
    sp = events[events.kind == "suspend"].sort_values("t")
    on = None
    for t, u in zip(sp.t, sp.unit):
        stop = u in ("Parada",) or u.endswith("_SUSPEND")
        if stop and on is None:
            on = t
        elif not stop and on is not None:
            s[(s.index >= on) & (s.index < t)] = 0.0
            on = None
    return s


# --------------------------- Збір по пацієнту ---------------------------

def read_patient(root, pid):
    """Усі сирі джерела одного пацієнта. root – каталог «HUPA-UCM Diabetes Dataset»."""
    pdir = os.path.join(root, "Raw_Data", pid)
    P = dict(pid=pid)
    lf = sorted(glob.glob(os.path.join(pdir, "free_style_sensor", "*.csv")))
    H, Sc, Ev = [], [], []
    for f in lf:
        h, s = read_libre(f)
        if h is not None:
            H.append(h); Sc.append(s)
        Ev.append(read_libre_events(f))
    P["libre_hist"] = pd.concat(H).sort_values("t").drop_duplicates("t").reset_index(drop=True) if H else None
    P["libre_scan"] = pd.concat(Sc).sort_values("t").drop_duplicates().reset_index(drop=True) if Sc else None
    P["libre_events"] = pd.concat(Ev).drop_duplicates().sort_values("t").reset_index(drop=True) if Ev else None
    pump = None
    for f in glob.glob(os.path.join(pdir, "medtronic_insulin_pump", "*.csv")):
        pump, P["medtronic_sensor"] = read_medtronic(f)
        P["pump_brand"] = "medtronic"
    for f in glob.glob(os.path.join(pdir, "roche_insulin_pump", "*.csv")):
        pump = read_roche(f)
        P["pump_brand"] = "roche"
        P["pump_no_insulin"] = "no_insulin" in os.path.basename(f)
    P["pump"] = pump
    dx = glob.glob(os.path.join(pdir, "dexcom", "*.csv"))
    P["dexcom"] = read_dexcom(dx[0])[0] if dx else None
    P["hr"] = read_fitbit_heart(pdir)
    P["steps"] = read_fitbit_minute(pdir, "steps")
    P["cals"] = read_fitbit_minute(pdir, "cals")
    P["sleep_episodes"], P["sleep_stages"] = read_fitbit_sleep(pdir)
    return P
