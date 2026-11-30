"""Модуль подготовки данных (требования ФТ-1 – ФТ-4, ТД-1 – ТД-7).

1. Загрузка выгрузок систем-источников.
2. Проверка качества: пропуски, дубликаты, недопустимые значения, противоречия, аномалии.
3. Исправление ошибок, которые можно восстановить по другим месяцам того же работника.
4. Псевдонимизация: табельный номер заменяется условным ключом, ФИО удаляется,
   таблица соответствия и пол сохраняются отдельно (ADR-6).
5. Формирование ежемесячных срезов с признаками и целевой переменной.
6. Формирование помесячных рядов по бизнес-блокам для прогнозирования.
7. Сохранение результатов в SQLite.
"""
import hashlib
import os
import sqlite3

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

DATA_END = pd.Timestamp("2026-11-01")   # первый день после последнего месяца данных
HORIZON_MONTHS = 6                       # горизонт прогноза увольнения
DATE_COLS = {
    "easup_staff_monthly": ["report_date", "birth_date", "hire_date", "position_start_date",
                            "last_promotion_date", "manager_start_date"],
    "easup_dismissals": ["dismissal_date"],
    "estaff_vacancies": ["open_date", "close_date"],
    "sdo_completions": ["completion_date"],
    "portal_adaptation_survey": ["survey_date"],
}


# ---------------------------------------------------------------- 1. загрузка (ФТ-1)
def load_raw(folder: str = "data/raw") -> dict:
    raw = {}
    for name, cols in DATE_COLS.items():
        raw[name] = pd.read_csv(os.path.join(folder, f"{name}.csv"), parse_dates=cols)
    raw["sdo_catalog"] = pd.read_csv(os.path.join(folder, "sdo_catalog.csv"))
    return raw


# ---------------------------------------------------------------- 2. проверка качества (ФТ-2)
def quality_check(staff: pd.DataFrame, contamination: float = 0.005, seed: int = 0):
    """Возвращает таблицу найденных проблем: tab_no, report_date, тип проблемы, колонка."""
    issues = []

    def add(mask, kind, col):
        sub = staff.loc[mask, ["tab_no", "report_date"]].copy()
        sub["issue"] = kind
        sub["column"] = col
        issues.append(sub)

    for col in ["tab_no", "report_date", "business_block", "job_level", "hire_date", "monthly_income_rub"]:
        add(staff[col].isna(), "пропуск значения", col)
    add(staff.duplicated(keep="first"), "дубликат строки", "все")
    add(~staff["job_level"].isin([1, 2, 3, 4, 5]) & staff["job_level"].notna(), "недопустимое значение", "job_level")
    add(staff["annual_rating"].notna() & ~staff["annual_rating"].isin([1, 2, 3, 4, 5]), "недопустимое значение", "annual_rating")
    add(staff["monthly_income_rub"] <= 0, "недопустимое значение", "monthly_income_rub")
    add(staff["overtime_hours"] < 0, "недопустимое значение", "overtime_hours")
    add(staff["hire_date"] > staff["report_date"], "противоречие дат", "hire_date")
    add(staff["birth_date"] > staff["hire_date"] - pd.DateOffset(years=16), "противоречие дат", "birth_date")

    # аномалии: изолирующий лес по числовым признакам (записи без явных ошибок)
    ok = staff["monthly_income_rub"].notna() & staff["job_level"].isin([1, 2, 3, 4, 5])
    s = staff.loc[ok]
    rel = s["monthly_income_rub"] / s.groupby(["report_date", "job_level"])["monthly_income_rub"].transform("median")
    X = np.column_stack([np.log(rel), s["overtime_hours"],
                         (s["report_date"] - s["birth_date"]).dt.days / 365.25, s["job_level"]])
    iso = IsolationForest(n_estimators=200, contamination=contamination, random_state=seed).fit(X)
    flag = pd.Series(False, index=staff.index)
    flag.loc[s.index] = iso.predict(X) == -1
    add(flag, "аномальная запись (изолирующий лес)", "доход, сверхурочные, возраст")
    return pd.concat(issues, ignore_index=True)


def quality_summary(staff, issues):
    t = issues.groupby(["issue", "column"]).size().rename("Записей").reset_index()
    t["Доля, %"] = (t["Записей"] / len(staff) * 100).round(3)
    return t.rename(columns={"issue": "Тип проблемы", "column": "Колонка"})


def contradiction_share(staff, issues):
    """Доля записей с ошибками, кроме аномалий (правило ТД-6: при доле более 1 % обучение не запускается)."""
    hard = issues[issues["issue"] != "аномальная запись (изолирующий лес)"]
    return hard[["tab_no", "report_date"]].drop_duplicates().shape[0] / len(staff)


def detection_rate(issues, injected):
    """Доля внесенных ошибок, найденных проверкой (по табельному номеру, дате среза и типу)."""
    kind_map = {"пропуск дохода": ("пропуск значения", "monthly_income_rub"),
                "недопустимый уровень должности": ("недопустимое значение", "job_level"),
                "дата приема позже даты среза": ("противоречие дат", "hire_date"),
                "дубликат строки": ("дубликат строки", "все")}
    rows = []
    for et, (iss, col) in kind_map.items():
        inj = injected[injected["error_type"] == et][["tab_no", "report_date"]]
        found = issues[(issues["issue"] == iss) & (issues["column"] == col)][["tab_no", "report_date"]].drop_duplicates()
        hit = inj.merge(found, on=["tab_no", "report_date"], how="inner").shape[0]
        rows.append((et, len(inj), hit, round(hit / max(len(inj), 1) * 100, 1)))
    t = pd.DataFrame(rows, columns=["Тип внесенной ошибки", "Внесено", "Найдено", "Доля найденных, %"])
    total = t[["Внесено", "Найдено"]].sum()
    t.loc[len(t)] = ["Всего", total["Внесено"], total["Найдено"], round(total["Найдено"] / total["Внесено"] * 100, 1)]
    return t


# ---------------------------------------------------------------- 3. исправление
def repair(staff: pd.DataFrame) -> pd.DataFrame:
    """Удаляет дубликаты и восстанавливает значения по соседним месяцам того же работника."""
    st = staff.drop_duplicates().sort_values(["tab_no", "report_date"]).copy()
    st.loc[~st["job_level"].isin([1, 2, 3, 4, 5]), "job_level"] = np.nan
    st.loc[st["hire_date"] > st["report_date"], "hire_date"] = pd.NaT
    g = st.groupby("tab_no")
    for col in ["job_level", "monthly_income_rub"]:
        st[col] = g[col].transform(lambda x: x.ffill().bfill())
    # дата приема у работника одна: берется самое частое значение по его срезам
    st["hire_date"] = g["hire_date"].transform(lambda x: x.mode().iloc[0] if x.notna().any() else pd.NaT)
    st = st.dropna(subset=["job_level", "monthly_income_rub", "hire_date"])
    st["job_level"] = st["job_level"].astype(int)
    return st.reset_index(drop=True)


# ---------------------------------------------------------------- 4. псевдонимизация (ФТ-3)
def pseudonymize(raw: dict, staff: pd.DataFrame, salt: str):
    """Заменяет табельный номер ключом, удаляет ФИО. Возвращает данные, таблицу соответствия и пол."""
    tabs = pd.Series(sorted(set(staff["tab_no"]) | set(raw["easup_dismissals"]["tab_no"])))
    key = tabs.map(lambda t: "E" + hashlib.sha256(f"{salt}{t}".encode()).hexdigest()[:10])
    mapping = pd.DataFrame({"tab_no": tabs, "emp_key": key})
    m = dict(zip(mapping["tab_no"], mapping["emp_key"]))
    protected = staff.drop_duplicates("tab_no")[["tab_no", "gender"]].assign(emp_key=lambda d: d["tab_no"].map(m))
    protected = protected[["emp_key", "gender"]]

    out = {}
    out["staff"] = staff.drop(columns=["fio", "gender"]).assign(emp_key=lambda d: d["tab_no"].map(m)).drop(columns="tab_no")
    for name in ["easup_dismissals", "sdo_completions", "portal_adaptation_survey"]:
        out[name] = raw[name].assign(emp_key=lambda d: d["tab_no"].map(m)).drop(columns="tab_no")
    vac = raw["estaff_vacancies"].copy()
    vac["hired_emp_key"] = vac["hired_tab_no"].map(m)
    out["estaff_vacancies"] = vac.drop(columns="hired_tab_no")
    out["sdo_catalog"] = raw["sdo_catalog"]
    return out, mapping, protected


# ---------------------------------------------------------------- 5. срезы и признаки (ФТ-4)
FEATURES = ["overtime", "overtime_hours", "income_rel", "job_level", "age", "tenure", "years_in_role",
            "years_since_promo", "years_with_mgr", "total_work_years", "num_prev_employers",
            "courses_12m", "annual_rating", "has_rating", "first_year", "adapt_score", "has_adapt"]


def build_snapshots(d: dict) -> pd.DataFrame:
    st = d["staff"].copy()
    yrs = lambda a, b: (a - b).dt.days / 365.25
    snap = pd.DataFrame({
        "emp_key": st["emp_key"], "month": st["report_date"], "business_block": st["business_block"],
        "job_level": st["job_level"],
        "age": yrs(st["report_date"], st["birth_date"]).round(2),
        "tenure": yrs(st["report_date"], st["hire_date"]).clip(lower=0).round(2),
        "years_in_role": yrs(st["report_date"], st["position_start_date"]).clip(lower=0).round(2),
        "years_since_promo": yrs(st["report_date"], st["last_promotion_date"]).clip(lower=0).round(2),
        "years_with_mgr": yrs(st["report_date"], st["manager_start_date"]).clip(lower=0).round(2),
        "num_prev_employers": st["num_prev_employers"],
        "overtime_hours": st["overtime_hours"],
    })
    snap["total_work_years"] = (st["prior_experience_years"] + snap["tenure"]).round(2)
    snap["overtime"] = (snap["overtime_hours"] > 0).astype(int)
    snap["income_rel"] = (st["monthly_income_rub"] /
                          st.groupby(["report_date", "job_level"])["monthly_income_rub"].transform("median")).round(3)
    snap["has_rating"] = st["annual_rating"].notna().astype(int)
    snap["annual_rating"] = st["annual_rating"].fillna(3)
    snap["first_year"] = (snap["tenure"] < 1).astype(int)

    # курсы за 12 месяцев до среза (до 2024 года история СДО отсутствует - пересчет на полный год)
    snap = snap.sort_values(["emp_key", "month"]).reset_index(drop=True)
    comp = d["sdo_completions"].copy()
    comp["month"] = comp["completion_date"].dt.to_period("M").dt.to_timestamp()
    cnt = comp.groupby(["emp_key", "month"]).size().rename("n")
    snap = snap.merge(cnt, on=["emp_key", "month"], how="left").fillna({"n": 0})
    cs = snap.groupby("emp_key")["n"].cumsum() - snap["n"]                # курсы до текущего месяца
    cs12 = cs - snap.groupby("emp_key")["n"].transform(lambda x: x.cumsum().shift(12)).fillna(0)
    obs = snap.groupby("emp_key").cumcount().clip(upper=12)              # месяцев наблюдения до среза
    snap["courses_12m"] = np.where(obs > 0, (cs12 * 12 / np.maximum(obs, 6)).round(1), 0.0)
    snap = snap.drop(columns="n")

    # опрос об адаптации: учитывается после даты опроса, только в первый год работы
    sv = d["portal_adaptation_survey"][["emp_key", "survey_date", "score"]]
    snap = snap.merge(sv, on="emp_key", how="left")
    known = (snap["survey_date"] <= snap["month"]) & (snap["first_year"] == 1)
    snap["has_adapt"] = known.astype(int)
    snap["adapt_score"] = np.where(known, snap["score"], 0)
    snap = snap.drop(columns=["survey_date", "score"])

    # целевая переменная: увольнение в течение 6 месяцев после среза (ТД-3)
    dism = d["easup_dismissals"][["emp_key", "dismissal_date", "reason"]]
    snap = snap.merge(dism, on="emp_key", how="left")
    end = snap["month"] + pd.DateOffset(months=HORIZON_MONTHS)
    snap["target_6m"] = ((snap["dismissal_date"] >= snap["month"]) & (snap["dismissal_date"] < end)).astype(int)
    snap["label_known"] = (end <= DATA_END).astype(int)
    snap = snap.drop(columns=["dismissal_date", "reason"])
    return snap[["emp_key", "month", "business_block"] + FEATURES + ["target_6m", "label_known"]]


# ---------------------------------------------------------------- 6. ряды по бизнес-блокам
def build_monthly_series(d: dict) -> pd.DataFrame:
    st, dism, vac = d["staff"], d["easup_dismissals"], d["estaff_vacancies"]
    months = pd.period_range(st["report_date"].min(), "2026-10", freq="M")
    blk = st.drop_duplicates("emp_key", keep="last").set_index("emp_key")["business_block"]
    dism = dism.assign(business_block=dism["emp_key"].map(blk), m=dism["dismissal_date"].dt.to_period("M"))
    v = vac.assign(m_open=vac["open_date"].dt.to_period("M"), m_close=vac["close_date"].dt.to_period("M"))
    closed = v[v["status"] == "закрыта (прием)"].copy()
    closed["ttc_workdays"] = np.busday_count(closed["open_date"].values.astype("datetime64[D]"),
                                             closed["close_date"].values.astype("datetime64[D]"))
    rows = []
    for b in sorted(st["business_block"].unique()):
        for m in months:
            sb = st[(st["business_block"] == b) & (st["report_date"].dt.to_period("M") == m)]
            db = dism[(dism["business_block"] == b) & (dism["m"] == m)]
            cb = closed[(closed["business_block"] == b) & (closed["m_close"] == m)]
            ob = v[(v["business_block"] == b) & (v["m_open"] == m)]
            rows.append({"business_block": b, "month": m.to_timestamp(), "headcount": len(sb),
                         "hires": len(cb), "dismissals": len(db),
                         "dismissals_voluntary": int((db["reason"] == "по собственному желанию").sum()),
                         "vacancies_opened": len(ob), "vacancies_closed": len(cb),
                         "mass_hiring_share": round((cb["hiring_type"] == "массовый").mean(), 3) if len(cb) else 0,
                         "avg_time_to_close_wd": round(cb["ttc_workdays"].mean(), 1) if len(cb) else np.nan})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 7. сохранение (ТД-7)
def save_sqlite(path: str, tables: dict):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with sqlite3.connect(path) as con:
        for name, df in tables.items():
            df.to_sql(name, con, if_exists="replace", index=False)
