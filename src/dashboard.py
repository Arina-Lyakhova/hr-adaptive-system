"""Слой данных интерфейса (ФТ-17): чтение результатов модулей из базы hr_system.db.

Интерфейс (app.py) только показывает эти таблицы; расчеты выполняют модули шагов 2–6.
Функции не зависят от Streamlit, поэтому их можно проверить и в Jupyter.
"""
import io
import json
import os
import sqlite3
from datetime import datetime

import pandas as pd

from . import config as C

TOTAL = "Банк в целом"
TARGETS_RU = {"dismissals": "Увольнения", "hires": "Приемы", "vacancies_opened": "Открытые вакансии",
              "turnover": "Текучесть, %"}
UNITS = {"turnover": "%"}
RISK_ORDER = ["высокий", "средний", "низкий"]
METHOD_RU = {
    "Популярность": "самые популярные курсы банка, одинаково для всех (база сравнения)",
    "Популярность в сегменте": "популярные курсы у работников того же блока и похожего профиля",
    "Контентная фильтрация": "курсы, подходящие по блоку и уровню должности",
    "Гибридный": "70 % - популярность в сегменте, 30 % - соответствие блоку и уровню",
}

# Роли пользователей и доступные им разделы (разграничение доступа, НТ-5)
ROLES = {
    "HR-бизнес-партнер": ["Риск увольнения", "Карточка работника"],
    "Руководитель подбора": ["Прогноз и рекрутеры"],
    "Методолог подбора и адаптации": ["Карточка работника", "Рекомендации обучения"],
    # аналитик группы бюджетирования и отчетности: все разделы и контроль моделей
    "Аналитик данных": ["Риск увольнения", "Карточка работника", "Прогноз и рекрутеры",
                        "Рекомендации обучения", "Контроль моделей"],
}
LOG_PATH = "logs/user_actions.csv"


def _read(sql, db=C.DB_PATH, **kw):
    with sqlite3.connect(db) as con:
        return pd.read_sql(sql, con, **kw)


def tables(db=C.DB_PATH):
    return set(_read("SELECT name FROM sqlite_master WHERE type='table'", db)["name"])


# ------------------------------------------------------------------ риск увольнения
def risk(db=C.DB_PATH):
    r = _read("SELECT * FROM risk_scores", db, parse_dates=["month"])
    lvl = _read("SELECT emp_key, job_level FROM snapshots WHERE month = (SELECT MAX(month) FROM snapshots)", db)
    return r.merge(lvl, on="emp_key", how="left")


def risk_summary(r):
    t = pd.crosstab(r["business_block"], r["risk_group"]).reindex(columns=RISK_ORDER, fill_value=0)
    t.loc["Банк в целом"] = t.sum()
    t["Всего"] = t.sum(axis=1)
    t = t.astype(int)
    t["Доля высокого риска, %"] = (t["высокий"] / t["Всего"] * 100).round(1)
    t.index.name = "Бизнес-блок"
    t.columns.name = None
    return t


def risk_list(r, block=None, group="высокий", level=None):
    d = r if block in (None, "Все блоки") else r[r["business_block"] == block]
    d = d[d["risk_group"] == group] if group else d
    d = d if level in (None, "Все уровни") else d[d["job_level"] == level]
    out = d.sort_values("risk_prob", ascending=False)[["emp_key", "business_block", "job_level", "risk_prob",
                                                        "factors", "measures"]]
    return out.rename(columns={"emp_key": "Работник (псевдоним)", "business_block": "Бизнес-блок",
                               "job_level": "Уровень должности", "risk_prob": "Вероятность увольнения",
                               "factors": "Основные факторы", "measures": "Рекомендуемые меры"})


def factor_counts(r, group="высокий", top=8):
    """Как часто признак входит в три основных фактора у работников группы."""
    f = r.loc[r["risk_group"] == group, "factors"].dropna().str.split("; ").explode()
    f = f.str.split(":").str[0].str.strip()
    return f.value_counts().head(top).rename("Работников").to_frame()


# ------------------------------------------------------------------ карточка работника
def employee(emp_key, db=C.DB_PATH):
    q = "SELECT * FROM {} WHERE emp_key = ?"
    snap = _read("SELECT * FROM snapshots WHERE emp_key = ? ORDER BY month DESC LIMIT 1", db,
                 params=(emp_key,), parse_dates=["month"])
    r = _read(q.format("risk_scores"), db, params=(emp_key,))
    recs = _read(q.format("course_recommendations") + " ORDER BY rank", db, params=(emp_key,)) \
        if "course_recommendations" in tables(db) else pd.DataFrame()
    return snap, r, recs


# ------------------------------------------------------------------ прогноз и рекрутеры
def series(db=C.DB_PATH):
    s = _read("SELECT * FROM monthly_series", db, parse_dates=["month"])
    tot = s.groupby("month")[["headcount", "hires", "dismissals", "dismissals_voluntary",
                              "vacancies_opened"]].sum().reset_index()
    tot["business_block"] = TOTAL
    s = pd.concat([s, tot], ignore_index=True)
    return s.assign(turnover=s["dismissals_voluntary"] / s["headcount"].where(s["headcount"] > 0) * 100)


def forecast_chart(s, fc, target, block):
    """Таблица для графика: факт за 24 месяца и прогноз с границами интервала."""
    hist = s[s["business_block"] == block].set_index("month")[target].iloc[-24:].rename("Факт")
    f = fc[(fc["target"] == target) & (fc["series"] == block)].set_index("month")
    out = pd.concat([hist, f["forecast"].rename("Прогноз"), f["lo"].rename("Нижняя граница"),
                     f["hi"].rename("Верхняя граница")], axis=1)
    out.loc[hist.index[-1], ["Прогноз", "Нижняя граница", "Верхняя граница"]] = hist.iloc[-1]  # стык линий
    return out


def forecasts(db=C.DB_PATH):
    return _read("SELECT * FROM forecasts", db, parse_dates=["month"])


def forecast_quality(db=C.DB_PATH):
    sc = _read("SELECT * FROM forecast_scores", db)
    tot = sc[sc["series"] == TOTAL]
    best = tot.loc[tot.groupby("target")["MAPE, %"].idxmin()]
    best = best.assign(Показатель=best["target"].map(TARGETS_RU)).rename(columns={"method": "Метод"})
    return best[["Показатель", "Метод", "MAPE, %", "MASE", "Охват 95 % интервала, %"]].round(2)


def recruiters(db=C.DB_PATH):
    n = _read("SELECT * FROM recruiter_need", db, parse_dates=["month"])
    t = n.pivot(index="month", columns="business_block", values="recruiters_needed")
    t["Всего"] = t.sum(axis=1)
    t["Всего, верхняя граница"] = n.groupby("month")["recruiters_needed_hi"].sum()
    fact = n.groupby("business_block")["recruiters_actual"].first()
    t.index = t.index.strftime("%m.%Y")
    t.loc["Факт 2026"] = list(fact[t.columns[:-2]]) + [fact.sum(), None]
    t.index.name = "Месяц"
    return t


# ------------------------------------------------------------------ обучение
def course_recs(db=C.DB_PATH):
    return _read("SELECT * FROM course_recommendations", db)


def popular_courses(recs, block=None, r=None, top=10):
    d = recs
    if block not in (None, "Все блоки") and r is not None:
        d = d[d["emp_key"].isin(r.loc[r["business_block"] == block, "emp_key"])]
    t = d.groupby(["course_name", "category"]).size().sort_values(ascending=False).head(top)
    return t.rename("Рекомендаций").reset_index().rename(columns={"course_name": "Курс", "category": "Категория"})


def rec_quality(db=C.DB_PATH):
    return _read("SELECT * FROM recommendation_eval", db)


# ------------------------------------------------------------------ контроль моделей
def drift(db=C.DB_PATH):
    return _read("SELECT * FROM drift_psi", db, parse_dates=["month"]).set_index("month")


def quality(db=C.DB_PATH):
    return _read("SELECT * FROM model_quality_monthly", db, parse_dates=["month"]).set_index("month")


def registry(db=C.DB_PATH):
    return _read("SELECT * FROM model_registry", db)


def working_model_info():
    path = os.path.join(C.MODELS_DIR, "registry", "registry.json")
    if os.path.exists(path):
        reg = json.load(open(path, encoding="utf-8"))
        w = [r for r in reg if r["status"] == "рабочая"]
        if w:
            return w[0]
    return None


# ------------------------------------------------------------------ выгрузки и журнал (ФТ-18, НТ-3)
def to_xlsx(sheets):
    """Таблицы {имя листа: DataFrame} -> содержимое файла xlsx."""
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        for name, df in sheets.items():
            df.to_excel(w, sheet_name=name[:31], index=not isinstance(df.index, pd.RangeIndex))
    return buf.getvalue()


def log_action(role, action, detail=""):
    """Запись в журнал действий пользователей: время, роль, действие, параметры."""
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    row = pd.DataFrame([{"Время": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "Роль": role,
                         "Действие": action, "Параметры": detail}])
    row.to_csv(LOG_PATH, mode="a", header=not os.path.exists(LOG_PATH), index=False, encoding="utf-8")


def read_log(n=30):
    if not os.path.exists(LOG_PATH):
        return pd.DataFrame(columns=["Время", "Роль", "Действие", "Параметры"])
    return pd.read_csv(LOG_PATH).tail(n).iloc[::-1]
