"""Модуль прогнозирования потребности в персонале (ФТ-12 – ФТ-14).

Прогнозируются помесячные ряды по бизнес-блокам и по банку в целом: увольнения, приемы,
открываемые вакансии. Сравниваются методы из таблицы 6: экспоненциальное сглаживание
(Хольта – Уинтерса), SARIMA и градиентный бустинг на лаговых признаках. Базовое решение -
сезонный наивный прогноз (значение того же месяца прошлого года).
Качество оценивается скользящим прогнозом (rolling origin) на последних месяцах ряда.
"""
import sqlite3
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from . import config as C

try:
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    from statsmodels.tsa.statespace.sarimax import SARIMAX
except ImportError:
    ExponentialSmoothing = SARIMAX = None

TARGETS_RU = {"dismissals": "Увольнения", "hires": "Приемы", "vacancies_opened": "Открытые вакансии",
              "turnover": "Текучесть, %"}
# Текучесть - доля, а не количество: блоки не складываются в итог банка (см. block_shares)
RATE_TARGETS = {"turnover"}


def add_turnover(s):
    """Текучесть за месяц, %: увольнения по собственному желанию / численность (как в отчетности банка)."""
    return s.assign(turnover=s["dismissals_voluntary"] / s["headcount"].where(s["headcount"] > 0) * 100)
TOTAL = "Банк в целом"
Z = 1.96


def load_series(db=C.DB_PATH):
    with sqlite3.connect(db) as con:
        s = pd.read_sql("SELECT * FROM monthly_series", con, parse_dates=["month"])
    tot = s.groupby("month")[["headcount", "hires", "dismissals", "dismissals_voluntary",
                              "vacancies_opened", "vacancies_closed"]].sum().reset_index()
    tot["business_block"] = TOTAL
    return add_turnover(pd.concat([s, tot], ignore_index=True))


def panel(series, target):
    """Таблица месяц × ряд (бизнес-блоки и банк в целом)."""
    return series.pivot(index="month", columns="business_block", values=target).asfreq("MS")


# ---------------------------------------------------------------- методы
def f_snaive(y, h):
    """Сезонный наивный прогноз: значение того же месяца год назад."""
    vals = [y.iloc[len(y) - 12 + (i % 12)] for i in range(h)]
    resid = (y - y.shift(12)).dropna()
    s = resid.std() if len(resid) > 1 else 0
    return np.array(vals, float), s


def f_ets(y, h):
    """Хольт – Уинтерс: аддитивная сезонность, затухающий тренд."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = ExponentialSmoothing(y.astype(float), trend="add", damped_trend=True, seasonal="add",
                                 seasonal_periods=12, initialization_method="estimated").fit()
    return np.asarray(m.forecast(h)), float(np.std(m.resid))


def f_sarima(y, h):
    """SARIMA(1,0,0)(0,1,0)12 - короткий ряд не позволяет оценивать больше параметров."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = SARIMAX(y.astype(float), order=(1, 0, 0), seasonal_order=(0, 1, 0, 12), trend="c").fit(disp=False)
    fc = m.get_forecast(h)
    ci = np.asarray(fc.conf_int(alpha=0.05))
    return np.asarray(fc.predicted_mean), ci


def _lag_frame(P, h):
    """Признаки для прямого прогноза на h месяцев вперед по всем рядам сразу."""
    rows = []
    for col in P.columns:
        y = P[col]
        for t in range(12, len(y)):
            rows.append({"series": col, "t": t, "month_target": (P.index[t].month + h - 1) % 12 + 1,
                         "lag0": y.iloc[t], "lag1": y.iloc[t - 1], "lag2": y.iloc[t - 2],
                         "lag12_target": y.iloc[t + h - 12] if t + h - 12 < len(y) else np.nan,
                         "mean3": y.iloc[t - 2:t + 1].mean(), "level12": y.iloc[t - 11:t + 1].mean(),
                         "y": y.iloc[t + h] if t + h < len(y) else np.nan})
    d = pd.DataFrame(rows)
    # масштабирование рядом: модель учится на относительных величинах
    d["scale"] = d["level12"].replace(0, 1)
    for c in ["lag0", "lag1", "lag2", "lag12_target", "mean3"]:
        d[c + "_r"] = d[c] / d["scale"]
    d["y_r"] = d["y"] / d["scale"]
    return d


GB_FEATURES = ["month_target", "lag0_r", "lag1_r", "lag2_r", "lag12_target_r", "mean3_r"]


def f_gb(P, col, end, h_max):
    """Градиентный бустинг на лаговых признаках, отдельная модель для каждого горизонта."""
    Ptr = P.iloc[:end]
    out = []
    for h in range(1, h_max + 1):
        d = _lag_frame(Ptr, h)
        tr = d.dropna(subset=["y_r", "lag12_target_r"])
        m = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_leaf_nodes=8,
                                          min_samples_leaf=5, random_state=C.RANDOM_STATE)
        m.fit(tr[GB_FEATURES], tr["y_r"])
        last = d[(d["series"] == col) & (d["t"] == end - 1)].copy()
        if last["lag12_target_r"].isna().any():   # значение год назад для горизонта h
            idx = end - 1 + h - 12
            last["lag12_target_r"] = P[col].iloc[idx] / last["scale"].values[0]
        out.append(float(m.predict(last[GB_FEATURES])[0] * last["scale"].values[0]))
    return np.array(out)


METHODS = ["Сезонный наивный", "Хольт – Уинтерс", "SARIMA", "Градиентный бустинг"]
ENSEMBLE = "Среднее трех методов"
BASE_FOR_ENSEMBLE = ["Хольт – Уинтерс", "SARIMA", "Градиентный бустинг"]


def forecast(P, col, end, h, method):
    """Прогноз ряда col по данным P[:end] на h месяцев: значения, нижняя и верхняя границы 95 %."""
    y = P[col].iloc[:end]
    steps = np.arange(1, h + 1)
    if method == "Сезонный наивный":
        f, s = f_snaive(y, h)
        return f, f - Z * s, f + Z * s
    if method == "Хольт – Уинтерс":
        if C.LOG_SCALE:
            f, s = f_ets(np.log1p(y), h)
            band = Z * s * np.sqrt(steps)
            return np.expm1(f), np.expm1(f - band), np.expm1(f + band)
        f, s = f_ets(y, h)
        return f, f - Z * s * np.sqrt(steps), f + Z * s * np.sqrt(steps)
    if method == "SARIMA":
        if C.LOG_SCALE:
            f, ci = f_sarima(np.log1p(y), h)
            return np.expm1(f), np.expm1(ci[:, 0]), np.expm1(ci[:, 1])
        f, ci = f_sarima(y, h)
        return f, ci[:, 0], ci[:, 1]
    if method == "Градиентный бустинг":
        f = f_gb(P, col, end, h)
        s = (y - y.shift(12)).dropna().std()
        return f, f - Z * s * np.sqrt(steps), f + Z * s * np.sqrt(steps)
    if method == ENSEMBLE:
        parts = []
        for m in BASE_FOR_ENSEMBLE:
            try:
                parts.append(forecast(P, col, end, h, m))
            except Exception:
                pass
        return _combine(parts)
    raise ValueError(method)


def _combine(parts):
    """Комбинированный прогноз: среднее прогнозов и границ интервалов доступных методов."""
    if not parts:
        raise ValueError("нет сошедшихся методов")
    arr = np.array(parts)  # методы × (прогноз, низ, верх) × h
    return arr[:, 0].mean(axis=0), arr[:, 1].mean(axis=0), arr[:, 2].mean(axis=0)


def available_methods():
    ms = [m for m in METHODS if ExponentialSmoothing is not None or m in ("Сезонный наивный", "Градиентный бустинг")]
    return ms + [ENSEMBLE]


# ---------------------------------------------------------------- скользящий прогноз
def backtest(series, targets=tuple(TARGETS_RU), h=3, first_end=24):
    """Для каждой точки отсчета end (обучение на месяцах [0, end)) прогноз на h месяцев вперед."""
    rows, errors = [], []
    for target in targets:
        P = panel(series, target)
        for col in P.columns:
            for end in range(first_end, len(P) - h + 1):
                done = {}
                for method in available_methods():
                    try:
                        if method == ENSEMBLE:
                            f, lo, hi = _combine([done[m] for m in BASE_FOR_ENSEMBLE if m in done])
                        else:
                            f, lo, hi = forecast(P, col, end, h, method)
                            done[method] = (f, lo, hi)
                    except Exception as e:  # метод не сошелся на коротком ряду - фиксируем и идем дальше
                        errors.append((target, col, end, method, str(e)[:80]))
                        continue
                    for k in range(h):
                        rows.append({"target": target, "series": col, "origin": P.index[end - 1],
                                     "month": P.index[end + k], "step": k + 1, "method": method,
                                     "fact": P[col].iloc[end + k], "forecast": f[k], "lo": lo[k], "hi": hi[k]})
    bt = pd.DataFrame(rows)
    return bt, pd.DataFrame(errors, columns=["target", "series", "end", "method", "error"])


def scores(bt, series):
    """MAPE, MASE (масштаб - ошибка сезонного наивного прогноза на обучающей части) и охват интервала."""
    out = []
    for (target, col, method), g in bt.groupby(["target", "series", "method"]):
        P = panel(series, target)[col]
        first_origin = g["origin"].min()
        train = P[P.index <= first_origin]
        scale = (train - train.shift(12)).abs().dropna().mean()
        err = (g["fact"] - g["forecast"]).abs()
        out.append({"target": target, "series": col, "method": method,
                    "MAPE, %": (err / g["fact"].replace(0, np.nan)).mean() * 100,
                    "MASE": err.mean() / scale if scale else np.nan,
                    "Охват 95 % интервала, %": ((g["fact"] >= g["lo"]) & (g["fact"] <= g["hi"])).mean() * 100,
                    "Прогнозов": len(g)})
    return pd.DataFrame(out)


def best_methods(sc):
    """Лучший метод по каждому показателю - по MAPE для банка в целом."""
    tot = sc[sc["series"] == TOTAL]
    return tot.loc[tot.groupby("target")["MAPE, %"].idxmin()].set_index("target")["method"].to_dict()


# ---------------------------------------------------------------- прогноз блоков через общий ряд
SHARE_WINDOW = 12   # доля блока считается по последним 12 месяцам (полный сезонный цикл)


def block_shares(P, end, window=SHARE_WINDOW, rate=False):
    """Доля каждого бизнес-блока в итоге банка за window месяцев до точки end.

    Для текучести (rate=True) - отношение средней текучести блока к средней по банку:
    прогноз блока = прогноз текучести банка × это отношение."""
    w = P.iloc[max(end - window, 0):end]
    blocks = [c for c in P.columns if c != TOTAL]
    if rate:
        return w[blocks].mean() / w[TOTAL].mean()
    return w[blocks].sum() / w[TOTAL].sum()


def topdown_scores(bt, series, window=SHARE_WINDOW):
    """MAPE по блокам при прогнозе «сверху вниз»: прогноз банка × доля блока на дату отсчета.

    Сравнивается с прямым прогнозом каждого блока тем же методом (функция scores).
    """
    out = []
    for target in bt["target"].unique():
        P = panel(series, target)
        tot = bt[(bt["target"] == target) & (bt["series"] == TOTAL)]
        for (origin, method), g in tot.groupby(["origin", "method"]):
            end = P.index.get_loc(origin) + 1
            sh = block_shares(P, end, window, rate=target in RATE_TARGETS)
            for b, share in sh.items():
                for _, r in g.iterrows():
                    out.append({"target": target, "series": b, "method": method, "month": r["month"],
                                "fact": P.loc[r["month"], b], "forecast": r["forecast"] * share})
    d = pd.DataFrame(out)
    d["ape"] = (d["fact"] - d["forecast"]).abs() / d["fact"].replace(0, np.nan)
    return (d.groupby(["target", "series", "method"])["ape"].mean() * 100).rename("MAPE, %").reset_index()


# ---------------------------------------------------------------- итоговый прогноз
def final_forecast(series, best, h=6, window=SHARE_WINDOW):
    """Прогноз банка лучшим методом; блоки - прогноз банка × доля блока за последние 12 месяцев.

    Прямой прогноз малых блоков неустойчив: при десятке событий в месяц метод с затухающим трендом
    уводит прогноз к нулю. Распределение общего прогноза по долям сохраняет сумму блоков равной итогу.
    """
    rows = []
    for target, method in best.items():
        P = panel(series, target)
        future = pd.date_range(P.index[-1] + pd.DateOffset(months=1), periods=h, freq="MS")
        try:
            f, lo, hi = forecast(P, TOTAL, len(P), h, method)
        except Exception:
            f, lo, hi = forecast(P, TOTAL, len(P), h, "Сезонный наивный")
        sh = block_shares(P, len(P), window, rate=target in RATE_TARGETS)
        parts = [(TOTAL, 1.0)] + list(sh.items())
        for col, share in parts:
            for k in range(h):
                rows.append({"target": target, "series": col, "month": future[k], "method": method,
                             "share": round(share, 4), "forecast": max(f[k], 0) * share,
                             "lo": max(lo[k], 0) * share, "hi": max(hi[k], 0) * share})
    return pd.DataFrame(rows)


def recruiter_need(fc, series, productivity=None, bank_headcount=None, actual=None):
    """Потребность в рекрутерах (ФТ-13) в масштабе банка.

    1. Прогноз открываемых вакансий по блоку пересчитывается на численность банка:
       множитель = численность блока в банке / численность блока в данных системы на последний месяц.
    2. Рекрутеров нужно = вакансии в масштабе банка / производительность рекрутера блока
       (закрыто вакансий на рекрутера в месяц, calibration.RECRUITER_PRODUCTIVITY).
    3. Результат сравнивается с фактическим числом рекрутеров 2026 года.
    """
    from . import calibration as cal
    prod = productivity or cal.RECRUITER_PRODUCTIVITY
    bank = bank_headcount or cal.BANK_HEADCOUNT_2026
    fact = actual or cal.RECRUITERS_2026
    last = series[series["month"] == series["month"].max()].set_index("business_block")["headcount"]
    v = fc[(fc["target"] == "vacancies_opened") & (fc["series"] != TOTAL)].copy()
    v["scale"] = v["series"].map(lambda b: bank[b] / last[b])
    v["vacancies_bank"] = v["forecast"] * v["scale"]
    v["vacancies_bank_hi"] = v["hi"] * v["scale"]
    v["productivity"] = v["series"].map(prod)
    v["recruiters_needed"] = np.ceil(v["vacancies_bank"] / v["productivity"])
    v["recruiters_needed_hi"] = np.ceil(v["vacancies_bank_hi"] / v["productivity"])
    v["recruiters_actual"] = v["series"].map(fact)
    return v[["series", "month", "forecast", "scale", "vacancies_bank", "vacancies_bank_hi", "productivity",
              "recruiters_needed", "recruiters_needed_hi", "recruiters_actual"]].rename(
        columns={"series": "business_block", "forecast": "vacancies_forecast_model"})
