"""Генератор синтетических HR-данных условной организации.

Шаг 1. Из набора IBM HR Analytics берутся распределения признаков и зависимость
вероятности увольнения от признаков (логистическая регрессия).
Шаг 2. Моделируется помесячная жизнь организации с января 2023 по октябрь 2026 года:
увольнения, приемы, повышения, индексация, сверхурочная работа, обучение, опрос об адаптации.
Уровень и сезонность текучести и приема калибруются по показателям банка (calibration.py).
С февраля 2026 года заложен сдвиг: растет доля сверхурочной работы, усиливается влияние
дохода и сверхурочной работы на увольнения.

Результат - выгрузки в формате систем-источников (ЕАСУП, E-Staff, СДО, корпоративный портал).
"""
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import calibration as cal

FEATURES = ["overtime", "income_rel", "job_level", "age", "tenure", "years_in_role", "years_since_promo",
            "years_with_mgr", "total_work_years", "num_companies", "training", "perf"]

FEATURE_NAMES_RU = {
    "overtime": "Сверхурочная работа", "income_rel": "Индекс дохода к медиане уровня",
    "job_level": "Уровень должности", "age": "Возраст", "tenure": "Стаж в компании",
    "years_in_role": "Стаж в должности", "years_since_promo": "Лет с последнего повышения",
    "years_with_mgr": "Лет с текущим руководителем", "total_work_years": "Общий стаж",
    "num_companies": "Число прежних работодателей", "training": "Число курсов за год",
    "perf": "Годовая оценка (1-5)",
}

# Базовый ежемесячный доход по уровням должности, руб. (условные значения, не данные банка)
BASE_INCOME = {1: 75_000, 2: 115_000, 3: 170_000, 4: 250_000, 5: 380_000}

# ---------------------------------------------------------------- IBM HR Analytics
def ibm_to_bank(ibm: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """Переводит атрибуты IBM в признаки, которые есть в системах банка (таблица 13)."""
    rng = np.random.default_rng(seed)
    d = pd.DataFrame()
    d["age"] = ibm["Age"].astype(float)
    d["job_level"] = ibm["JobLevel"].astype(int)
    d["income_rel"] = ibm["MonthlyIncome"] / ibm.groupby("JobLevel")["MonthlyIncome"].transform("median")
    d["tenure"] = ibm["YearsAtCompany"].astype(float)
    d["years_in_role"] = ibm["YearsInCurrentRole"].astype(float)
    d["years_since_promo"] = ibm["YearsSinceLastPromotion"].astype(float)
    d["years_with_mgr"] = ibm["YearsWithCurrManager"].astype(float)
    d["total_work_years"] = ibm["TotalWorkingYears"].astype(float)
    d["num_companies"] = ibm["NumCompaniesWorked"].astype(float)
    d["overtime"] = (ibm["OverTime"] == "Yes").astype(int)
    d["training"] = ibm["TrainingTimesLastYear"].astype(float)
    # годовая оценка по итогам целеполагания: из вовлеченности и рейтинга эффективности IBM
    raw = 0.6 + 0.8 * ibm["JobInvolvement"] + 1.2 * (ibm["PerformanceRating"] - 3) + rng.normal(0, 0.4, len(ibm))
    d["perf"] = np.clip(np.round(raw), 1, 5)
    d["salary_hike"] = ibm["PercentSalaryHike"].astype(float)
    d["gender"] = ibm["Gender"].map({"Male": "М", "Female": "Ж"})
    d["attrition"] = (ibm["Attrition"] == "Yes").astype(int)
    return d


def fit_risk_model(bank_like: pd.DataFrame):
    """Логистическая регрессия увольнения по признакам банка. Возвращает модель и ROC-AUC (5 блоков)."""
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    auc = cross_val_score(model, bank_like[FEATURES], bank_like["attrition"], cv=5, scoring="roc_auc").mean()
    model.fit(bank_like[FEATURES], bank_like["attrition"])
    return model, auc


def coef_table(model) -> pd.DataFrame:
    lr = model.named_steps["logisticregression"]
    t = pd.DataFrame({"Признак": [FEATURE_NAMES_RU[f] for f in FEATURES], "Коэффициент": lr.coef_[0]})
    return t.reindex(t["Коэффициент"].abs().sort_values(ascending=False).index).reset_index(drop=True)


# ---------------------------------------------------------------- каталог курсов
CATEGORIES = ["Обязательное обучение", "Продукты и процессы банка", "Работа с клиентами", "Цифровые навыки",
              "Риски и комплаенс", "Личная эффективность", "Управление командой"]


def make_catalog(rng) -> pd.DataFrame:
    """Каталог курсов СДО: название, категория, целевой бизнес-блок, диапазон уровней должности."""
    R, M, K, P, A = ("Розничный бизнес", "Средний и малый бизнес", "Корпоративно-инвестиционный бизнес",
                     "Подразделения поддержки и контроля", "Все")
    rows = [(n, "Обязательное обучение", A, 1, 5) for n in
            ["Вводный курс для новых работников", "Информационная безопасность", "Противодействие легализации доходов",
             "Охрана труда", "Кодекс корпоративной этики"]]
    rows += [
        ("Кредитные продукты", "Продукты и процессы банка", R, 1, 3),
        ("Депозиты и сбережения", "Продукты и процессы банка", R, 1, 3),
        ("Ипотека", "Продукты и процессы банка", R, 1, 3),
        ("Расчетно-кассовое обслуживание", "Продукты и процессы банка", M, 1, 4),
        ("Зарплатные проекты", "Продукты и процессы банка", M, 2, 4),
        ("Торговое финансирование", "Продукты и процессы банка", K, 2, 5),
        ("Инвестиционные продукты", "Продукты и процессы банка", K, 2, 5),
        ("Стандарты обслуживания", "Работа с клиентами", R, 1, 2),
        ("Работа с возражениями", "Работа с клиентами", R, 1, 3),
        ("Продажи в офисе", "Работа с клиентами", R, 1, 2),
        ("Ведение ключевых клиентов", "Работа с клиентами", M, 2, 4),
        ("Переговоры с корпоративными клиентами", "Работа с клиентами", K, 2, 5),
        ("Кредитный риск", "Риски и комплаенс", P, 2, 5),
        ("Операционный риск", "Риски и комплаенс", P, 1, 4),
        ("Комплаенс-контроль", "Риски и комплаенс", P, 1, 5),
        ("Защита персональных данных", "Риски и комплаенс", A, 1, 5),
    ]
    rows += [(n, "Цифровые навыки", A, 1, 5) for n in
             ["Excel для анализа", "Основы SQL", "Визуализация данных", "Python для аналитиков", "Работа в PIX BI",
              "Электронный документооборот"]]
    rows += [(n, "Личная эффективность", A, 1, 5) for n in
             ["Тайм-менеджмент", "Деловая переписка", "Публичные выступления", "Стрессоустойчивость",
              "Эмоциональный интеллект"]]
    rows += [(n, "Управление командой", A, 3, 5) for n in
             ["Основы управления", "Постановка целей", "Обратная связь", "Наставничество", "Управление изменениями",
              "Развитие команды"]]
    cat = pd.DataFrame(rows, columns=["course_name", "category", "target_block", "level_min", "level_max"])
    cat.insert(0, "course_id", [f"C{i:03d}" for i in range(1, len(cat) + 1)])
    cat["duration_hours"] = rng.choice([2, 4, 6, 8, 16], len(cat))
    return cat


# ---------------------------------------------------------------- моделирование
class Simulator:
    def __init__(self, ibm: pd.DataFrame, n_employees: int = 10_000, seed: int = 42, drift: bool = True):
        self.rng = np.random.default_rng(seed)
        self.src = ibm_to_bank(ibm, seed)
        self.model, self.ibm_auc = fit_risk_model(self.src)
        sc = self.model.named_steps["standardscaler"]
        lr = self.model.named_steps["logisticregression"]
        self.mu, self.sd, self.coef = sc.mean_, sc.scale_, lr.coef_[0].copy()
        self.n0, self.drift = n_employees, drift
        self.blocks = list(cal.BLOCKS)
        self.catalog = make_catalog(self.rng)
        # предпочтения категорий курсов по сегментам (блок x группа уровней)
        self.pref = {(b, g): self.rng.dirichlet(np.ones(len(CATEGORIES)) * 2) for b in self.blocks for g in (0, 1)}
        self.cap = n_employees * 3
        self.S = {}
        self.next_tab = 100001
        self.n = 0
        self.snapshots, self.dismissals, self.completions, self.surveys, self.hires_log = [], [], [], [], []
        self.taken = {}

    # --- создание работников
    def _alloc(self):
        S, c = self.S, self.cap
        float_cols = ["age", "tenure", "years_in_role", "years_since_promo", "years_with_mgr", "total_work_years",
                      "num_companies", "training", "perf", "income", "u", "ot_z", "ot_hours", "adapt_score"]
        for k in float_cols:
            S[k] = np.full(c, np.nan)
        for k in ("job_level", "block", "tab", "overtime", "active", "gender", "hire_day", "survey_day"):
            S[k] = np.zeros(c, dtype=np.int64)
        S["hire_date"] = np.empty(c, dtype="datetime64[D]")
        S["survey_day"][:] = -1

    def _add(self, k, rows: pd.DataFrame, block_idx, hire_dates, new: bool):
        S, i0 = self.S, self.n
        i1 = i0 + k
        sl = slice(i0, i1)
        r = self.rng
        S["age"][sl] = np.maximum(rows["age"].values + (r.uniform(-1, 1, k) if not new else r.uniform(-2, 1, k)), 18)
        S["job_level"][sl] = rows["job_level"].values
        S["income"][sl] = [BASE_INCOME[l] for l in rows["job_level"].values] * rows["income_rel"].values * r.normal(1, 0.03, k)
        S["num_companies"][sl] = rows["num_companies"].values
        S["training"][sl] = rows["training"].values
        S["gender"][sl] = (rows["gender"].values == "Ж").astype(int)
        S["block"][sl] = block_idx
        S["u"][sl] = r.normal(0, 0.5, k)  # ненаблюдаемая склонность к увольнению
        S["ot_z"][sl] = r.normal(0, 1, k)
        S["active"][sl] = 1
        S["tab"][sl] = np.arange(self.next_tab, self.next_tab + k)
        S["hire_date"][sl] = hire_dates
        if new:
            for c in ("tenure", "years_in_role", "years_since_promo", "years_with_mgr"):
                S[c][sl] = 0.0
            S["total_work_years"][sl] = rows["total_work_years"].values - rows["tenure"].values
            S["perf"][sl] = np.nan  # годовой оценки еще нет
            # опрос об адаптации на 90-й день; оценка зависит от скрытой склонности к увольнению
            score = np.clip(np.round(3.7 - 1.0 * S["u"][sl] + r.normal(0, 0.7, k)), 1, 5)
            responded = r.random(k) < 0.75
            S["adapt_score"][sl] = np.where(responded, score, np.nan)
        else:
            for c in ("tenure", "years_in_role", "years_since_promo", "years_with_mgr", "total_work_years", "perf"):
                S[c][sl] = rows[c].values
            # в IBM HR Analytics сроки даны в полных годах; дробная часть разыгрывается,
            # иначе клоны одной записи «стареют» синхронно и создают ложные скачки распределений
            cap = S["tenure"][sl] + 0.8
            for c in ("years_in_role", "years_since_promo", "years_with_mgr"):
                S[c][sl] = np.minimum(S[c][sl] + r.uniform(0, 1, k), cap)
        self.next_tab += k
        self.n = i1
        return sl

    def _initial(self, start):
        idx = self.rng.integers(0, len(self.src), self.n0)
        rows = self.src.iloc[idx].reset_index(drop=True)
        blocks = self.rng.choice(len(self.blocks), self.n0, p=[cal.BLOCK_SHARE[b] for b in self.blocks])
        hd = (np.datetime64(start) - (rows["tenure"].values * 365.25 + self.rng.uniform(0, 300, self.n0)).astype(int))
        self._add(self.n0, rows, blocks, hd, new=False)

    def _hire(self, k, y, m):
        if k <= 0:
            return
        young = self.src[self.src["tenure"] <= 2]
        idx = self.rng.integers(0, len(young), k)
        rows = young.iloc[idx].reset_index(drop=True)
        blocks = self.rng.choice(len(self.blocks), k, p=[cal.BLOCK_HIRE_SHARE[y][b] for b in self.blocks])
        start = np.datetime64(f"{y}-{m:02d}-01")
        days = pd.Period(f"{y}-{m:02d}").days_in_month
        hd = start + self.rng.integers(0, days, k)
        sl = self._add(k, rows, blocks, hd, new=True)
        S = self.S
        # обязательные курсы программы адаптации в первые три месяца
        mand = self.catalog[self.catalog["category"] == "Обязательное обучение"]["course_id"].tolist()
        for i in range(sl.start, sl.stop):
            self.taken[i] = set()
            for c in mand:
                if self.rng.random() < 0.9:
                    self.completions.append((i, c, S["hire_date"][i] + int(self.rng.integers(3, 85))))
                    self.taken[i].add(c)
            self.hires_log.append(i)
        S["survey_day"][sl] = (S["hire_date"][sl] + 90 - np.datetime64("2000-01-01")).astype(int)

    # --- один месяц
    def _overtime_share(self, y, m):
        if not self.drift or (y, m) < (2026, 2):
            return 0.28
        return {2: 0.36, 3: 0.44}.get(m, 0.50)

    def _score(self, A, y, m):
        S = self.S
        X = np.column_stack([
            S["overtime"][A], self._income_rel(A), S["job_level"][A], S["age"][A], S["tenure"][A],
            S["years_in_role"][A], S["years_since_promo"][A], S["years_with_mgr"][A], S["total_work_years"][A],
            S["num_companies"][A], S["training"][A], np.nan_to_num(S["perf"][A], nan=3.0)])
        coef = self.coef.copy()
        if self.drift and (y, m) >= (2026, 2):
            coef[FEATURES.index("income_rel")] *= 2.0
            coef[FEATURES.index("overtime")] *= 1.5
        s = ((X - self.mu) / self.sd) @ coef + S["u"][A]
        s += np.array([cal.BLOCK_FIRE_EFFECT[y][b] for b in self.blocks])[S["block"][A]]
        first = S["tenure"][A] < 1
        s += 0.5 * first
        day = (np.datetime64(f"{y}-{m:02d}-01") - np.datetime64("2000-01-01")).astype(int)
        has = first & (S["survey_day"][A] >= 0) & (S["survey_day"][A] <= day) & ~np.isnan(S["adapt_score"][A])
        s[has] += -0.35 * (S["adapt_score"][A][has] - 3)
        return s

    def _income_rel(self, A):
        S = self.S
        inc, lvl = S["income"][A], S["job_level"][A]
        med = pd.Series(inc).groupby(lvl).transform("median").values
        return inc / med

    def _month(self, y, m):
        S, r = self.S, self.rng
        start = np.datetime64(f"{y}-{m:02d}-01")
        days = pd.Period(f"{y}-{m:02d}").days_in_month
        A = np.where(S["active"][: self.n] == 1)[0]

        # годовая оценка в феврале; индексация и повышения в апреле
        if m == 2:
            ok = A[S["tenure"][A] >= 0.5]
            base = np.where(np.isnan(S["perf"][ok]), np.clip(np.round(r.normal(3.3, 0.8, len(ok))), 1, 5), S["perf"][ok])
            S["perf"][ok] = np.clip(np.round(base + r.normal(0, 0.6, len(ok))), 1, 5)
        if m == 4:
            share = 0.4 if (self.drift and y == 2026) else 1.0
            idx_mask = r.random(len(A)) < share
            hike = self.src["salary_hike"].values[r.integers(0, len(self.src), len(A))] / 100 * 0.6
            S["income"][A] *= 1 + hike * idx_mask
            perf = np.nan_to_num(S["perf"][A], nan=3)
            p = np.clip(0.04 + 0.05 * (perf - 3) + 0.01 * np.minimum(S["years_since_promo"][A], 5), 0, 0.3)
            pr = A[(r.random(len(A)) < p) & (S["job_level"][A] < 5)]
            S["income"][pr] *= BASE_INCOME_STEP(S["job_level"][pr])
            S["job_level"][pr] += 1
            S["years_since_promo"][pr] = 0
            S["years_in_role"][pr] = 0
        # смена руководителя
        ch = A[r.random(len(A)) < 0.01]
        S["years_with_mgr"][ch] = 0

        # сверхурочная работа: устойчивая склонность и целевая доля
        S["ot_z"][A] = 0.95 * S["ot_z"][A] + np.sqrt(1 - 0.95 ** 2) * r.normal(0, 1, len(A))
        thr = norm.ppf(1 - self._overtime_share(y, m))
        S["overtime"][A] = (S["ot_z"][A] > thr).astype(int)
        scale = 11 if (self.drift and (y, m) >= (2026, 2)) else 8
        S["ot_hours"][A] = np.where(S["overtime"][A] == 1, np.round(r.gamma(2, scale, len(A))), 0)

        # срез на 1-е число месяца (выгрузка ЕАСУП)
        self.snapshots.append(self._snapshot(A, start))

        # увольнения
        s = self._score(A, y, m)
        w = np.exp(s)
        p = np.clip(cal.fire_rate(y, m) * w / w.mean(), 0, 0.5)
        out = A[r.random(len(A)) < p]
        ddates = start + r.integers(0, days, len(out))
        for i, d in zip(out, ddates):
            self.dismissals.append((int(S["tab"][i]), d))
        S["active"][out] = 0

        # обучение
        lam = S["training"][A] / 12 * 0.8
        nc = r.poisson(lam)
        cat = self.catalog
        cid = cat["course_id"].values
        for i, k in zip(A[nc > 0], nc[nc > 0]):
            b = self.blocks[S["block"][i]]
            lvl = S["job_level"][i]
            pref = self.pref[(b, int(lvl >= 3))]
            w = (np.where((cat["target_block"] == b) | (cat["target_block"] == "Все"), 4.0, 0.3)
                 * np.where((cat["level_min"] <= lvl) & (cat["level_max"] >= lvl), 3.0, 0.4)
                 * pref[cat["category"].map(CATEGORIES.index).values]
                 * np.where(cat["category"] == "Обязательное обучение", 0.05, 1.0))
            tk = self.taken.setdefault(i, set())
            w = np.where(np.isin(cid, list(tk)), 0, w)
            if w.sum() == 0:
                continue
            for c in r.choice(cid, size=min(k, int((w > 0).sum())), replace=False, p=w / w.sum()):
                self.completions.append((i, c, start + int(r.integers(0, days))))
                tk.add(c)

        # прием
        k = int(round(len(A) * cal.hire_rate(y, m) * r.normal(1, 0.03)))
        self._hire(k, y, m)

        # старение и стаж (для работающих на конец месяца)
        A2 = np.where(S["active"][: self.n] == 1)[0]
        for c in ("age", "tenure", "years_in_role", "years_since_promo", "years_with_mgr", "total_work_years"):
            S[c][A2] += 1 / 12

    def _snapshot(self, A, date):
        S = self.S
        birth = date - (S["age"][A] * 365.25).astype(int)
        return pd.DataFrame({
            "report_date": date,
            "tab_no": S["tab"][A],
            "fio": ["Работник " + str(t) for t in S["tab"][A]],
            "business_block": np.array(self.blocks)[S["block"][A]],
            "job_level": S["job_level"][A],
            "birth_date": birth,
            "gender": np.where(S["gender"][A] == 1, "Ж", "М"),
            "hire_date": S["hire_date"][A],
            "position_start_date": date - (S["years_in_role"][A] * 365.25).astype(int),
            "last_promotion_date": date - (S["years_since_promo"][A] * 365.25).astype(int),
            "manager_start_date": date - (S["years_with_mgr"][A] * 365.25).astype(int),
            "prior_experience_years": np.round(S["total_work_years"][A] - S["tenure"][A], 1),
            "num_prev_employers": S["num_companies"][A].astype(int),
            "monthly_income_rub": np.round(S["income"][A], -2),
            "overtime_hours": S["ot_hours"][A],
            "annual_rating": S["perf"][A],
        })

    def run(self):
        self._alloc()
        mm = cal.months()
        self._initial(f"{mm[0][0]}-{mm[0][1]:02d}-01")
        for i in range(self.n0):
            self.taken[i] = set()
        for y, m in mm:
            self._month(y, m)
        return self.exports()

    # --- выгрузки систем-источников
    def exports(self):
        S, r = self.S, self.rng
        end = np.datetime64("2026-11-01")
        easup = pd.concat(self.snapshots, ignore_index=True)
        dism = pd.DataFrame(self.dismissals, columns=["tab_no", "dismissal_date"])
        # доля увольнений по собственному желанию по годам: отношение показателя текучести банка
        # (учитывает только такие увольнения) к общему числу увольнений; остальное - по соглашению сторон и иное
        yrs = pd.to_datetime(dism["dismissal_date"]).dt.year.values
        vol = np.array([cal.VOLUNTARY_SHARE[y] for y in yrs])
        u = r.random(len(dism))
        dism["reason"] = np.where(u < vol, "по собственному желанию",
                                  np.where(u < vol + (1 - vol) * 2 / 3, "по соглашению сторон", "иное"))
        dmap = dict(zip(dism["tab_no"], dism["dismissal_date"]))

        comp = pd.DataFrame(self.completions, columns=["i", "course_id", "completion_date"])
        comp["tab_no"] = S["tab"][comp["i"].values]
        comp["dd"] = comp["tab_no"].map(dmap)
        comp = comp[(comp["dd"].isna() | (comp["completion_date"] < comp["dd"])) & (comp["completion_date"] < end)]
        comp = comp[["tab_no", "course_id", "completion_date"]].sort_values("completion_date").reset_index(drop=True)

        hi = np.array(self.hires_log)
        sv = pd.DataFrame({"tab_no": S["tab"][hi], "survey_date": S["hire_date"][hi] + 90, "score": S["adapt_score"][hi]})
        sv["dd"] = sv["tab_no"].map(dmap)
        sv = sv[sv["score"].notna() & (sv["survey_date"] < end) & (sv["dd"].isna() | (sv["survey_date"] < sv["dd"]))]
        sv = sv[["tab_no", "survey_date", "score"]].reset_index(drop=True)
        sv["score"] = sv["score"].astype(int)

        # вакансии E-Staff: каждой записи о приеме соответствует закрытая вакансия
        hd = S["hire_date"][hi]
        blk = np.array(self.blocks)[S["block"][hi]]
        lvl = S["job_level"][hi]
        mass = (blk == "Розничный бизнес") & (lvl <= 2) & (r.random(len(hi)) < 0.85)
        wd = np.where(mass, r.gamma(4, 13 / 4, len(hi)), r.gamma(4, 25 / 4, len(hi)))
        opened = hd - np.round(wd * 1.4).astype(int)
        vac = pd.DataFrame({"business_block": blk, "hiring_type": np.where(mass, "массовый", "профессиональный"),
                            "job_level": lvl, "open_date": opened, "close_date": hd, "status": "закрыта (прием)",
                            "hired_tab_no": S["tab"][hi]})
        # отмененные вакансии и вакансии, открытые на конец периода
        canc = vac.sample(frac=0.08, random_state=1).copy()
        canc["close_date"] = canc["open_date"] + pd.to_timedelta(r.integers(10, 60, len(canc)), unit="D")
        canc["status"] = "отменена"
        canc["hired_tab_no"] = pd.NA
        last = vac[vac["close_date"] >= np.datetime64("2026-10-01")]
        openv = last.sample(frac=0.8, random_state=2).copy()
        openv["open_date"] = pd.Timestamp("2026-10-01") + pd.to_timedelta(r.integers(0, 31, len(openv)), unit="D")
        openv["close_date"] = pd.NaT
        openv["status"] = "открыта"
        openv["hired_tab_no"] = pd.NA
        vac = pd.concat([vac, canc, openv], ignore_index=True).sort_values("open_date").reset_index(drop=True)
        vac.insert(0, "vacancy_id", [f"V{i:06d}" for i in range(1, len(vac) + 1)])

        # работники, принятые до 2024 года, присутствуют в первом срезе; принятые позже - в последующих
        return {"easup_staff_monthly": easup, "easup_dismissals": dism, "estaff_vacancies": vac,
                "sdo_catalog": self.catalog, "sdo_completions": comp, "portal_adaptation_survey": sv}


def BASE_INCOME_STEP(levels):
    """Рост дохода при повышении: отношение базовых окладов соседних уровней."""
    return np.array([BASE_INCOME[min(l + 1, 5)] / BASE_INCOME[l] for l in levels])


# ---------------------------------------------------------------- ошибки для проверки модуля качества
def inject_errors(ex: dict, share: float = 0.005, seed: int = 7):
    """Вносит в выгрузку ЕАСУП ошибки, типичные для ручного переноса данных.

    Возвращает выгрузки с ошибками и журнал внесенных ошибок (табельный номер, дата среза, тип),
    по которому в главе 3 проверяется, какую долю ошибок находит модуль подготовки данных.
    """
    rng = np.random.default_rng(seed)
    st = ex["easup_staff_monthly"].copy()
    n = int(len(st) * share)
    idx = rng.choice(st.index, size=4 * n, replace=False)
    a, b, c, d = np.split(idx, 4)
    st.loc[a, "monthly_income_rub"] = np.nan
    st.loc[b, "job_level"] = 9
    st.loc[c, "hire_date"] = st.loc[c, "report_date"] + pd.Timedelta(days=400)
    dup = st.loc[d].copy()
    parts = [("пропуск дохода", a), ("недопустимый уровень должности", b),
             ("дата приема позже даты среза", c), ("дубликат строки", d)]
    log = pd.concat([st.loc[ix, ["tab_no", "report_date"]].assign(error_type=t) for t, ix in parts], ignore_index=True)
    st = pd.concat([st, dup]).sort_values(["report_date", "tab_no"], kind="stable").reset_index(drop=True)
    ex = dict(ex)
    ex["easup_staff_monthly"] = st
    return ex, log
