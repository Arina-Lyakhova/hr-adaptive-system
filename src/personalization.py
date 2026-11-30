"""Модуль персонализации обучения (ФТ-15, ФТ-16).

1. Сегментация работников методом k-средних по профилю: уровень должности, стаж,
   годовая оценка, интенсивность обучения. Сегмент работника - сочетание бизнес-блока
   и кластера профиля.
2. Гибридные рекомендации: популярность курса в сегменте работника (коллаборативная часть)
   и соответствие курса бизнес-блоку и уровню должности (контентная часть).
3. Для работников на испытательном сроке в начало списка ставятся непройденные обязательные
   курсы программы адаптации, а при низкой оценке адаптации - курсы по продуктам и процессам банка
   и личной эффективности.
Пройденные курсы исключаются.
"""
import sqlite3

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from . import config as C

MANDATORY = "Обязательное обучение"
SEG_FEATURES = ["job_level", "tenure", "annual_rating", "courses_12m"]


def load(db=C.DB_PATH):
    with sqlite3.connect(db) as con:
        cat = pd.read_sql("SELECT * FROM sdo_catalog", con)
        comp = pd.read_sql("SELECT * FROM sdo_completions", con, parse_dates=["completion_date"])
        snap = pd.read_sql("SELECT emp_key, month, business_block, job_level, tenure, annual_rating, courses_12m, "
                           "age, first_year, adapt_score, has_adapt FROM snapshots", con, parse_dates=["month"])
    return cat, comp, snap


def profiles(snap, date):
    p = snap[snap["month"] == pd.Timestamp(date)].copy().reset_index(drop=True)
    return p, p[SEG_FEATURES]


def choose_k(X, ks=range(3, 9), sample=5000, seed=C.RANDOM_STATE):
    Xs = StandardScaler().fit_transform(X)
    idx = np.random.default_rng(seed).choice(len(Xs), min(sample, len(Xs)), replace=False)
    rows = []
    for k in ks:
        km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(Xs)
        rows.append((k, silhouette_score(Xs[idx], km.labels_[idx]), km.inertia_))
    return pd.DataFrame(rows, columns=["Число кластеров", "Коэффициент силуэта", "Внутрикластерная сумма квадратов"])


def segment(X, k, seed=C.RANDOM_STATE):
    sc = StandardScaler().fit(X)
    km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(sc.transform(X))
    return km.labels_


def cluster_profile(p, labels):
    d = p.assign(cluster=labels)  # кластеры профиля (без учета бизнес-блока)
    t = d.groupby("cluster").agg(Работников=("emp_key", "size"), **{"Уровень должности": ("job_level", "mean"),
                                 "Стаж, лет": ("tenure", "mean"), "Годовая оценка": ("annual_rating", "mean"),
                                 "Курсов за 12 мес.": ("courses_12m", "mean")}).round(2)
    t["Доля в численности"] = (t["Работников"] / len(d)).round(2)
    return t


class Recommender:
    def __init__(self, cat, comp, snap, date, k, alpha=0.7):
        self.cat = cat.set_index("course_id")
        self.date = pd.Timestamp(date)
        self.p, X = profiles(snap, date)
        self.p["cluster"] = self.p["business_block"] + " / " + pd.Series(segment(X, k)).astype(str)
        hist = comp[comp["completion_date"] < self.date]
        self.taken = hist.groupby("emp_key")["course_id"].agg(set).to_dict()
        recent = hist[hist["completion_date"] >= self.date - pd.DateOffset(months=12)]
        recent = recent.merge(self.p[["emp_key", "cluster"]], on="emp_key")
        size = self.p.groupby("cluster").size()
        pop = recent.groupby(["cluster", "course_id"]).size().unstack(fill_value=0)
        self.pop_cluster = pop.div(size, axis=0).reindex(columns=self.cat.index, fill_value=0).fillna(0)
        self.pop_all = recent.groupby("course_id").size().reindex(self.cat.index, fill_value=0) / len(self.p)
        self.alpha = alpha

    def content(self, block, level):
        c = self.cat
        bm = ((c["target_block"] == block) | (c["target_block"] == "Все")).astype(float)
        lm = ((c["level_min"] <= level) & (c["level_max"] >= level)).astype(float)
        return 0.5 * bm + 0.5 * lm

    def scores(self, row, method):
        if method == "Популярность":
            s = self.pop_all.copy()
        elif method == "Популярность в сегменте":
            s = self.pop_cluster.loc[row["cluster"]].copy()
        elif method == "Контентная фильтрация":
            s = self.content(row["business_block"], row["job_level"]) + 1e-3 * self.pop_all
        else:  # гибридный метод
            pc = self.pop_cluster.loc[row["cluster"]]
            pc = pc / pc.max() if pc.max() > 0 else pc
            s = self.alpha * pc + (1 - self.alpha) * self.content(row["business_block"], row["job_level"])
        return s

    def recommend(self, row, method="Гибридный", n=5, adaptation=True):
        s = self.scores(row, method).astype(float)
        taken = self.taken.get(row["emp_key"], set())
        s[s.index.isin(taken)] = -np.inf
        mand = self.cat["category"] == MANDATORY
        reasons = {}
        if adaptation and method == "Гибридный" and row["tenure"] < 0.5:
            for cid in s.index[mand & np.isfinite(s)]:
                s[cid] += 10
                reasons[cid] = "обязательный курс программы адаптации"
            if row.get("has_adapt", 0) == 1 and row.get("adapt_score", 5) <= 3:
                # два курса поддержки: лучшие по оценке среди продуктов банка и личной эффективности
                cand = s[self.cat["category"].isin(["Продукты и процессы банка", "Личная эффективность"])
                         & np.isfinite(s) & ~mand].sort_values(ascending=False).head(2)
                for cid in cand.index:
                    s[cid] += 5
                    reasons.setdefault(cid, "поддержка по итогам опроса об адаптации")
        elif method != "Популярность":
            s[mand] -= 5  # обязательные курсы работникам после адаптации не предлагаются
        top = s[np.isfinite(s)].sort_values(ascending=False).head(n)
        out = []
        for cid in top.index:
            if cid in reasons:
                why = reasons[cid]
            else:
                c = self.cat.loc[cid]
                parts = []
                if method in ("Гибридный", "Популярность в сегменте") and self.pop_cluster.loc[row["cluster"], cid] > 0:
                    parts.append("популярен у работников со схожим профилем")
                if c["target_block"] in ("Все", row["business_block"]) and c["level_min"] <= row["job_level"] <= c["level_max"]:
                    parts.append("соответствует бизнес-блоку и уровню должности")
                why = "; ".join(parts) or "популярный курс"
            out.append((cid, why))
        return out


def evaluate(cat, comp, snap, date, k, horizon_months=6, methods=("Популярность", "Популярность в сегменте",
                                                                    "Контентная фильтрация", "Гибридный"), n=5):
    """HitRate@n: доля работников, у которых хотя бы один курс, пройденный в следующие
    horizon_months месяцев, вошел в n рекомендованных. Обязательные курсы не учитываются."""
    rec = Recommender(cat, comp, snap, date, k)
    T = pd.Timestamp(date)
    mand = set(cat.loc[cat["category"] == MANDATORY, "course_id"])
    fut = comp[(comp["completion_date"] >= T) & (comp["completion_date"] < T + pd.DateOffset(months=horizon_months))
               & ~comp["course_id"].isin(mand)]
    truth = fut.groupby("emp_key")["course_id"].agg(set)
    users = rec.p[rec.p["emp_key"].isin(truth.index)]
    rows, shown = [], {}
    for m in methods:
        hits, recs = [], set()
        for _, r in users.iterrows():
            top = [c for c, _ in rec.recommend(r, m, n, adaptation=False)]
            recs.update(top)
            hits.append(len(set(top) & truth[r["emp_key"]]) > 0)
        rows.append({"Метод": m, f"HitRate@{n}": np.mean(hits), "Покрытие каталога": len(recs) / len(cat)})
    res = pd.DataFrame(rows)
    return res, len(users)
