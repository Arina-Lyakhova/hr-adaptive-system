"""Модуль классификации: прогноз увольнения в течение 6 месяцев (ФТ-5 – ФТ-7).

Сравниваются модели из таблицы 6: логистическая регрессия, линейный метод опорных векторов,
случайный лес и градиентный бустинг. Для борьбы с несбалансированностью классов сравниваются
взвешивание классов и SMOTE. Выборка делится по времени (config.SPLIT).
"""
import json
import os
import sqlite3
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from . import config as C

try:
    from imblearn.over_sampling import SMOTE
    from imblearn.pipeline import Pipeline as ImbPipeline
except ImportError:  # SMOTE недоступен - сравнение проводится только со взвешиванием классов
    SMOTE = None


def load_snapshots(db=C.DB_PATH):
    with sqlite3.connect(db) as con:
        df = pd.read_sql("SELECT * FROM snapshots", con, parse_dates=["month"])
    return df


def sample_employees(df, share=None):
    """Срезы случайной доли работников (все месяцы выбранного работника сохраняются)."""
    share = C.TRAIN_SAMPLE_SHARE if share is None else share
    if share >= 1:
        return df.reset_index(drop=True)
    keys = pd.Series(df["emp_key"].unique())
    keep = set(keys.sample(frac=share, random_state=C.RANDOM_STATE))
    return df[df["emp_key"].isin(keep)].reset_index(drop=True)


def time_split(df):
    """Разбиение по времени; в выборки входят только срезы с известным исходом (ТД-3).
    Обучающая выборка - по доле работников C.TRAIN_SAMPLE_SHARE."""
    out = {}
    for part, (a, b) in C.SPLIT.items():
        m = (df["month"] >= a) & (df["month"] <= b) & (df["label_known"] == 1)
        out[part] = df[m].reset_index(drop=True)
    out["train"] = sample_employees(out["train"])
    return out


def candidate_models():
    rs = C.RANDOM_STATE
    models = {
        "Логистическая регрессия": Pipeline([("scale", StandardScaler()),
                                             ("clf", LogisticRegression(max_iter=2000, class_weight="balanced"))]),
        "Линейный метод опорных векторов": Pipeline([("scale", StandardScaler()),
                                                     ("clf", CalibratedClassifierCV(LinearSVC(class_weight="balanced", C=0.1), cv=3))]),
        "Случайный лес": RandomForestClassifier(n_estimators=200, max_depth=12, min_samples_leaf=50,
                                                class_weight="balanced_subsample", n_jobs=-1, random_state=rs),
        "Градиентный бустинг": HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                                              min_samples_leaf=100, class_weight="balanced",
                                                              random_state=rs),
    }
    if SMOTE is not None:
        models["Логистическая регрессия + SMOTE"] = ImbPipeline([
            ("scale", StandardScaler()), ("smote", SMOTE(random_state=rs)),
            ("clf", LogisticRegression(max_iter=2000))])
        models["Градиентный бустинг + SMOTE"] = ImbPipeline([
            ("smote", SMOTE(random_state=rs)),
            ("clf", HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                                   min_samples_leaf=100, random_state=rs))])
    return models


def best_threshold(y, p, min_recall=C.TARGETS["recall"]):
    """Порог группы высокого риска, подбирается на валидационной выборке.

    Пропуск работника, который уволится, обходится дороже лишней беседы, поэтому
    сначала обеспечивается полнота не ниже целевой, а среди таких порогов выбирается
    порог с наибольшей F1-мерой.
    """
    prec, rec, thr = precision_recall_curve(y, p)
    prec, rec = prec[:-1], rec[:-1]
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
    ok = rec >= min_recall
    i = int(np.argmax(np.where(ok, f1, -1))) if ok.any() else int(np.argmax(f1))
    return float(thr[i])


def metrics(y, p, thr):
    yhat = (p >= thr).astype(int)
    return {"ROC-AUC": roc_auc_score(y, p), "PR-AUC": average_precision_score(y, p),
            "Полнота": recall_score(y, yhat), "Точность": precision_score(y, yhat, zero_division=0),
            "F1": f1_score(y, yhat), "Доля в группе риска": yhat.mean()}


def compare_models(parts, features=C.CLF_FEATURES):
    """Обучает модели на train, подбирает порог на valid, оценивает на test."""
    Xtr, ytr = parts["train"][features], parts["train"]["target_6m"]
    Xva, yva = parts["valid"][features], parts["valid"]["target_6m"]
    Xte, yte = parts["test"][features], parts["test"]["target_6m"]
    rows, fitted = [], {}
    for name, model in candidate_models().items():
        t0 = time.time()
        model.fit(Xtr, ytr)
        fit_sec = time.time() - t0
        pva = model.predict_proba(Xva)[:, 1]
        thr = best_threshold(yva, pva)
        pte = model.predict_proba(Xte)[:, 1]
        m_va = metrics(yva, pva, thr)
        m_te = metrics(yte, pte, thr)
        rows.append({"Модель": name, "PR-AUC (валид.)": m_va["PR-AUC"], **{k + " (тест)": v for k, v in m_te.items()},
                     "Порог": thr, "Обучение, с": fit_sec})
        fitted[name] = (model, thr)
    res = pd.DataFrame(rows).sort_values("PR-AUC (валид.)", ascending=False).reset_index(drop=True)
    return res, fitted


def check_targets(row, base_rate):
    """Сравнение с целевыми значениями таблицы 17."""
    t = C.TARGETS
    return pd.DataFrame([
        ("ROC-AUC", round(row["ROC-AUC (тест)"], 3), f"не менее {t['roc_auc']}", row["ROC-AUC (тест)"] >= t["roc_auc"]),
        ("Полнота по классу «уволится»", round(row["Полнота (тест)"], 3), f"не менее {t['recall']}",
         row["Полнота (тест)"] >= t["recall"]),
        ("PR-AUC", round(row["PR-AUC (тест)"], 3),
         f"не менее {t['pr_auc_lift']} × доля класса = {t['pr_auc_lift'] * base_rate:.3f}",
         row["PR-AUC (тест)"] >= t["pr_auc_lift"] * base_rate),
    ], columns=["Метрика", "Значение", "Целевое значение", "Выполнено"])


def age_band(age):
    return pd.cut(age, C.AGE_BANDS, labels=C.AGE_LABELS)


def group_thresholds(valid, p_valid, min_recall=C.TARGETS["recall"]):
    """Пороги по возрастным группам: в каждой группе полнота не ниже целевой (равенство возможностей)."""
    band = age_band(valid["age"]).astype(str).values
    return {g: best_threshold(valid["target_6m"].values[band == g], p_valid[band == g], min_recall)
            for g in C.AGE_LABELS}


def flag_high(age, p, thr):
    """thr - общий порог (число) или словарь порогов по возрастным группам."""
    if isinstance(thr, dict):
        t = age_band(pd.Series(age)).astype(str).map(thr).values
        return p >= t
    return p >= thr


def risk_groups(age, p, thr_high, thr_medium):
    high = flag_high(age, p, thr_high)
    med = flag_high(age, p, thr_medium)
    return np.where(high, "высокий", np.where(med, "средний", "низкий"))


def fairness(test, p, thr, protected):
    """Полнота модели по группам пола и возраста (требование НТ-4)."""
    d = test[["emp_key", "age", "target_6m"]].copy()
    d["pred"] = flag_high(d["age"].values, p, thr).astype(int)
    d = d.merge(protected, on="emp_key", how="left")
    d["Возрастная группа"] = age_band(d["age"])
    rows = []
    for col, title in [("gender", "Пол"), ("Возрастная группа", "Возраст")]:
        for g, sub in d.groupby(col, observed=True):
            pos = sub[sub["target_6m"] == 1]
            rows.append((title, g, len(sub), round(sub["target_6m"].mean(), 3), round(pos["pred"].mean(), 3),
                         round(sub["pred"].mean(), 3)))
    t = pd.DataFrame(rows, columns=["Признак", "Группа", "Срезов", "Доля уволившихся", "Полнота", "Доля в группе риска"])
    gaps = t.groupby("Признак")["Полнота"].agg(lambda x: x.max() - x.min()).round(3)
    return t, gaps


def save_model(model, thr, base_rate, name, info: dict):
    os.makedirs(C.MODELS_DIR, exist_ok=True)
    joblib.dump({"model": model, "threshold": thr, "base_rate": base_rate, "features": C.CLF_FEATURES,
                 "name": name}, os.path.join(C.MODELS_DIR, "classifier.joblib"))
    with open(os.path.join(C.MODELS_DIR, "classifier_info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=1, default=str)
