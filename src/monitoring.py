"""Модуль адаптации: контроль сдвига данных, контроль качества, переобучение и реестр моделей.

1. Сдвиг данных: индекс стабильности популяции (PSI) каждого признака и прогнозной вероятности
   относительно обучающей выборки чемпиона. Считается каждый месяц, исход для этого не нужен.
2. Качество: ROC-AUC, PR-AUC и полнота по срезам, исход которых уже известен (через 6 месяцев).
3. Переобучение: при срабатывании правил обучаются модели-претенденты, сравниваются с действующей
   моделью (чемпионом) на одних и тех же последних данных; лучшая переводится в рабочий статус.
4. Реестр: каждая версия модели хранится в models/registry с метаданными; предыдущую можно вернуть.
"""
import json
import os
import shutil
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline

from . import classification as clf
from . import config as C

REGISTRY_DIR = os.path.join(C.MODELS_DIR, "registry")
REGISTRY_FILE = os.path.join(REGISTRY_DIR, "registry.json")
MLFLOW_NAMES = {"ROC-AUC": "roc_auc", "PR-AUC": "pr_auc", "Полнота": "recall", "Доля в группе риска": "risk_share",
                "Разрыв полноты по возрасту": "age_recall_gap"}


# ---------------------------------------------------------------- сдвиг данных
def psi(ref, cur, bins=10):
    """PSI = Σ (доля_тек − доля_баз) · ln(доля_тек / доля_баз) по интервалам базового распределения."""
    ref, cur = np.asarray(ref, float), np.asarray(cur, float)
    ref, cur = ref[~np.isnan(ref)], cur[~np.isnan(cur)]
    if len(np.unique(ref)) <= bins:                       # дискретный признак: интервал на каждое значение
        vals = np.unique(np.concatenate([ref, cur]))
        r = np.array([(ref == v).mean() for v in vals])
        c = np.array([(cur == v).mean() for v in vals])
    else:
        edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
        edges[0], edges[-1] = -np.inf, np.inf
        r = np.histogram(ref, edges)[0] / len(ref)
        c = np.histogram(cur, edges)[0] / len(cur)
    r, c = np.clip(r, 1e-4, None), np.clip(c, 1e-4, None)
    return float(np.sum((c - r) * np.log(c / r)))


def psi_status(v):
    lo, hi = C.PSI_LEVELS
    return "значительный" if v >= hi else ("умеренный" if v >= lo else "нет")


def drift_by_month(df, ref, features, model=None, months=None):
    """PSI каждого признака (и вероятности модели) по месяцам относительно базового набора ref."""
    months = months if months is not None else sorted(df["month"].unique())
    p_ref = model.predict_proba(ref[features])[:, 1] if model is not None else None
    rows = []
    for m in months:
        cur = df[df["month"] == m]
        row = {"month": pd.Timestamp(m)}
        for f in features:
            row[f] = psi(ref[f], cur[f])
        if model is not None:
            row["Вероятность увольнения"] = psi(p_ref, model.predict_proba(cur[features])[:, 1])
        rows.append(row)
    return pd.DataFrame(rows).set_index("month")


# ---------------------------------------------------------------- качество
def quality_by_month(df, model, thr, features):
    rows = []
    for m, g in df[df["label_known"] == 1].groupby("month"):
        p = model.predict_proba(g[features])[:, 1]
        pred = clf.flag_high(g["age"].values, p, thr)
        y = g["target_6m"].values
        rows.append({"month": m, "ROC-AUC": roc_auc_score(y, p), "PR-AUC": average_precision_score(y, p),
                     "Полнота": pred[y == 1].mean(), "Доля уволившихся": y.mean()})
    return pd.DataFrame(rows).set_index("month")


def key_features(model, ref, features, k=None, n=5000):
    """Наиболее важные признаки рабочей модели (перестановочная важность по ROC-AUC на базовом наборе)."""
    from sklearn.inspection import permutation_importance
    k = k or C.KEY_FEATURES
    s = ref.sample(min(n, len(ref)), random_state=C.RANDOM_STATE)
    imp = permutation_importance(model, s[features], s["target_6m"], scoring="roc_auc", n_repeats=3,
                                 random_state=C.RANDOM_STATE, n_jobs=-1)
    return list(pd.Series(imp.importances_mean, index=features).sort_values(ascending=False).index[:k])


def triggers(drift, quality, key):
    """Правила запуска переобучения по месяцам.

    Сдвиг (сигнал в месяце среза):
      - значительный сдвиг (PSI ≥ 0,25) любого признака или вероятности модели;
      - умеренный сдвиг (PSI ≥ 0,10) одного из важнейших признаков два месяца подряд.
    Качество (сигнал приходит, когда исход среза стал известен, - через 6 месяцев):
      - ROC-AUC ниже целевого значения или полнота ниже целевой более чем на C.QUALITY_DROP.
    """
    lo, hi = C.PSI_LEVELS
    cols = list(drift.columns)
    t = pd.DataFrame(index=drift.index)
    strong = drift[cols] >= hi
    moderate = (drift[key] >= lo)
    moderate2 = moderate & moderate.shift(1, fill_value=False)
    t["Значительный сдвиг"] = strong.any(axis=1)
    t["Умеренный сдвиг важного признака 2 мес."] = moderate2.any(axis=1)
    t["Признаки"] = [", ".join(sorted(set([c for c in cols if strong.loc[i, c]] + [c for c in key if moderate2.loc[i, c]])))
                     for i in t.index]
    q = quality.reindex(t.index)
    t["Падение качества"] = ((q["ROC-AUC"] < C.TARGETS["roc_auc"]) |
                             (q["Полнота"] < C.TARGETS["recall"] - C.QUALITY_DROP)).fillna(False).astype(bool)
    t["Исход среза известен с"] = t.index + pd.DateOffset(months=6)
    t["Переобучить"] = t["Значительный сдвиг"] | t["Умеренный сдвиг важного признака 2 мес."] | t["Падение качества"]
    return t


def first_signals(t):
    """Когда система узнала о проблеме: по сдвигу - в месяце среза, по качеству - когда исход стал известен."""
    d = t.index[t["Значительный сдвиг"] | t["Умеренный сдвиг важного признака 2 мес."]]
    q = t.loc[t["Падение качества"], "Исход среза известен с"]
    return (d.min() if len(d) else None), (q.min() if len(q) else None)


# ---------------------------------------------------------------- переобучение
def _fit(model, X, y, w=None):
    if w is None:
        return model.fit(X, y)
    if isinstance(model, Pipeline) or hasattr(model, "steps"):
        return model.fit(X, y, **{model.steps[-1][0] + "__sample_weight": w})
    return model.fit(X, y, sample_weight=w)


def retrain_split(df, now=None):
    """Разбиение для претендентов по последним срезам с известным исходом.

    Тест - последние C.RETRAIN_TEST_MONTHS месяцев с известным исходом, валидация - месяц перед ними,
    обучение - все более ранние срезы.
    """
    known = sorted(df.loc[df["label_known"] == 1, "month"].unique())
    test_m = known[-C.RETRAIN_TEST_MONTHS:]
    valid_m = known[-C.RETRAIN_TEST_MONTHS - C.RETRAIN_VALID_MONTHS:-C.RETRAIN_TEST_MONTHS]
    train_m = known[:-C.RETRAIN_TEST_MONTHS - C.RETRAIN_VALID_MONTHS]
    pick = lambda ms: df[df["month"].isin(ms) & (df["label_known"] == 1)].reset_index(drop=True)
    return {"train": clf.sample_employees(pick(train_m)), "valid": pick(valid_m), "test": pick(test_m)}


def evaluate(model, thr, part, features):
    p = model.predict_proba(part[features])[:, 1]
    y = part["target_6m"].values
    pred = clf.flag_high(part["age"].values, p, thr)
    band = clf.age_band(part["age"]).astype(str).values
    rec = {g: pred[(y == 1) & (band == g)].mean() for g in C.AGE_LABELS if ((y == 1) & (band == g)).any()}
    recall, prec = pred[y == 1].mean(), (y[pred == 1].mean() if pred.any() else 0.0)
    return {"ROC-AUC": roc_auc_score(y, p), "PR-AUC": average_precision_score(y, p), "Полнота": recall,
            "Точность": prec, "F1": 2 * prec * recall / max(prec + recall, 1e-9),
            "Доля в группе риска": pred.mean(), "Разрыв полноты по возрасту": max(rec.values()) - min(rec.values())}


def thresholds_for(model, valid, features, group=True):
    p = model.predict_proba(valid[features])[:, 1]
    if group:
        return (clf.group_thresholds(valid, p), clf.group_thresholds(valid, p, C.MEDIUM_RISK_RECALL))
    y = valid["target_6m"]
    return clf.best_threshold(y, p), clf.best_threshold(y, p, C.MEDIUM_RISK_RECALL)


def challengers(name, parts, features):
    """Претенденты: тот же алгоритм на расширенной истории; то же с повышенным весом последних месяцев."""
    tr = parts["train"]
    X, y = tr[features], tr["target_6m"]
    last = tr["month"].max()
    recent = tr["month"] > last - pd.DateOffset(months=C.RECENT_MONTHS)
    out = {}
    for label, w in [("Переобучение на всей истории", None),
                     (f"Переобучение, вес последних {C.RECENT_MONTHS} мес. × {C.RECENT_WEIGHT}",
                      np.where(recent, C.RECENT_WEIGHT, 1.0))]:
        m = clf.candidate_models()[name]
        _fit(m, X, y, w)
        out[label] = m
    return out


def choose(results, champion_label):
    """Выбор рабочей модели среди рабочей и претендентов (на одних и тех же последних данных).

    1. Допустимы модели с полнотой не ниже целевой (0,60) или хотя бы не ниже, чем у рабочей модели.
    2. Модели, у которых разрыв полноты по возрасту не больше целевого (0,10), предпочтительнее остальных.
    3. Среди них - модель с наибольшей F1-мерой. Если несколько моделей отстают от лучшей
       менее чем на C.MIN_GAIN, берется самое простое изменение (порядок строк results).
    """
    champ = results.loc[champion_label]
    need_recall = min(C.TARGETS["recall"], champ["Полнота"])
    fair = lambda r: r["Разрыв полноты по возрасту"] <= C.TARGETS["fairness_recall_gap"]
    cand = results[results["Полнота"] >= need_recall - 1e-9]
    if cand.drop(index=champion_label, errors="ignore").empty:
        return champion_label
    pool = cand[cand.apply(fair, axis=1)] if cand.apply(fair, axis=1).any() else cand
    best_f1 = pool["F1"].max()
    # при равном качестве (разница F1 меньше C.MIN_GAIN) выбирается более простое изменение:
    # порядок строк - рабочая модель, новые пороги, переобучение, переобучение с весами
    return next(lbl for lbl in pool.index if pool.loc[lbl, "F1"] >= best_f1 - C.MIN_GAIN)


# ---------------------------------------------------------------- реестр моделей
def load_registry():
    if not os.path.exists(REGISTRY_FILE):
        return []
    with open(REGISTRY_FILE, encoding="utf-8") as f:
        return json.load(f)


def _save_registry(reg):
    os.makedirs(REGISTRY_DIR, exist_ok=True)
    with open(REGISTRY_FILE, "w", encoding="utf-8") as f:
        json.dump(reg, f, ensure_ascii=False, indent=1, default=str)


def register(model, thr_high, thr_med, name, label, trained_until, metrics, status="претендент", note=""):
    reg = load_registry()
    v = len(reg) + 1
    path = os.path.join(REGISTRY_DIR, f"v{v}.joblib")
    os.makedirs(REGISTRY_DIR, exist_ok=True)
    joblib.dump({"model": model, "threshold": thr_high, "threshold_medium": thr_med, "features": C.CLF_FEATURES,
                 "name": name}, path)
    reg.append({"version": v, "algorithm": name, "variant": label, "trained_until": str(trained_until)[:10],
                "registered": datetime.now().strftime("%Y-%m-%d %H:%M"), "status": status,
                "metrics": {k: round(float(x), 4) for k, x in metrics.items()}, "file": path, "note": note})
    _save_registry(reg)
    return v


def load_baseline():
    """Модель, с которой начинается контроль, - результат шага 3.

    Если шаг 6 уже запускался и заменил рабочую модель (в models/classifier.joblib есть номер версии),
    берется первая версия из реестра - та же модель шага 3. Поэтому повторный запуск тетради дает
    тот же результат. После нового запуска шага 3 файл classifier.joblib снова без номера версии.
    """
    b = joblib.load(os.path.join(C.MODELS_DIR, "classifier.joblib"))
    if "version" in b:
        reg = load_registry()
        if not reg:
            raise FileNotFoundError("Рабочая модель уже заменялась, а реестра нет: перезапустите тетрадь 03")
        b = joblib.load(reg[0]["file"])
    return b


def promote(version):
    """Перевести версию в рабочий статус; прежняя рабочая версия уходит в архив.
    Рабочая модель копируется в models/classifier.joblib, откуда ее берут остальные модули."""
    reg = load_registry()
    for r in reg:
        if r["status"] == "рабочая":
            r["status"] = "архив"
    rec = next(r for r in reg if r["version"] == version)
    rec["status"] = "рабочая"
    b = joblib.load(rec["file"])
    joblib.dump({"model": b["model"], "threshold": b["threshold"], "threshold_medium": b["threshold_medium"],
                 "features": b["features"], "name": b["name"], "version": version},
                os.path.join(C.MODELS_DIR, "classifier.joblib"))
    _save_registry(reg)
    return rec


def reject_pending():
    """Претенденты, не ставшие рабочими, получают статус «отклонена»."""
    reg = load_registry()
    for r in reg:
        if r["status"] == "претендент":
            r["status"] = "отклонена"
    _save_registry(reg)


def rollback():
    """Вернуть предыдущую версию из архива (последнюю по номеру)."""
    reg = load_registry()
    cur = next((r for r in reg if r["status"] == "рабочая"), None)
    prev = [r for r in reg if r["status"] == "архив" and (cur is None or r["version"] < cur["version"])]
    if not prev:
        raise ValueError("В архиве нет предыдущей версии")
    return promote(prev[-1]["version"])


def registry_table():
    reg = load_registry()
    rows = [{"Версия": r["version"], "Вариант": r["variant"], "Обучена по": r["trained_until"],
             "Статус": r["status"], **r["metrics"]} for r in reg]
    return pd.DataFrame(rows)


MLFLOW_DB = "sqlite:///mlflow.db"     # хранилище MLflow - файл mlflow.db в папке проекта


def log_mlflow(reg_rows, experiment="hr_attrition"):
    """Дублирует реестр в MLflow, если библиотека установлена. Без MLflow реестр работает на файлах.

    Возвращает таблицу запусков MLflow или None, если библиотека не установлена.
    При повторном запуске прежние записи эксперимента удаляются, чтобы версии не дублировались.
    """
    try:
        import mlflow
    except ImportError:
        return None
    mlflow.set_tracking_uri(MLFLOW_DB)
    client = mlflow.tracking.MlflowClient()
    exp = client.get_experiment_by_name(experiment)
    if exp is None:
        client.create_experiment(experiment, artifact_location="file:" + os.path.abspath("mlartifacts"))
    else:
        for run in client.search_runs([exp.experiment_id]):
            client.delete_run(run.info.run_id)
    mlflow.set_experiment(experiment)
    for r in reg_rows:
        with mlflow.start_run(run_name=f"v{r['version']} {r['variant']}"):
            mlflow.log_params({"version": r["version"], "algorithm": r["algorithm"], "variant": r["variant"],
                               "trained_until": r["trained_until"]})
            mlflow.set_tag("status", r["status"])
            mlflow.log_metrics({MLFLOW_NAMES[k]: v for k, v in r["metrics"].items() if k in MLFLOW_NAMES})
            mlflow.log_artifact(r["file"])
    runs = mlflow.search_runs(experiment_names=[experiment], order_by=["params.version"])
    keep = ["params.version", "params.variant", "params.trained_until", "tags.status"] + \
           ["metrics." + v for v in MLFLOW_NAMES.values()]
    return runs[[c for c in keep if c in runs.columns]]


def reset_registry():
    if os.path.exists(REGISTRY_DIR):
        shutil.rmtree(REGISTRY_DIR)
