"""Модуль рекомендаций: факторы риска по SHAP и меры удержания (ФТ-8 – ФТ-10, НТ-6).

Меры берутся из справочника data/reference/retention_measures.csv, который методолог
редактирует без изменения кода. Для каждого фактора в справочнике указано направление:
«высокое» или «низкое» значение признака относительно медианы.
"""
import os

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression

from . import config as C

try:
    import shap
except ImportError:
    shap = None

FEATURE_RU = {
    "overtime": "Сверхурочная работа", "overtime_hours": "Часы сверхурочной работы",
    "income_rel": "Доход относительно медианы уровня", "job_level": "Уровень должности", "age": "Возраст",
    "tenure": "Стаж в банке", "years_in_role": "Стаж в должности", "years_since_promo": "Время с последнего повышения",
    "years_with_mgr": "Время с текущим руководителем", "total_work_years": "Общий стаж",
    "num_prev_employers": "Число прежних работодателей", "courses_12m": "Курсы за 12 месяцев",
    "annual_rating": "Годовая оценка", "has_rating": "Наличие годовой оценки", "first_year": "Первый год работы",
    "adapt_score": "Оценка адаптации", "has_adapt": "Пройден опрос об адаптации",
}

DEFAULT_MEASURES = [
    ("overtime", "высокое", "Снизить сверхурочную нагрузку, перераспределить задачи в команде", "Руководитель"),
    ("overtime_hours", "высокое", "Снизить сверхурочную нагрузку, перераспределить задачи в команде", "Руководитель"),
    ("income_rel", "низкое", "Рассмотреть пересмотр дохода в рамках бюджета на удержание", "HR-бизнес-партнер"),
    ("years_since_promo", "высокое", "Обсудить карьерный план и готовность к повышению", "HR-бизнес-партнер"),
    ("job_level", "низкое", "Составить план развития и карьерный трек", "HR-бизнес-партнер"),
    ("years_in_role", "низкое", "Поддержать в новой должности: цели на испытательный срок, обратная связь", "Руководитель"),
    ("tenure", "низкое", "Встреча с наставником, проверка прохождения программы адаптации", "Методолог по адаптации"),
    ("first_year", "высокое", "Встреча с наставником, проверка прохождения программы адаптации", "Методолог по адаптации"),
    ("adapt_score", "низкое", "Повторная встреча по итогам опроса об адаптации", "HR-бизнес-партнер"),
    ("annual_rating", "низкое", "Индивидуальный план развития по итогам годовой оценки", "Руководитель"),
    ("annual_rating", "высокое", "Признание результатов, включение в кадровый резерв", "HR-бизнес-партнер"),
    ("courses_12m", "низкое", "Назначить обучение по рекомендациям модуля персонализации", "Методолог по обучению"),
    ("years_with_mgr", "низкое", "Встреча с новым руководителем: ожидания и обратная связь", "Руководитель"),
    ("years_with_mgr", "высокое", "Встреча один на один с руководителем о развитии", "Руководитель"),
    ("num_prev_employers", "высокое", "Регулярные встречи один на один в первые месяцы", "Руководитель"),
]


def ensure_measures_file(path=C.MEASURES_PATH):
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        pd.DataFrame(DEFAULT_MEASURES, columns=["feature", "direction", "measure", "owner"]).to_csv(
            path, index=False, encoding="utf-8-sig")
    return pd.read_csv(path, encoding="utf-8-sig")


def _positive_class(values):
    """Приводит результат shap к матрице (объекты × признаки) для класса «уволится»."""
    if isinstance(values, list):
        return np.asarray(values[1])
    values = np.asarray(values)
    return values[:, :, 1] if values.ndim == 3 else values


def shap_values(model, X, background):
    """SHAP-значения для класса «уволится».

    Логистическая регрессия - точные значения для линейной модели (как LinearExplainer),
    деревья - TreeExplainer, прочие модели - перестановочный метод на фоновой выборке.
    """
    if hasattr(model, "named_steps") and isinstance(model.named_steps.get("clf"), LogisticRegression):
        sc, lr = model.named_steps["scale"], model.named_steps["clf"]
        Xs, Bs = sc.transform(X), sc.transform(background)
        return lr.coef_[0] * (Xs - Bs.mean(axis=0)), "точный расчет для линейной модели"
    if shap is None:
        return occlusion_values(model, X, background), "приближенный метод (shap не установлен)"
    if not hasattr(model, "named_steps"):
        try:
            return _positive_class(shap.TreeExplainer(model).shap_values(X)), "TreeExplainer"
        except Exception:
            pass
    if len(X) > 1000:  # перестановочный метод медленный: для больших выборок - приближенный расчет
        return occlusion_values(model, X, background), "приближенный метод (замена признака на медиану)"
    f = lambda x: model.predict_proba(pd.DataFrame(x, columns=X.columns))[:, 1]
    expl = shap.Explainer(f, shap.sample(background, 50, random_state=C.RANDOM_STATE))
    return expl(X).values, "PermutationExplainer"


def occlusion_values(model, X, background):
    """Запасной вариант: изменение вероятности при замене признака на медиану."""
    med = background.median()
    p0 = model.predict_proba(X)[:, 1]
    out = np.zeros(X.shape)
    for j, c in enumerate(X.columns):
        Xc = X.copy()
        Xc[c] = med[c]
        out[:, j] = p0 - model.predict_proba(Xc)[:, 1]
    return out


# Служебные признаки-индикаторы («есть оценка», «пройден опрос») уточняют модель,
# но работнику и руководителю как фактор риска ничего не говорят - в объяснение не выводятся
NOT_FACTORS = {"has_adapt", "has_rating"}


def explain(model, X, background, measures, top=C.TOP_FACTORS):
    """Для каждой строки X: три главных фактора риска и меры удержания."""
    sv, method = shap_values(model, X, background)
    med = background.median()
    rows = []
    for i in range(len(X)):
        order = np.argsort(-sv[i])
        factors, acts = [], []
        for j in order:
            if sv[i, j] <= 0 or len(factors) >= top:
                break
            f = X.columns[j]
            if f in NOT_FACTORS:
                continue
            val = X.iloc[i, j]
            direction = "высокое" if val >= med[f] else "низкое"
            if f in ("overtime", "first_year", "has_adapt", "has_rating"):
                direction = "высокое" if val >= 0.5 else "низкое"
            factors.append(f"{FEATURE_RU[f]}: {fmt(f, val)}")
            m = measures[(measures["feature"] == f) & (measures["direction"] == direction)]
            for _, r in m.iterrows():
                txt = f"{r['measure']} ({r['owner']})"
                if txt not in acts:
                    acts.append(txt)
        rows.append({"factors": "; ".join(factors), "measures": "; ".join(acts), "n_measures": len(acts)})
    return pd.DataFrame(rows, index=X.index), sv, method


def fmt(f, v):
    if f in ("overtime", "first_year", "has_adapt", "has_rating"):
        return "да" if v >= 0.5 else "нет"
    if f == "income_rel":
        return f"{v:.2f} медианы"
    if f in ("tenure", "years_in_role", "years_since_promo", "years_with_mgr", "total_work_years", "age"):
        return f"{v:.1f} г."
    return f"{v:g}"


def global_importance(sv, columns):
    imp = pd.Series(np.abs(sv).mean(axis=0), index=columns).sort_values(ascending=False)
    return imp.rename(index=FEATURE_RU)
