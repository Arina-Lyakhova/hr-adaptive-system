"""Интерфейс адаптивной системы управления персоналом (ФТ-17).

Запуск - из тетради 07_interfeis.ipynb. Интерфейс читает результаты модулей из data/hr_system.db
и ничего не пересчитывает: данные обновляются при запуске тетрадей 02–06.
"""
import altair as alt
import pandas as pd
import streamlit as st

from src import config as C
from src import dashboard as D
from src.recommendations import FEATURE_RU

st.set_page_config(page_title="Система управления персоналом", layout="wide")


@st.cache_data
def load_risk():
    return D.risk()


@st.cache_data
def load_series():
    return D.series(), D.forecasts()


@st.cache_data
def load_recs():
    return D.course_recs()


# ------------------------------------------------------------------ графики (Altair: русские подписи, сортировка)
BLUE, LIGHT, INK = "#2a78d6", "#9ec5f0", "#0b0b0b"
MONTH_AXIS = alt.Axis(format="%m.%Y", title=None, labelAngle=-45, tickCount="month")


def hbar(df, cat, val):
    """Горизонтальные столбцы по убыванию значения."""
    return alt.Chart(df).mark_bar(color=BLUE, cornerRadiusEnd=3).encode(
        x=alt.X(f"{val}:Q", title=val),
        y=alt.Y(f"{cat}:N", sort="-x", title=None, axis=alt.Axis(labelLimit=360, labelOverlap=False)),
        tooltip=[alt.Tooltip(f"{cat}:N"), alt.Tooltip(f"{val}:Q")],
    ).properties(height=alt.Step(42))


def month_lines(wide, ytitle, rules=()):
    """Линии по месяцам из широкой таблицы (индекс - месяц, столбцы - ряды)."""
    d = wide.reset_index().rename(columns={wide.index.name or "index": "Месяц"})
    d = d.melt("Месяц", var_name="Ряд", value_name="Значение").dropna()
    ch = alt.Chart(d).mark_line(point=True, strokeWidth=2).encode(
        x=alt.X("Месяц:T", axis=MONTH_AXIS),
        y=alt.Y("Значение:Q", title=ytitle),
        color=alt.Color("Ряд:N", legend=alt.Legend(orient="bottom", title=None, labelLimit=320, columns=2)),
        tooltip=[alt.Tooltip("Месяц:T", format="%m.%Y"), "Ряд:N", alt.Tooltip("Значение:Q", format=".3f")],
    )
    for v in rules:
        ch += alt.Chart(pd.DataFrame({"y": [v]})).mark_rule(strokeDash=[4, 4], color="#52514e").encode(y="y:Q")
    return ch.properties(height=360)


def forecast_plot(t, ytitle):
    """Факт, прогноз и 95 % интервал."""
    d = t.reset_index().rename(columns={t.index.name or "index": "Месяц"})
    band = alt.Chart(d.dropna(subset=["Нижняя граница"])).mark_area(color=LIGHT, opacity=0.45).encode(
        x=alt.X("Месяц:T", axis=MONTH_AXIS), y=alt.Y("Нижняя граница:Q", title=ytitle), y2="Верхняя граница:Q")
    long = d.melt("Месяц", value_vars=["Факт", "Прогноз"], var_name="Ряд", value_name="Значение").dropna()
    ln = alt.Chart(long).mark_line(point=True, strokeWidth=2).encode(
        x="Месяц:T", y="Значение:Q",
        color=alt.Color("Ряд:N", scale=alt.Scale(domain=["Факт", "Прогноз"], range=[INK, BLUE]),
                        legend=alt.Legend(orient="bottom", title=None)),
        tooltip=[alt.Tooltip("Месяц:T", format="%m.%Y"), "Ряд:N", alt.Tooltip("Значение:Q", format=",.0f")])
    return (band + ln).properties(height=360)


# ------------------------------------------------------------------ боковая панель
st.sidebar.title("Система управления персоналом")
role = st.sidebar.selectbox("Роль пользователя", list(D.ROLES))
page = st.sidebar.radio("Раздел", D.ROLES[role])
r = load_risk()
st.sidebar.caption("Срез данных: " + r["month"].max().strftime("%m.%Y"))
w = D.working_model_info()
if w:
    st.sidebar.caption(f"Рабочая модель: версия {w['version']}, обучена по {w['trained_until'][:7]}")
st.sidebar.caption("Работники показаны под псевдонимами (ФТ-3). Просмотр карточек и выгрузки "
                   "записываются в журнал действий (НТ-3).")


def log_once(action, detail):
    """Запись в журнал без повторов при перерисовке страницы."""
    k = f"{role}|{action}|{detail}"
    if st.session_state.get("last_log") != k:
        D.log_action(role, action, detail)
        st.session_state["last_log"] = k

blocks = ["Все блоки"] + sorted(r["business_block"].unique())

# ------------------------------------------------------------------ риск увольнения
if page == "Риск увольнения":
    st.header("Риск увольнения в течение 6 месяцев")
    high = (r["risk_group"] == "высокий").sum()
    c1, c2, c3 = st.columns(3)
    c1.metric("Работников в срезе", f"{len(r):,}".replace(",", " "))
    c2.metric("Высокий риск", f"{high:,}".replace(",", " "))
    c3.metric("Доля высокого риска", f"{high / len(r):.1%}".replace(".", ","))

    st.subheader("Группы риска по бизнес-блокам")
    st.dataframe(D.risk_summary(r))
    st.subheader("Частые факторы высокого риска")
    st.caption("Сколько работников группы высокого риска имеют признак среди трех основных факторов")
    st.altair_chart(hbar(D.factor_counts(r).reset_index(names="Фактор"), "Фактор", "Работников"))

    st.subheader("Список работников")
    f1, f2, f3 = st.columns(3)
    block = f1.selectbox("Бизнес-блок", blocks)
    group = f2.selectbox("Группа риска", D.RISK_ORDER)
    level = f3.selectbox("Уровень должности", ["Все уровни"] + sorted(int(x) for x in r["job_level"].dropna().unique()))
    lst = D.risk_list(r, block, group, level)
    st.caption(f"Найдено: {len(lst)}. Показаны первые 300 по убыванию вероятности.")
    st.dataframe(lst.head(300), hide_index=True,
                 column_config={"Вероятность увольнения": st.column_config.ProgressColumn(
                     "Вероятность увольнения", min_value=0.0, max_value=1.0, format="%.2f")})
    st.download_button("Скачать список (xlsx)", D.to_xlsx({"Группа риска": lst}), file_name="risk_list.xlsx",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                       on_click=D.log_action, args=(role, "выгрузка списка риска",
                                                    f"{block}; {group}; {level}; строк {len(lst)}"))

# ------------------------------------------------------------------ карточка работника
elif page == "Карточка работника":
    st.header("Карточка работника")
    top = r.sort_values("risk_prob", ascending=False)["emp_key"].head(50).tolist()
    c1, c2 = st.columns(2)
    pick = c1.selectbox("Работник из группы высокого риска", top)
    typed = c2.text_input("или псевдоним работника")
    key = typed.strip() or pick
    snap, rk, recs = D.employee(key)
    if not snap.empty:
        log_once("просмотр карточки", key)
    if snap.empty:
        st.warning("Работник не найден")
    else:
        s, k = snap.iloc[0], rk.iloc[0] if len(rk) else None
        prof = {"Бизнес-блок": s["business_block"], "Уровень должности": int(s["job_level"]),
                "Возраст, лет": f"{s['age']:.0f}", "Стаж в банке, лет": f"{s['tenure']:.1f}".replace(".", ",")}
        if k is not None:
            prof["Риск увольнения"] = f"{k['risk_group']}, вероятность {k['risk_prob']:.2f}".replace(".", ",")
        st.table(pd.DataFrame({"Показатель": list(prof), "Значение": [str(v) for v in prof.values()]}).set_index("Показатель"))
        if k is not None and isinstance(k["factors"], str):
            st.subheader("Основные факторы риска")
            for f in k["factors"].split("; "):
                st.markdown("- " + f)
            st.subheader("Рекомендуемые меры удержания")
            for m in k["measures"].split("; "):
                st.markdown("- " + m)
        elif k is not None:
            st.info("Риск не высокий: меры удержания не требуются.")
        if len(recs):
            st.subheader("Рекомендованные курсы")
            st.dataframe(recs[["rank", "course_name", "category", "reason"]].rename(columns={
                "rank": "№", "course_name": "Курс", "category": "Категория", "reason": "Основание"}), hide_index=True)

# ------------------------------------------------------------------ прогноз и рекрутеры
elif page == "Прогноз и рекрутеры":
    st.header("Прогноз потребности в персонале")
    s, fc = load_series()
    c1, c2 = st.columns(2)
    target = c1.selectbox("Показатель", list(D.TARGETS_RU), format_func=D.TARGETS_RU.get)
    block = c2.selectbox("Бизнес-блок", [D.TOTAL] + sorted(s.loc[s["business_block"] != D.TOTAL, "business_block"].unique()))
    st.altair_chart(forecast_plot(D.forecast_chart(s, fc, target, block), D.TARGETS_RU[target] if target in D.UNITS else D.TARGETS_RU[target] + ", человек"))
    st.caption("Факт за последние 24 месяца и прогноз на 6 месяцев с 95 % интервалом. "
               "Прогноз по блоку - прогноз банка, распределенный по доле блока за 12 месяцев.")
    if target in ("hires", "vacancies_opened"):
        st.caption("Приемы и открытые вакансии сравниваются за год, а не по месяцам: прием происходит позже "
                   "открытия вакансии, поэтому в месяцы спада найма приемов может быть больше, чем новых вакансий.")
    st.subheader("Качество прогноза (скользящий прогноз на 3 месяца, банк в целом)")
    st.dataframe(D.forecast_quality(), hide_index=True)
    st.subheader("Потребность в рекрутерах")
    rec_t = D.recruiters()
    st.dataframe(rec_t)
    fc_out = fc.assign(Показатель=fc["target"].map(D.TARGETS_RU)).rename(columns={
        "series": "Бизнес-блок", "month": "Месяц", "method": "Метод", "forecast": "Прогноз",
        "lo": "Нижняя граница", "hi": "Верхняя граница"})[["Показатель", "Бизнес-блок", "Месяц", "Метод",
                                                          "Прогноз", "Нижняя граница", "Верхняя граница"]]
    st.download_button("Скачать прогнозы и потребность в рекрутерах (xlsx)",
                       D.to_xlsx({"Прогнозы": fc_out.round({"Прогноз": 2, "Нижняя граница": 2, "Верхняя граница": 2}), "Рекрутеры": rec_t}), file_name="forecast.xlsx",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                       on_click=D.log_action, args=(role, "выгрузка прогнозов", ""))
    st.caption("Рекрутеров нужно = прогноз открываемых вакансий / производительность рекрутера блока. "
               "При внедрении расчет заменяется методикой нагрузки с коэффициентами на отмененные и незакрытые заявки.")

# ------------------------------------------------------------------ рекомендации обучения
elif page == "Рекомендации обучения":
    st.header("Персональные рекомендации обучения")
    st.markdown(
        "Система подбирает каждому работнику пять курсов. Обязательные курсы назначаются отдельно "
        "и в оценку не входят; новым работникам с низкой оценкой адаптации добавляются курсы поддержки.")
    st.subheader("Как проверялось качество")
    st.markdown(
        "Рекомендации построены по данным на 01.05.2026, затем сопоставлены с курсами, которые работники "
        "**действительно прошли** за следующие 6 месяцев.\n\n"
        "- **Доля попаданий** (в литературе HitRate@5) - доля работников, у которых хотя бы один из пяти "
        "рекомендованных курсов они затем прошли сами. Чем выше, тем точнее рекомендации.\n"
        "- **Охват каталога** - доля курсов каталога, которые хотя бы раз попали в рекомендации. "
        "Низкий охват означал бы, что всем советуют одно и то же.")
    q = D.rec_quality().rename(columns={"HitRate@5": "Доля попаданий", "Покрытие каталога": "Охват каталога"})
    q["Как подбираются курсы"] = q["Метод"].map(D.METHOD_RU)
    q["Доля попаданий, %"] = (q["Доля попаданий"] * 100).round(1)
    q["Охват каталога, %"] = (q["Охват каталога"] * 100).round(1)
    st.dataframe(q[["Метод", "Как подбираются курсы", "Доля попаданий, %", "Охват каталога, %"]], hide_index=True)
    st.altair_chart(hbar(q[["Метод", "Доля попаданий, %"]], "Метод", "Доля попаданий, %"))
    st.caption("В системе используется гибридный метод.")
    recs = load_recs()
    block = st.selectbox("Бизнес-блок", blocks)
    st.subheader("Чаще всего рекомендуемые курсы")
    st.dataframe(D.popular_courses(recs, block, r), hide_index=True)

# ------------------------------------------------------------------ контроль моделей
elif page == "Контроль моделей":
    st.header("Контроль и адаптация моделей")
    if w:
        st.success(f"Рабочая модель: версия {w['version']} - {w['variant']}, обучена по {w['trained_until'][:7]}")
    dr = D.drift()
    names = {**FEATURE_RU, "Вероятность увольнения": "Вероятность увольнения (выход модели)"}
    top = list(dr.drop(columns="Вероятность увольнения").max().sort_values(ascending=False).index[:5])
    show = dr[top + ["Вероятность увольнения"]].rename(columns=names)
    st.subheader("Сдвиг данных: PSI относительно обучающей выборки")
    lo, hi = C.PSI_LEVELS
    st.altair_chart(month_lines(show, "PSI", rules=(lo, hi)))
    st.caption(f"PSI < {lo:.2f} - сдвига нет; {lo:.2f}–{hi:.2f} - умеренный; {hi:.2f} и выше - значительный.".replace(".", ",").rstrip(","))
    st.subheader("Качество прежней рабочей модели по месяцам среза")
    st.altair_chart(month_lines(D.quality()[["ROC-AUC", "PR-AUC", "Полнота"]], "Значение метрики"))
    st.caption("Исход среза становится известен через 6 месяцев.")
    st.subheader("Реестр версий")
    st.dataframe(D.registry(), hide_index=True)
    st.subheader("Журнал действий пользователей (последние 30 записей)")
    st.dataframe(D.read_log(), hide_index=True)
