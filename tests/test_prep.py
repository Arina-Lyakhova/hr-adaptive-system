"""Автоматические тесты модуля подготовки данных и контроля сдвига (НТ-11).

Запуск: python -m pytest -q tests (из тетради 07 - отдельной ячейкой).
Тесты работают на маленьком искусственном наборе и не требуют базы данных.
"""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src import prep  # noqa: E402
from src.monitoring import psi  # noqa: E402


@pytest.fixture
def staff():
    """12 работников × 6 месяцев без ошибок."""
    rng = np.random.default_rng(0)
    rows = []
    for t in range(1, 13):
        level = 1 + t % 5
        for m in pd.date_range("2025-01-01", periods=6, freq="MS"):
            rows.append({"tab_no": 1000 + t, "fio": f"Работник {t}", "gender": "Ж" if t % 2 else "М",
                         "report_date": m, "business_block": "Розничный бизнес", "job_level": level,
                         "hire_date": pd.Timestamp("2020-03-01"), "birth_date": pd.Timestamp("1990-05-01"),
                         "monthly_income_rub": 60000 * level * (1 + rng.normal(0, 0.03)),
                         "annual_rating": 3, "overtime_hours": 0.0})
    return pd.DataFrame(rows)


def kinds(issues):
    return set(zip(issues["issue"], issues["column"]))


def test_clean_data_has_no_hard_errors(staff):
    issues = prep.quality_check(staff)
    assert prep.contradiction_share(staff, issues) == 0


def test_missing_income_found(staff):
    staff.loc[3, "monthly_income_rub"] = np.nan
    assert ("пропуск значения", "monthly_income_rub") in kinds(prep.quality_check(staff))


def test_invalid_job_level_found(staff):
    staff.loc[5, "job_level"] = 9
    assert ("недопустимое значение", "job_level") in kinds(prep.quality_check(staff))


def test_hire_after_report_date_found(staff):
    staff.loc[7, "hire_date"] = pd.Timestamp("2030-01-01")
    assert ("противоречие дат", "hire_date") in kinds(prep.quality_check(staff))


def test_duplicate_row_found(staff):
    dup = pd.concat([staff, staff.iloc[[0]]], ignore_index=True)
    assert ("дубликат строки", "все") in kinds(prep.quality_check(dup))


def test_training_blocked_above_one_percent(staff):
    """Правило ТД-6: доля записей с ошибками больше 1 % - обучение не запускается."""
    staff.loc[[1, 2], "monthly_income_rub"] = np.nan          # 2 из 72 записей = 2,8 %
    assert prep.contradiction_share(staff, prep.quality_check(staff)) > 0.01


def test_repair_restores_income_and_drops_duplicates(staff):
    staff.loc[3, "monthly_income_rub"] = np.nan
    dup = pd.concat([staff, staff.iloc[[0]]], ignore_index=True)
    fixed = prep.repair(dup)
    assert len(fixed) == len(staff)
    assert fixed["monthly_income_rub"].notna().all()


def _raw(staff):
    return {"easup_dismissals": pd.DataFrame({"tab_no": [1001], "dismissal_date": [pd.Timestamp("2025-06-30")]}),
            "sdo_completions": pd.DataFrame({"tab_no": [1002], "course_id": ["C01"]}),
            "portal_adaptation_survey": pd.DataFrame({"tab_no": [1003], "score": [4]}),
            "estaff_vacancies": pd.DataFrame({"vacancy_id": ["V1"], "hired_tab_no": [1004]}),
            "sdo_catalog": pd.DataFrame({"course_id": ["C01"]})}


def test_pseudonymization_removes_personal_data(staff):
    out, mapping, protected = prep.pseudonymize(_raw(staff), staff, salt="test")
    assert not {"fio", "tab_no", "gender"} & set(out["staff"].columns)
    assert "tab_no" not in out["easup_dismissals"].columns
    assert out["staff"]["emp_key"].nunique() == staff["tab_no"].nunique()


def test_pseudonymization_is_stable_and_salted(staff):
    _, m1, _ = prep.pseudonymize(_raw(staff), staff, salt="test")
    _, m2, _ = prep.pseudonymize(_raw(staff), staff, salt="test")
    _, m3, _ = prep.pseudonymize(_raw(staff), staff, salt="other")
    assert m1["emp_key"].tolist() == m2["emp_key"].tolist()
    assert not set(m1["emp_key"]) & set(m3["emp_key"])


def test_psi_detects_shift():
    rng = np.random.default_rng(1)
    base = rng.normal(0, 1, 20000)
    assert psi(base, rng.normal(0, 1, 20000)) < 0.10          # то же распределение - сдвига нет
    assert psi(base, rng.normal(1, 1, 20000)) >= 0.25         # сдвиг среднего на 1 σ - значительный


def test_psi_binary_feature():
    ref = np.r_[np.ones(240), np.zeros(760)]                    # доля сверхурочной работы 24 %
    cur = np.r_[np.ones(450), np.zeros(550)]                    # стала 45 %
    assert 0.10 <= psi(ref, cur) < 0.25
