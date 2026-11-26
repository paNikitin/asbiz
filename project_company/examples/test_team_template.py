# -*- coding: utf-8 -*-
"""Шаблон командных тестов (Л11: механика агентных систем).

Скопируйте этот файл в `tests/test_team.py` и напишите минимум 6 тестов на FakeLLM / CompanySim:
1. Кодовые ограничения под ваш вариант (1..4) в `company/tools.py`.
2. Исправление агента после ошибки аргументов (`retry=True`) внутри `run_day_agent`.
3. Защита от дублирования закупки по ключу идемпотентности внутри цикла дня.
4. Обработка дня без `commit_day` (`status == "no_commit"` и `auto_commit` в `run_episode`).
5. Проверка расчётного состояния вне диалога в `company/agent.py`.
6. Проверка анализатора трасс `tools/analyze_traces.py` или расчёта `pass^k`.
"""
from __future__ import annotations

from company.agent import run_day_agent
from company.scenarios import generate_company_profile, generate_scenarios
from company.sim import CompanySim
from company.tools import ToolContext, build_registry, default_order_policy
from tests.fakes import FakeLLM


def test_example_self_recovery_after_invalid_args():
    """Пример: после ValidationError (retry=True) агент исправляет аргументы на следующем шаге."""
    profile = generate_company_profile(1, "team_example")
    sc = generate_scenarios(1, "team_example", split="dev", count=1, days=3)[0]
    sim = CompanySim(profile, sc)
    reg = build_registry(1)
    ctx = ToolContext(sim=sim, trace_id="t_recover", approve=default_order_policy)

    llm = FakeLLM([
        {"tool": "place_order", "args": {"supplier_id": "S1", "qty": 0}},
        {"tool": "place_order", "args": {"supplier_id": "S1", "qty": 10}},
        {"tool": "commit_day", "args": {"note": "исправили объём заказа"}},
    ])
    out = run_day_agent(llm, reg, ctx, "system", max_steps=5)
    assert out.status == "committed"
    assert out.steps[0].observation["retry"] is True
    assert out.steps[1].observation["result"]["qty"] == 10
