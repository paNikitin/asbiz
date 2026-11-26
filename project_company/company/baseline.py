# -*- coding: utf-8 -*-
"""Исходная детерминированная политика (baseline) для сравнения прибыли.

Простая реактивная политика без языковой модели и без анализа текстовых сводок:
- держит базовую розничную цену;
- в конце каждого дня дозаказывает у базового поставщика S1 до целевого уровня
  запаса, если остаток плюс товары в пути опустились ниже порога;
- не реагирует на всплески/провалы спроса, аварии S1, риск списания просрочки,
  выгодные оптовые заявки и не согласует отделы в варианте 5.

Цель команды в проекте: собрать агента, который стабильно превосходит эту политику
на проверочных сценариях своего варианта без нарушений регламента.
"""
from __future__ import annotations

from .scenarios import CompanyProfile, Scenario
from .sim import CompanySim, EpisodeResult, SimError


def run_baseline(profile: CompanyProfile, scenario: Scenario) -> EpisodeResult:
    """Прогоняет исходную политику на одном сценарии."""
    sim = CompanySim(profile, scenario)
    s1 = sim.suppliers["S1"]
    target_stock = int(round(profile.base_demand * 2.5))

    while not sim.finished:
        in_transit_qty = sum(sh.qty for sh in sim.in_transit)
        position = sim.stock + in_transit_qty
        days_left = scenario.days - sim.day

        if days_left >= s1.lead_time and position < target_stock:
            need = min(target_stock - position, s1.max_order, profile.max_order_without_approval)
            max_affordable = int(sim.cash // s1.unit_cost)
            qty = min(need, max_affordable)
            if qty >= 5:
                try:
                    sim.place_order("S1", qty)
                except SimError:
                    pass
        sim.commit_day(note="baseline")

    return sim.result(agent_name="baseline")
