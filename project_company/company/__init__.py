# -*- coding: utf-8 -*-
"""Симулятор и агентный каркас проекта «Компания под управлением агентов».

Курс «Агентные системы в бизнесе», ВШЭ, 2026.
"""
from __future__ import annotations

from .scenarios import (
    VARIANTS,
    CompanyProfile,
    DayEvent,
    Scenario,
    VariantInfo,
    generate_company_profile,
    generate_scenarios,
    load_custom_scenarios,
    variant_for_team,
)
from .sim import CompanySim, DaySummary, EpisodeResult, SimError

__all__ = [
    "VARIANTS",
    "VariantInfo",
    "CompanyProfile",
    "DayEvent",
    "Scenario",
    "generate_company_profile",
    "generate_scenarios",
    "load_custom_scenarios",
    "variant_for_team",
    "CompanySim",
    "DaySummary",
    "EpisodeResult",
    "SimError",
]
