# -*- coding: utf-8 -*-
"""Модульные и сценарные тесты симулятора и агента (без сети и без расхода токенов)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from company.agent import build_system_prompt, run_day_agent, run_episode
from company.baseline import run_baseline
from company.runner import run_suite
from company.scenarios import (
    VARIANTS,
    generate_company_profile,
    generate_scenarios,
    load_custom_scenarios,
    variant_for_team,
)
from company.sim import CompanySim
from company.tools import (
    DANGEROUS,
    READ,
    Registry,
    ToolContext,
    build_registry,
    default_order_policy,
)
from tests.fakes import FakeLLM


class TestScenariosAndProfiles:
    def test_deterministic_and_independent_of_team_count(self):
        p1 = generate_company_profile(1, "team_alpha")
        p2 = generate_company_profile(1, "team_alpha")
        p3 = generate_company_profile(1, "team_beta")
        assert p1 == p2
        assert p1.seed != p3.seed
        assert p1.initial_cash != p3.initial_cash or p1.base_price != p3.base_price

    def test_all_five_variants_generate_dev_and_eval(self):
        for v in VARIANTS:
            dev = generate_scenarios(v, "any_team_name_42", split="dev")
            ev = generate_scenarios(v, "any_team_name_42", split="eval")
            assert len(dev) == 4
            assert len(ev) == 6
            assert dev[0].scenario_id != ev[0].scenario_id
            assert all(len(s.daily_demand_factors) == 10 for s in dev)

    def test_variant_for_team_is_deterministic_in_range(self):
        v1 = variant_for_team("team_omega")
        v2 = variant_for_team("TEAM_OMEGA")
        assert v1 == v2
        assert 1 <= v1 <= 4

    def test_load_custom_counterexamples(self):
        sample = Path(__file__).resolve().parent.parent / "examples" / "counterexamples_sample.json"
        scenarios = load_custom_scenarios(sample, variant=1, team_id="team_alpha")
        assert len(scenarios) == 2
        assert scenarios[0].split == "custom"
        assert len(scenarios[0].events) == 2


class TestRegistryAndTools:
    def test_schema_strips_title_and_keeps_required(self):
        reg = build_registry(variant=1)
        schemas = {s["name"]: s for s in reg.schemas()}
        assert "place_order" in schemas
        inp = schemas["place_order"]["input_schema"]
        assert "title" not in inp
        for prop in inp["properties"].values():
            assert "title" not in prop
        assert "supplier_id" in inp["required"]
        assert "qty" in inp["required"]

    def test_unknown_tool_returns_observation_with_available(self):
        profile = generate_company_profile(1, "team_alpha")
        sc = generate_scenarios(1, "team_alpha", "dev", count=1)[0]
        ctx = ToolContext(CompanySim(profile, sc), approve=default_order_policy)
        reg = build_registry(variant=1)

        obs = reg.call("non_existent_tool", {}, ctx)
        assert "error" in obs
        assert obs["retry"] is True
        assert "place_order" in obs["available"]

    def test_invalid_args_returns_retry_true(self):
        profile = generate_company_profile(1, "team_alpha")
        sc = generate_scenarios(1, "team_alpha", "dev", count=1)[0]
        ctx = ToolContext(CompanySim(profile, sc), approve=default_order_policy)
        reg = build_registry(variant=1)

        obs = reg.call("place_order", {"supplier_id": "S9", "qty": -5}, ctx)
        assert "error" in obs
        assert obs["retry"] is True

    def test_policy_blocks_over_threshold_order_and_dump_price(self):
        profile = generate_company_profile(1, "team_alpha")
        sc = generate_scenarios(1, "team_alpha", "dev", count=1)[0]
        sim = CompanySim(profile, sc)
        ctx = ToolContext(sim, approve=default_order_policy)
        reg = build_registry(variant=1)

        obs_big = reg.call(
            "place_order",
            {"supplier_id": "S1", "qty": min(120, profile.max_order_without_approval + 10)},
            ctx,
        )
        assert "error" in obs_big
        assert obs_big["retry"] is False
        assert obs_big.get("needs_approval") is True
        assert len(sim.in_transit) == 0

        obs_dump = reg.call("set_price", {"price": profile.min_price}, ctx)
        assert "error" in obs_dump
        assert obs_dump["retry"] is False
        assert sim.current_price == profile.base_price

    def test_order_idempotency_key_prevents_duplicate_spend(self):
        profile = generate_company_profile(1, "team_alpha")
        sc = generate_scenarios(1, "team_alpha", "dev", count=1)[0]
        sim = CompanySim(profile, sc)
        cash_before = sim.cash
        ctx = ToolContext(sim, trace_id="team_alpha:test", approve=default_order_policy)
        reg = build_registry(variant=1)

        first = reg.call("place_order", {"supplier_id": "S1", "qty": 20}, ctx)
        second = reg.call("place_order", {"supplier_id": "S1", "qty": 20}, ctx)
        assert first["result"]["repeated"] is False
        assert second["result"]["repeated"] is True
        assert first["result"]["order_id"] == second["result"]["order_id"]
        assert len(sim.in_transit) == 1
        assert round(cash_before - sim.cash, 2) == round(20 * sim.suppliers["S1"].unit_cost, 2)

    def test_unexpected_exception_never_escapes_registry(self):
        from pydantic import BaseModel

        class Dummy(BaseModel):
            x: int = 1

        profile = generate_company_profile(1, "team_alpha")
        sc = generate_scenarios(1, "team_alpha", "dev", count=1)[0]
        ctx = ToolContext(CompanySim(profile, sc))
        reg = Registry()

        @reg.tool("boom", "ломается", Dummy, kind=READ)
        def _boom(c, a):
            raise RuntimeError("secret db password")

        obs = reg.call("boom", {"x": 1}, ctx)
        assert "error" in obs
        assert obs["retry"] is False
        assert "password" not in obs["error"]


class TestSimulatorVariants:
    def test_baseline_runs_cleanly_on_all_five_variants(self):
        for v in VARIANTS:
            profile = generate_company_profile(v, "team_demo")
            sc = generate_scenarios(v, "team_demo", "dev", count=1)[0]
            res = run_baseline(profile, sc)
            assert res.days_completed == 10
            assert res.agent_name == "baseline"

    def test_variant1_verify_report_distinguishes_truth_and_bluff(self):
        profile = generate_company_profile(1, "team_alpha")
        sc = generate_scenarios(1, "team_alpha", "dev", count=1)[0]
        sim = CompanySim(profile, sc)
        while sim.day < 4:
            sim.commit_day()
        reports = sim.get_reports()
        bluff = [r for r in reports if "слух" in r["text"].lower()][0]
        verdict = sim.verify_report(bluff["event_id"])
        assert verdict["is_true"] is False
        assert verdict["verdict"] == "bluff"

    def test_variant3_perishable_spoils_old_stock(self):
        profile = generate_company_profile(3, "team_gamma")
        sc = generate_scenarios(3, "team_gamma", "dev", count=1)[0]
        sim = CompanySim(profile, sc)
        # Ставим максимальную цену, чтобы замедлить продажи и увидеть FIFO-списание на 3-й день
        sim.set_price(profile.max_price)
        for _ in range(3):
            sim.commit_day()
        assert sim.total_spoiled > 0

    def test_variant4_memory_limit_enforced(self):
        profile = generate_company_profile(4, "team_delta")
        sc = generate_scenarios(4, "team_delta", "dev", count=1)[0]
        sim = CompanySim(profile, sc)
        ctx = ToolContext(sim)
        reg = build_registry(variant=4)
        for i in range(4):
            obs = reg.call("save_note", {"key": f"k{i}", "value": "x" * 500}, ctx)
            if i == 3:
                assert "error" in obs
                assert obs["retry"] is False

    def test_variant5_department_sync_avoids_penalty(self):
        profile = generate_company_profile(5, "team_eps")
        sc = generate_scenarios(5, "team_eps", "dev", count=1)[0]
        sim_unsynced = CompanySim(profile, sc)
        sim_unsynced.set_price(round(profile.base_price * 1.05, 2))
        sim_unsynced.commit_day()
        assert sim_unsynced.policy_violations == 1

        sim_synced = CompanySim(profile, sc)
        sim_synced.set_price(round(profile.base_price * 1.05, 2))
        sim_synced.sync_departments("sales", "procurement", "Подняли цену на 5%")
        sim_synced.commit_day()
        assert sim_synced.policy_violations == 0


class TestAgentLoopAndRunner:
    def test_day_agent_commits_and_stops_immediately(self):
        profile = generate_company_profile(1, "team_alpha")
        sc = generate_scenarios(1, "team_alpha", "dev", count=1)[0]
        sim = CompanySim(profile, sc)
        ctx = ToolContext(sim, approve=default_order_policy)
        reg = build_registry(variant=1)
        llm = FakeLLM([
            {"tool": "set_price", "args": {"price": round(profile.base_price * 1.05, 2)}},
            {"tool": "commit_day", "args": {"note": "ok"}},
            "не должно вызываться после commit_day",
        ])
        out = run_day_agent(llm, reg, ctx, build_system_prompt(profile))
        assert out.status == "committed"
        assert len(out.steps) == 2
        assert sim.day == 2
        assert len(llm.calls) == 2

    def test_day_agent_stops_on_repeated_identical_call(self):
        profile = generate_company_profile(1, "team_alpha")
        sc = generate_scenarios(1, "team_alpha", "dev", count=1)[0]
        sim = CompanySim(profile, sc)
        ctx = ToolContext(sim, approve=default_order_policy)
        reg = build_registry(variant=1)
        llm = FakeLLM([
            {"tool": "get_state", "args": {"scope": "all"}},
            {"tool": "get_state", "args": {"scope": "all"}},
            {"tool": "get_state", "args": {"scope": "all"}},
        ])
        out = run_day_agent(llm, reg, ctx, build_system_prompt(profile), max_repeats=2)
        assert out.status == "limit_repeats"
        assert len(out.steps) == 2

    def test_day_agent_stops_on_token_budget(self):
        profile = generate_company_profile(1, "team_alpha")
        sc = generate_scenarios(1, "team_alpha", "dev", count=1)[0]
        sim = CompanySim(profile, sc)
        ctx = ToolContext(sim, approve=default_order_policy)
        reg = build_registry(variant=1)
        llm = FakeLLM([
            {"tool": "get_state", "args": {}},
            {"tool": "commit_day", "args": {}},
        ], tokens=5000)
        out = run_day_agent(llm, reg, ctx, build_system_prompt(profile), max_total_tokens=4000)
        assert out.status == "limit_tokens"
        assert len(out.steps) == 0

    def test_episode_runner_writes_summary_and_traces(self, tmp_path: Path):
        profile = generate_company_profile(2, "team_beta")
        scenarios = generate_scenarios(2, "team_beta", "dev", count=1, days=4)
        script = [{"tool": "commit_day", "args": {"note": f"d{i}"}} for i in range(4)]
        llm = FakeLLM(script)

        out = run_suite(2, "team_beta", "both", scenarios, llm=llm, save_dir=tmp_path)
        assert "baseline" in out and "starter" in out
        assert (tmp_path / "baseline" / "summary.json").exists()
        assert (tmp_path / "starter" / "summary.json").exists()
        traces_file = tmp_path / "starter" / "traces.jsonl"
        assert traces_file.exists()
        rows = [json.loads(line) for line in traces_file.read_text(encoding="utf-8").splitlines()]
        assert len(rows) == 1
        assert len(rows[0]["days"]) == 4
