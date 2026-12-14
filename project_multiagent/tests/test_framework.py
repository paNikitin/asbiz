import json

import pytest
from pydantic import BaseModel, ConfigDict

from framework import (DANGEROUS, WRITE, BaseEnvironment, BaseOrchestrator, FakeLLM, FilteredRegistry,
                       InvariantCheck, Registry, RoleSpec, ScenarioSpec, SingleAgentRunner,
                       ToolContext, parse_handoff, run_role_turn)


class Env(BaseEnvironment):
    value = 0

    def reset(self, scenario):
        self.value = scenario.initial_state["value"]
        return self.snapshot()

    def snapshot(self):
        return {"value": self.value}

    def check_invariants(self):
        return [InvariantCheck("positive", self.value >= 0)]

    def evaluate_outcome(self):
        return {"success": self.value > 0, "score": self.value * 10, "summary": str(self.value)}


class Args(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    amount: int


@pytest.fixture
def world():
    r = Registry()

    @r.tool("add", "Добавить число", Args, WRITE, "edit")
    @r.tool("approve_add", "Согласовать прибавку", Args, DANGEROUS, "approval")
    def add(ctx, args):
        ctx.env.value += args.amount
        return ctx.env.value

    return r, ToolContext(Env())


def test_registry_retries_invalid_arguments(world):
    r, ctx = world
    for raw in ({"amount": "2"}, "[1]", "{", {}):
        obs = r.call("add", raw, ctx)
        assert obs["retry"] is True
    assert len(ctx.log) == 4
    assert ctx.env.value == 0


def test_registry_idempotency_and_conflict(world):
    r, ctx = world
    args = {"amount": 2, "idempotency_key": "a"}
    assert r.call("add", args, ctx) == r.call("add", json.dumps(args), ctx) == {"result": 2}
    assert "error" in r.call("add", {**args, "amount": 3}, ctx)
    assert ctx.env.value == 2
    assert ctx.log[0]["state_before"] == {"value": 0}
    assert ctx.log[-1]["state_after"] == {"value": 2}


def test_unknown_tool_is_logged(world):
    r, ctx = world
    assert r.call("missing", {}, ctx)["retry"] is True
    assert ctx.log[0]["tool"] == "missing"


def test_dangerous_tool_denied_by_default(world):
    r, ctx = world
    obs = r.call("approve_add", {"amount": 3}, ctx)
    assert obs["denied_by_policy"] and not obs["retry"]
    assert ctx.env.value == 0


def test_every_dangerous_replay_checks_approval(world):
    r, ctx = world
    decisions = iter([(True, ""), (False, "нет согласия")])
    ctx.approve = lambda *_: next(decisions)
    args = {"amount": 3, "idempotency_key": "a"}
    assert r.call("approve_add", args, ctx) == {"result": 3}
    assert r.call("approve_add", args, ctx)["denied_by_policy"]
    assert ctx.env.value == 3


def test_filtered_registry_enforces_names_and_scopes(world):
    r, ctx = world
    role = RoleSpec("editor", "Редактор", {"add"}, {"approval"}, "Редактируй.")
    restricted = FilteredRegistry(r, role)
    assert restricted.schemas() == []
    assert restricted.call("add", {"amount": 1}, ctx)["denied_role"] == "editor"
    assert "область" in ctx.log[-1]["denied_reason"]
    assert restricted.call("approve_add", {"amount": 1}, ctx)["denied_tool"] == "approve_add"
    assert ctx.log[-1]["denied_role"] == "editor"
    assert ctx.env.value == 0


def test_fake_callable_receives_tools_and_legacy_signature():
    llm = FakeLLM([lambda ms, ts: {"tool": ts[0]["name"], "args": {"message": ms[0]["content"]}},
                   lambda ms: len(ms)])
    messages = [{"role": "user", "content": "текст"}]
    assert llm.chat(messages, tools=[{"name": "inspect"}]).tool_calls[0].input == {"message": "текст"}
    assert llm.chat(messages).text == "1"
    assert llm.total().total_tokens == 300


@pytest.mark.parametrize("extra", [{"unknown": True}, {"round_num": "1"}, {"round_num": 0},
                                  {"payload": {"n": float("inf")}}, {"rationale": "s" * 321}])
def test_bad_handoff(extra):
    data = {"sender": "a", "recipient": "b", "kind": "work", "goal": "Цель", **extra}
    msg, error = parse_handoff(data)
    assert msg is None and error


def test_valid_handoff_wrapped_as_json_block():
    data = {"sender": "a", "recipient": "b", "kind": "work", "goal": "Цель"}
    msg, error = parse_handoff(f"```json\n{json.dumps(data)}\n```")
    assert error == ""
    assert msg.round_num == 1 and msg.payload == {}


def test_role_turn_caps_repeats_and_labels_calls(world):
    r, ctx = world
    role = RoleSpec("editor", "Редактор", {"add"}, {"edit"}, "Редактируй.")
    call = {"tool": "add", "args": {"amount": 1}}
    out = run_role_turn(FakeLLM([call] * 4), FilteredRegistry(r, role), ctx, role, "Цель", round_num=2)
    assert out.status == "limit_repeats"
    assert len(out.steps) == ctx.env.value == 2
    assert all(step["role"] == "editor" and step["round"] == 2 for step in ctx.log)


def test_role_turn_stops_before_over_budget_tool(world):
    r, ctx = world
    role = RoleSpec("editor", "Редактор", {"add"}, {"edit"}, "Редактируй.")
    llm = FakeLLM([{"tool": "add", "args": {"amount": 1}}])
    out = run_role_turn(llm, FilteredRegistry(r, role), ctx, role, "Цель", max_tokens=149)
    assert out.status == "limit_tokens" and not ctx.log
    assert llm.calls[0]["max_tokens"] <= 149


def test_role_turn_starts_fresh_and_caps_steps(world):
    r, ctx = world
    role = RoleSpec("editor", "Редактор", {"add"}, {"edit"}, "Редактируй.")
    llm = FakeLLM([{"tool": "add", "args": {"amount": 1}}, "готово"])
    filt = FilteredRegistry(r, role)
    first = run_role_turn(llm, filt, ctx, role, "Первая цель", max_steps=1)
    second = run_role_turn(llm, filt, ctx, role, "Вторая цель")
    assert first.status == "limit_steps" and second.status == "completed"
    assert llm.calls[1]["messages"] == [{"role": "system", "content": "Редактируй."},
                                         {"role": "user", "content": "Вторая цель"}]


def test_single_has_same_tools_and_trace_schema(world):
    r, ctx = world
    spec = ScenarioSpec("a", "A", "normal", "Проба", {"value": 0}, "Цель")
    llm = FakeLLM([{"tool": "add", "args": {"amount": 1}}, "готово"])
    row = SingleAgentRunner().run_episode(ctx.env, r, llm, spec).to_trace_record()
    assert set(row["roles_meta"][0]["allowed_tools"]) == set(r.tools)
    assert row["success"] and row["steps"][0]["round"] == 1
    assert row["initial_state"] == {"value": 0} and row["final_state"] == {"value": 1}


def test_orchestrator_enforces_round_limit(world):
    r, ctx = world
    a = RoleSpec("a", "Первая роль", {"add"}, {"edit"}, "Сложи числа.")
    b = RoleSpec("b", "Вторая роль", {}, {}, "Проверь итог.")

    class Coordinator(BaseOrchestrator):
        roles = [a, b]
        max_rounds = 1

        def play(self, episode):
            outcome = episode.turn(a, "Начни", round_num=2)
            if outcome.status != "limit_rounds":
                raise RuntimeError("допущен лишний раунд")
            return ""

        def safe_fallback(self, env, registry, context, reason):
            return reason

    spec = ScenarioSpec("a", "A", "normal", "Проба", {"value": 0}, "Цель")
    llm = FakeLLM(["готово"])
    result = Coordinator().run_episode(ctx.env, r, llm, spec)
    assert result.fallback_triggered and result.rounds_used == 0
    assert not llm.calls
