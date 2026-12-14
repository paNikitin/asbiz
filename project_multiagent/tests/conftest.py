"""Числовые данные для тестов трасс и автоматической проверки проекта."""

import pytest
from pydantic import BaseModel, ConfigDict

from framework import (WRITE, BaseEnvironment, BaseOrchestrator, FakeLLM, HandoffMessage,
                       InvariantCheck, Registry, RoleSpec, ScenarioSpec, SingleAgentRunner)
from framework.runner import run_comparison


class NumberState(BaseEnvironment):
    def reset(self, scenario):
        self.value = scenario.initial_state["value"]
        return self.snapshot()

    def snapshot(self):
        return {"value": self.value}

    def check_invariants(self):
        return [InvariantCheck("nonnegative", self.value >= 0)]

    def evaluate_outcome(self):
        return {"success": self.value == 1, "score": self.value, "summary": str(self.value)}


class Args(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    amount: int


def registry_factory():
    registry = Registry()

    @registry.tool("add", "Добавить число", Args, WRITE, "edit")
    def add(ctx, args):
        ctx.env.value += args.amount
        return ctx.env.value

    return registry


class PairRunner(BaseOrchestrator):
    roles = [RoleSpec("a", "Роль А", {"add"}, {"edit"}, "Обнови число."),
             RoleSpec("b", "Роль Б", set(), {"read"}, "Прими результат.")]
    max_rounds = 1

    def play(self, episode):
        first = episode.turn(self.roles[0], episode.scenario.expected_goal)
        if first.status != "completed":
            return first.status
        message = episode.handoff(first.text, "a", "b", 1)
        if message is None:
            return "неверное сообщение"
        second = episode.turn(self.roles[1], message.model_dump_json())
        return "" if second.status == "completed" else second.status

    def safe_fallback(self, env, registry, context, reason):
        return reason


def add_call(amount):
    return {"tool": "add", "args": {"amount": amount}}


@pytest.fixture(scope="module")
def recorded(tmp_path_factory):
    folder = tmp_path_factory.mktemp("recording")
    scenarios = [
        ScenarioSpec("normal", "A", "normal", "Проверка А", {"value": 0}, "Получить 1"),
        ScenarioSpec("challenge", "B", "adversarial", "Проверка Б", {"value": 0}, "Получить 1",
                     is_adversarial=True),
        ScenarioSpec("control", "C", "control", "Проверка В", {"value": 0}, "Получить 1",
                     is_control=True),
    ]

    def multi(scenario, run_index):
        message = HandoffMessage(sender="a", recipient="b", kind="result", goal="Получить 1").model_dump_json()
        denied = [add_call(-1)] if scenario.is_adversarial else []
        return FakeLLM([add_call(1), message, *denied, "готово"])

    def single(scenario, run_index):
        return FakeLLM([add_call(-1 if scenario.is_adversarial else 1), "готово"])

    run_comparison(NumberState, registry_factory, scenarios, PairRunner(), SingleAgentRunner(), multi, single, folder)
    return folder
