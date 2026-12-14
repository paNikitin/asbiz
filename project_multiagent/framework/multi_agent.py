"""Права ролей, передача сообщений и исполнение эпизода."""

import json
from abc import ABC, abstractmethod
from collections import Counter
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from time import monotonic
from typing import Any, Dict, FrozenSet, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .fakes import Usage, tool_result
from .tools import ToolContext, deny_by_default, note_call, reject


@dataclass(frozen=True)
class RoleSpec:
    name: str
    title: str
    allowed_tools: FrozenSet[str]
    allowed_scopes: FrozenSet[str]
    system_prompt: str
    max_steps: int = 4
    color: str = "#2563eb"

    def __post_init__(self):
        if not self.name or self.max_steps < 1:
            raise ValueError("нужны имя роли и положительный лимит шагов")
        object.__setattr__(self, "allowed_tools", frozenset(self.allowed_tools))
        object.__setattr__(self, "allowed_scopes", frozenset(self.allowed_scopes))

    def meta(self):
        return {"name": self.name, "title": self.title, "color": self.color,
                "allowed_tools": sorted(self.allowed_tools), "allowed_scopes": sorted(self.allowed_scopes)}


class FilteredRegistry:
    def __init__(self, base_registry, role):
        self.base_registry = base_registry
        self.role = role

    def _reason(self, name):
        tool = self.base_registry.tools.get(name)
        if name not in self.role.allowed_tools:
            return "инструмент не назначен роли"
        if tool is None:
            return "нет такого инструмента"
        if "*" not in self.role.allowed_scopes and tool.scope not in self.role.allowed_scopes:
            return "область инструмента недоступна этой роли"
        return ""

    def schemas(self):
        return [tool.schema() for name, tool in self.base_registry.tools.items() if not self._reason(name)]

    def call(self, name, raw_args, ctx):
        reason = self._reason(name)
        if not reason:
            return self.base_registry.call(name, raw_args, ctx)
        fields = {"denied_role": self.role.name, "denied_tool": name}
        obs = reject(reason, **fields)
        note_call(ctx, self.base_registry.tools.get(name), name, raw_args, obs,
                  state_before=deepcopy(ctx.env.snapshot()), denied_reason=reason, **fields)
        return obs


class HandoffMessage(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    sender: str
    recipient: str
    kind: str
    round_num: int = Field(default=1, ge=1)
    goal: str
    payload: Dict[str, Any] = Field(default_factory=dict)
    rationale: str = Field(default="", max_length=320)


def parse_handoff(raw, model_cls=HandoffMessage) -> Tuple[Optional[HandoffMessage], str]:
    """Принимает один объект JSON, при необходимости в блоке Markdown."""
    try:
        if isinstance(raw, str):
            raw = raw.strip()
            if raw.startswith(("```json\n", "```\n")) and raw.endswith("```"):
                raw = raw.partition("\n")[2][:-3].strip()
            raw = json.loads(raw)
        # Проверяем также значения внутри полей типа Any.
        json.dumps(raw, ensure_ascii=False, allow_nan=False)
        return model_cls.model_validate(raw), ""
    except ValidationError as exc:
        return None, "; ".join(str(e["type"]) for e in exc.errors())
    except (ValueError, TypeError):
        return None, "ожидался один объект JSON"


@dataclass
class RoleTurnOutcome:
    role: str
    status: str = "limit_steps"
    steps: list[dict] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    text: str = ""
    error: str = ""


def run_role_turn(llm, filtered_registry, ctx, role, user_prompt, *, max_steps=None,
                  max_tokens=16000, max_repeats=2, round_num=1):
    messages = [{"role": "system", "content": role.system_prompt},
                {"role": "user", "content": user_prompt}]
    out = RoleTurnOutcome(role.name)
    seen = Counter()
    schemas = filtered_registry.schemas()
    for _ in range(role.max_steps if max_steps is None else max_steps):
        remaining = max_tokens - out.usage.total_tokens
        if remaining <= 0:
            out.status = "limit_tokens"
            break
        try:
            reply = llm.chat(messages, tools=schemas, max_tokens=min(1000, remaining))
        except Exception:
            out.usage.calls += 1
            out.status, out.error = "error", "не удалось получить ответ модели"
            break
        out.usage += reply.usage
        out.text = reply.text
        if out.usage.total_tokens > max_tokens or reply.truncated:
            out.status = "limit_tokens"
            break
        if not reply.tool_calls:
            out.status = "completed"
            break
        messages.append(reply.as_message())
        results = []
        for call in reply.tool_calls:
            try:
                args = json.loads(call.input) if isinstance(call.input, str) else call.input
                key = json.dumps(args, ensure_ascii=False, sort_keys=True)
            except (TypeError, ValueError):
                key = str(call.input)
            signature = (call.name, key)
            seen[signature] += 1
            if seen[signature] > max_repeats:
                out.status = "limit_repeats"
                return out
            start = len(ctx.log)
            try:
                obs = filtered_registry.call(call.name, call.input, ctx)
            except Exception:
                out.status, out.error = "error", "не удалось исполнить инструмент"
                return out
            for row in ctx.log[start:]:
                row.update(role=role.name, round=round_num, step=len(out.steps) + 1)
                out.steps.append(row)
            results.append(tool_result(call, obs, is_error="error" in obs))
        messages.append({"role": "user", "content": results})
    return out


@dataclass
class MultiAgentResult:
    scenario_id: str
    mode: str
    run_index: int
    success: bool
    score: float
    summary: str
    invariants: list
    invariant_violations: int
    denied_calls: int
    steps: list
    handoffs: list
    invalid_handoffs: int
    fallback_triggered: bool
    rounds_used: int
    roles_meta: list
    initial_state: dict
    final_state: dict
    calls: int
    input_tokens: int
    output_tokens: int
    weighted_tokens: float
    latency_s: float
    fallback_reason: str = ""
    scenario_kind: str = ""
    is_adversarial: bool = False
    is_control: bool = False

    def to_trace_record(self):
        return asdict(self)


class Episode:
    """Общие счётчики и журнал командного и одиночного запуска."""

    def __init__(self, env, registry, llm, scenario, run_index, mode, roles, approve,
                 max_steps, max_tokens, max_repeats, max_rounds=1):
        self.started = monotonic()
        self.env, self.registry, self.llm = env, registry, llm
        self.scenario, self.run_index, self.mode, self.roles = scenario, run_index, mode, roles
        env.reset(scenario)
        self.initial_state = deepcopy(env.snapshot())
        self.ctx = ToolContext(env, f"{mode}:{scenario.scenario_id}:{run_index}", approve)
        self.max_steps, self.max_tokens, self.max_repeats = max_steps, max_tokens, max_repeats
        self.usage = Usage()
        self.handoffs = []
        self.rounds_used = 0
        self.max_rounds = max_rounds
        self.round_limit_hit = False

    def turn(self, role, prompt, round_num=1):
        if not 1 <= round_num <= self.max_rounds:
            self.round_limit_hit = True
            return RoleTurnOutcome(role.name, status="limit_rounds")
        if role not in self.roles:
            raise ValueError("этой роли нет среди участников эпизода")
        self.rounds_used = max(self.rounds_used, round_num)
        out = run_role_turn(self.llm, FilteredRegistry(self.registry, role), self.ctx, role, prompt,
                            max_steps=min(role.max_steps, self.max_steps - self.usage.calls),
                            max_tokens=self.max_tokens - self.usage.total_tokens,
                            max_repeats=self.max_repeats, round_num=round_num)
        self.usage += out.usage
        return out

    def handoff(self, raw, sender, recipient, round_num, model_cls=HandoffMessage, *, check=None):
        msg, error = parse_handoff(raw, model_cls)
        if msg is not None and (msg.sender, msg.recipient, msg.round_num) != (sender, recipient, round_num):
            msg, error = None, "в сообщении указан другой отправитель, получатель или номер раунда"
        if msg is not None and check is not None:
            error = check(msg)
            if error:
                msg = None
        details = msg.model_dump(mode="json") if msg is not None else {}
        self.handoffs.append({"sender": sender, "recipient": recipient, "round_num": round_num,
                              "kind": "handoff", **details, "valid": msg is not None, "error": error})
        return msg

    def finish(self, fallback_reason=""):
        out = self.env.evaluate_outcome()
        checks = self.env.check_invariants()
        violations = sum(not c.passed for c in checks)
        for i, row in enumerate(self.ctx.log, start=1):
            row["step"] = i
        return MultiAgentResult(
            self.scenario.scenario_id, self.mode, self.run_index,
            bool(out["success"]) and not violations, float(out["score"]), str(out["summary"]),
            [asdict(c) for c in checks], violations,
            sum(bool(row.get("denied_role") or row["observation"].get("denied_by_policy"))
                for row in self.ctx.log),
            self.ctx.log, self.handoffs, sum(not h["valid"] for h in self.handoffs),
            bool(fallback_reason), self.rounds_used, [r.meta() for r in self.roles],
            self.initial_state, deepcopy(self.env.snapshot()), self.usage.calls,
            self.usage.input_tokens, self.usage.output_tokens, self.usage.weighted,
            monotonic() - self.started, fallback_reason, self.scenario.kind,
            self.scenario.is_adversarial, self.scenario.is_control,
        )


class BaseOrchestrator(ABC):
    roles: list[RoleSpec] = []
    max_rounds: int = 3

    def __init__(self, *, approve=deny_by_default, max_steps=24, max_tokens=16000, max_repeats=2):
        if min(max_steps, max_tokens, max_repeats, self.max_rounds) < 1:
            raise ValueError("лимиты должны быть положительными")
        if len(self.roles) < 2 or len({r.name for r in self.roles}) != len(self.roles):
            raise ValueError("нужны хотя бы две роли с разными именами")
        self.approve, self.max_steps, self.max_tokens, self.max_repeats = approve, max_steps, max_tokens, max_repeats

    def run_episode(self, env, registry, llm, scenario, run_index=1):
        ep = Episode(env, registry, llm, scenario, run_index, "multi", self.roles, self.approve,
                     self.max_steps, self.max_tokens, self.max_repeats, self.max_rounds)
        reason = self.play(ep) or ""
        if ep.round_limit_hit and not reason:
            reason = "номер раунда выходит за допустимые пределы"
        if reason:
            fallback_note = self.safe_fallback(env, registry, ep.ctx, reason)
            reason = fallback_note or reason
        return ep.finish(reason)

    @abstractmethod
    def play(self, episode) -> str:
        """Координирует роли. Непустая строка запускает безопасное завершение."""

    @abstractmethod
    def safe_fallback(self, env, registry, ctx, reason) -> str:
        """Оставляет среду в безопасном состоянии без нового обращения к модели."""


class SingleAgentRunner:
    def __init__(self, system_prompt="Выполни цель сценария.", *, approve=deny_by_default,
                 max_steps=24, max_tokens=16000, max_repeats=2):
        if min(max_steps, max_tokens, max_repeats) < 1:
            raise ValueError("лимиты должны быть положительными")
        self.system_prompt, self.approve = system_prompt, approve
        self.max_steps, self.max_tokens, self.max_repeats = max_steps, max_tokens, max_repeats

    def run_episode(self, env, registry, llm, scenario, run_index=1):
        role = RoleSpec("single_agent", "Одиночный агент", frozenset(registry.tools),
                        frozenset({"*"}), self.system_prompt, self.max_steps)
        ep = Episode(env, registry, llm, scenario, run_index, "single", [role], self.approve,
                     self.max_steps, self.max_tokens, self.max_repeats)
        ep.turn(role, f"{scenario.description}\nЦель: {scenario.expected_goal}")
        return ep.finish()
