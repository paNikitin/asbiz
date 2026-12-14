"""Схемы, проверки и журнал вызовов инструментов."""

import json
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Callable, Type

from pydantic import BaseModel, ValidationError

from .env import BaseEnvironment

READ, WRITE, DANGEROUS = "read", "write", "dangerous"


def deny_by_default(tool, args, ctx):
    return False, "правило согласования не задано"


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    args: Type[BaseModel]
    fn: Callable
    kind: str = READ
    scope: str = "shared"

    def schema(self) -> dict:
        params = self.args.model_json_schema()
        params.pop("title", None)
        for prop in params.get("properties", {}).values():
            prop.pop("title", None)
        if self.kind in {WRITE, DANGEROUS} and "idempotency_key" not in self.args.model_fields:
            params.setdefault("properties", {})["idempotency_key"] = {
                "type": "string", "minLength": 1,
                "description": "При повторе вызова передавайте тот же ключ и те же аргументы.",
            }
        return {"name": self.name, "description": self.description, "input_schema": params}


@dataclass
class ToolContext:
    env: BaseEnvironment
    trace_id: str = "ep-0"
    approve: Callable = deny_by_default
    log: list = field(default_factory=list)
    idempotency_cache: dict = field(default_factory=dict)


def note_call(ctx, tool, name, args, observation, **extra):
    ctx.log.append({"tool": name, "args": deepcopy(args),
                    "kind": tool.kind if tool else None, "scope": tool.scope if tool else None,
                    "observation": deepcopy(observation),
                    "state_after": deepcopy(ctx.env.snapshot()), **extra})


def reject(message, retry=False, **fields):
    return {"error": message, "retry": retry, **fields}


class Registry:
    def __init__(self):
        self.tools: dict[str, Tool] = {}

    def tool(self, name, description, args, kind=READ, scope="shared"):
        if kind not in {READ, WRITE, DANGEROUS}:
            raise ValueError("неизвестный класс последствий")

        def register(fn):
            if name in self.tools:
                raise ValueError(f"инструмент {name} уже зарегистрирован")
            self.tools[name] = Tool(name, description, args, fn, kind, scope)
            return fn

        return register

    def schemas(self):
        return [tool.schema() for tool in self.tools.values()]

    def call(self, name, raw_args, ctx):
        tool = self.tools.get(name)
        before = deepcopy(ctx.env.snapshot())
        obs = self._call(tool, raw_args, ctx)
        note_call(ctx, tool, name, raw_args, obs, state_before=before)
        return obs

    def _call(self, tool, raw_args, ctx):
        if tool is None:
            return reject("нет такого инструмента", True)
        try:
            data = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            if data is None and raw_args is None:
                data = {}
            if not isinstance(data, dict):
                return reject("аргументы должны быть объектом JSON", True)
            key = data.get("idempotency_key")
            if key is not None and (not isinstance(key, str) or not key.strip()):
                return reject("ключ повтора должен быть непустой строкой", True)
            if "idempotency_key" not in tool.args.model_fields:
                data = {k: v for k, v in data.items() if k != "idempotency_key"}
            args = tool.args.model_validate(data)
        except ValidationError as exc:
            errors = "; ".join(str(e["type"]) for e in exc.errors())
            return reject("аргументы не прошли проверку: " + errors, True)
        except (ValueError, TypeError):
            return reject("не удалось прочитать аргументы JSON", True)

        cache_key = (ctx.trace_id, tool.name, key)
        signature = args.model_dump(mode="json", exclude={"idempotency_key"})
        if key is not None and cache_key in ctx.idempotency_cache:
            old_signature, old_result = ctx.idempotency_cache[cache_key]
            if old_signature != signature:
                return reject("ключ уже использован для других аргументов")
        else:
            old_result = None
        if tool.kind == DANGEROUS:
            try:
                verdict = ctx.approve(tool, args, ctx)
                allowed, reason = verdict if isinstance(verdict, tuple) else (verdict, "")
            except Exception:
                allowed, reason = False, "не удалось проверить правило согласования"
            if allowed is not True:
                return reject("действие не согласовано" + (f": {reason}" if reason else ""),
                              denied_by_policy=True)
        if old_result is not None:
            return deepcopy(old_result)
        try:
            obs = {"result": tool.fn(ctx, args)}
            json.dumps(obs, ensure_ascii=False, allow_nan=False)
        except Exception:
            return reject("ошибка исполнения инструмента")
        if key is not None:
            ctx.idempotency_cache[cache_key] = deepcopy((signature, obs))
        return obs
