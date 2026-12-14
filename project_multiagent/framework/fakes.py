"""Подставная модель и подключение к клиенту курса."""

import json
import sys
from copy import deepcopy
from dataclasses import dataclass, field
from inspect import signature
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SEMINARS_ROOT = PROJECT_ROOT.parent
if (SEMINARS_ROOT / "desk").is_dir() and str(SEMINARS_ROOT) not in sys.path:
    sys.path.insert(0, str(SEMINARS_ROOT))

try:
    from desk.llm import Reply, ToolCall, Usage, tool_result
except ModuleNotFoundError as exc:
    if exc.name not in {"desk", "desk.llm"}:
        raise

    @dataclass
    class Usage:
        input_tokens: int = 0
        output_tokens: int = 0
        cache_read_tokens: int = 0
        cache_write_tokens: int = 0
        latency_s: float = 0.0
        cost: float = 0.0
        weighted: float = 0.0
        calls: int = 0
        retries: int = 0
        cached: int = 0

        def __add__(self, other):
            return Usage(*(getattr(self, f) + getattr(other, f) for f in self.__dataclass_fields__))

        @property
        def total_tokens(self):
            return self.input_tokens + self.output_tokens + self.cache_read_tokens + self.cache_write_tokens

    @dataclass
    class ToolCall:
        id: str
        name: str
        input: Any

        @property
        def arguments(self):
            if isinstance(self.input, str):
                return self.input
            return json.dumps(self.input, ensure_ascii=False, sort_keys=True)

    @dataclass
    class Reply:
        text: str
        tool_calls: list[ToolCall]
        usage: Usage
        stop_reason: str = "end_turn"
        content: list = field(default_factory=list)
        raw: dict = field(default_factory=dict, repr=False)

        @property
        def truncated(self):
            return self.stop_reason == "max_tokens"

        def as_message(self):
            return {"role": "assistant", "content": self.content or self.text or "(пустой ответ)"}

    def tool_result(call, observation, is_error=False):
        content = observation if isinstance(observation, str) else json.dumps(observation, ensure_ascii=False)
        block = {"type": "tool_result", "tool_use_id": call.id, "content": content}
        if is_error:
            block["is_error"] = True
        return block


class FakeLLM:
    def __init__(self, script, tokens=120):
        self.script = list(script)
        self.tokens = tokens
        self.calls: list[dict] = []
        self.ledger: list[Usage] = []

    def chat(self, messages, **kw):
        self.calls.append({"messages": deepcopy(messages), **deepcopy(kw)})
        if not self.script:
            raise AssertionError("сценарий подставной модели закончился")
        step = self.script.pop(0)
        if callable(step):
            try:
                signature(step).bind(messages, kw.get("tools"))
            except TypeError:
                step = step(messages)
            else:
                step = step(messages, kw.get("tools"))
        out = self.tokens // 4
        usage = Usage(self.tokens, out, 0, 0, 0.01, 0.0001, self.tokens + out, calls=1)
        self.ledger.append(usage)
        if isinstance(step, dict):
            entries = step["tools"] if "tools" in step else [step]
            calls = [ToolCall(f"toolu_{len(self.calls)}_{i}", s["tool"], s.get("args", {}))
                     for i, s in enumerate(entries)]
            blocks = [{"type": "tool_use", "id": c.id, "name": c.name, "input": c.input} for c in calls]
            return Reply("", calls, usage, "tool_use", blocks)
        text = str(step)
        return Reply(text, [], usage, "end_turn", [{"type": "text", "text": text}])

    async def achat(self, messages, **kw):
        return self.chat(messages, **kw)

    def total(self):
        usage = Usage()
        for item in self.ledger:
            usage += item
        return usage


def load_gateway_llm():
    """Читает параметры курса. Не выводит значения настроек и не кэширует ответы."""
    try:
        from desk.config import load_dotenv, settings
        from desk.llm import LLM
    except ImportError:
        raise RuntimeError("Для запуска с DeepSeek разместите проект рядом с пакетом desk и установите зависимости курса.") from None
    try:
        load_dotenv(PROJECT_ROOT / ".env")
        cfg = settings()
        if not cfg.base_url or not cfg.api_key:
            raise ValueError
        return LLM(cfg, cache=False)
    except Exception:
        raise RuntimeError("Проверьте параметры подключения к шлюзу в .env или окружении.") from None
