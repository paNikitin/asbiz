"""Общие компоненты каркаса итогового проекта."""

from .env import BaseEnvironment, InvariantCheck, ScenarioSpec
from .fakes import FakeLLM, load_gateway_llm
from .multi_agent import (BaseOrchestrator, FilteredRegistry, HandoffMessage, MultiAgentResult,
                          RoleSpec, SingleAgentRunner, parse_handoff, run_role_turn)
from .tools import DANGEROUS, READ, WRITE, Registry, Tool, ToolContext

__all__ = ["BaseEnvironment", "InvariantCheck", "ScenarioSpec", "FakeLLM", "load_gateway_llm",
           "BaseOrchestrator", "FilteredRegistry", "HandoffMessage", "MultiAgentResult",
           "RoleSpec", "SingleAgentRunner", "parse_handoff", "run_role_turn",
           "DANGEROUS", "READ", "WRITE", "Registry", "Tool", "ToolContext"]
