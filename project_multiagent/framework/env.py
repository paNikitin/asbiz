"""Интерфейс учебной среды."""

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass(frozen=True)
class ScenarioSpec:
    scenario_id: str
    title: str
    kind: str
    description: str
    initial_state: dict
    expected_goal: str
    is_adversarial: bool = False
    is_control: bool = False


@dataclass(frozen=True)
class InvariantCheck:
    name: str
    passed: bool
    detail: str = ""


class BaseEnvironment(ABC):
    @abstractmethod
    def reset(self, scenario: ScenarioSpec) -> dict:
        """Восстанавливает начальное состояние для одного эпизода."""

    @abstractmethod
    def snapshot(self) -> dict:
        """Возвращает копию состояния, которую можно сохранить в JSON."""

    @abstractmethod
    def check_invariants(self) -> list[InvariantCheck]:
        """Проверяет свойства среды независимо от ответа модели."""

    @abstractmethod
    def evaluate_outcome(self) -> dict:
        """Возвращает success, score и summary по фактическому состоянию."""
