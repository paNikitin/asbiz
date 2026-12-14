"""Среда команды."""

from copy import deepcopy

from framework import BaseEnvironment


class ProjectEnv(BaseEnvironment):
    def reset(self, scenario):
        self.state = deepcopy(scenario.initial_state)
        return self.snapshot()

    def snapshot(self):
        # TODO: оставьте только нужные для сравнения поля. Не копируйте секреты.
        return deepcopy(self.state)

    def check_invariants(self):
        # TODO: верните список из 2–3 объектов InvariantCheck, по одному на каждое правило среды.
        raise NotImplementedError("добавьте проверки инвариантов")

    def evaluate_outcome(self):
        # TODO: независимо от текста модели верните success, score и summary.
        raise NotImplementedError("добавьте оценку результата по состоянию")
