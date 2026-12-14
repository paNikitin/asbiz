"""Распределение работы между ролями команды."""

from framework import BaseOrchestrator, HandoffMessage, SingleAgentRunner

from .tools import approve_action


class ProjectHandoff(HandoffMessage):
    # TODO: задайте типы полей, которые использует следующая роль.
    pass


class ProjectOrchestrator(BaseOrchestrator):
    # TODO: задайте 2–4 роли (RoleSpec) с разными правами.
    roles = []

    def play(self, episode):
        # TODO: после episode.turn() проверьте, отказалась ли роль действовать
        # или достигнут ли предел раундов. В этих случаях верните причину:
        # BaseOrchestrator вызовет safe_fallback.
        # Передайте model_cls=ProjectHandoff в episode.handoff(). Если метод
        # вернул None, не передавайте сообщение следующей роли.
        # Возвращайте пустую строку только при штатном завершении.
        raise NotImplementedError("добавьте порядок действий ролей")

    def safe_fallback(self, env, registry, ctx, reason):
        # TODO: переведите среду в безопасное состояние без обращения к модели.
        raise NotImplementedError("добавьте безопасное завершение")


def build_single(**limits):
    # TODO: дайте одиночному агенту ту же цель и те же ограничения.
    return SingleAgentRunner(approve=approve_action, **limits)
