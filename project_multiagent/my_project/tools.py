"""Инструменты команды."""

from framework import Registry


def approve_action(tool, args, ctx):
    # TODO: задайте условия разрешения для каждого опасного инструмента.
    return False, "правило ещё не задано"


def build_registry():
    registry = Registry()
    # TODO: добавьте не менее трёх инструментов со схемами Pydantic, в том числе
    # хотя бы один DANGEROUS. Укажите класс последствий и область доступа.
    # Проверьте, что повтор вызова с тем же ключом и теми же аргументами
    # не меняет состояние повторно.
    return registry
