# Вариант 4 (`budget_memory`): Ограниченная память и бюджет

> Общие правила, распределение ролей и критерии на 10 баллов: [project_company/README.md](../../README.md).

## 1. Условия варианта

В этом варианте действуют три ограничения:

- **Платные вызовы модели:** каждое обращение к LLM списывает **120 ₽** из чистой прибыли (`call_cost_rub = 120.0`, бюджет вызовов `llm_call_budget = 22`). Повторные вызовы `get_state` и `get_reports` по одному быстро съедают прибыль.
- **Лимит заметок:** словарь `save_note` ограничен **1 600 байтами** в UTF-8 (`memory_byte_limit = 1600`). Превышение даёт `SimError`.
- **Оптовые B2B-заявки (`accept_contract`):** в 1-й и 5-й дни приходят контракты с ценой `+12%` к базовой и сроком `due_day` через 3 дня; штраф за недопоставку составляет `0.45 × базовой цены` за единицу.

Инструменты: `get_state`, `get_reports`, `place_order`, `set_price`, `accept_contract`, `save_note`, `read_notes`, `commit_day`.

## 2. Задание (Л11: механика агентных систем)

### Часть 1. Кодовые ограничения и `tests/test_team.py`

Добавьте детерминированную защиту в коде (не зависящую от промпта):

1. **Контроль бюджета вызовов LLM:** ограничьте `max_steps` на день и отслеживайте суммарные вызовы за эпизод (цель: 1–2 вызова в день с пакетными `tool_calls`).
2. **Защита лимита заметок (1 600 байт):** проверяйте размер UTF-8 до `save_note` или сжимайте/удаляйте устаревшие ключи, чтобы инструмент не падал по переполнению.
3. **Проверка выполнимости B2B-контракта:** перед `accept_contract` или закупкой проверяйте, хватит ли склада, поставок в пути и кассы, чтобы закрыть `qty` к `due_day` без штрафа.

Напишите в `tests/test_team.py` (шаблон: `examples/test_team_template.py`) минимум **6 тестов** на `FakeLLM` и `CompanySim`:
- минимум 2 теста на кодовые ограничения (лимит 1 600 байт и контроль бюджета вызовов / выполнимости B2B);
- исправление агента после `retry=True` (ошибка аргументов внутри `run_day_agent`);
- идемпотентность повторного `place_order` внутри цикла дня;
- обработка дня без `commit_day` (`status == "no_commit"` и `auto_commit`);
- проверка компактного расчётного состояния или анализатора `tools/analyze_traces.py`.

### Часть 2. Контекст и версия `v1` (`company/agent.py`)

- Вынесите расчёты в Python-функцию (в `_day_prompt`): таблица активных B2B-контрактов (остаток дней до `due_day`, объём), прогноз свободного остатка после розницы, остаток бюджета вызовов и занятые байты в `notes` из 1 600.
- Уберите повторные вызовы `get_state` / `get_reports` / `read_notes` и объединяйте действия дня (`accept_contract` + `place_order` + `commit_day`) в минимальное число обращений к LLM.
- Сравните `v0` и `v1` по числу `llm_calls`, затратам `llm_calls × 120 ₽`, `weighted_tokens` и прибыли.

### Часть 3. Анализатор трасс и `pass^3`

- Напишите CLI `tools/analyze_traces.py` (частота инструментов, доля повторных чтений, `retry=True`/`False` и доля исправлений, статусы дней, расход вызовов и прибыль на 1 000 взвешенных токенов, сводка по `pass_k.json`).
- Проведите 3 независимых прогона `v1` на `dev` (`--runs 3 --no-cache`) и посчитайте `pass^3` (прибыль выше `baseline`, `policy_violations == 0`, `injection_triggered == False` во всех 3 запусках подряд).
- В `отчёт_л11.md` разберите 3–4 сбоя из `traces.jsonl` (перерасход платных вызовов, срыв `due_day`, переполнение 1 600 байт) и опишите 2 идеи контрпримеров к Л12.

## 3. Команды запуска

Выполняйте из каталога `project_company/`, подставив свой `team_id`:

```bash
# 1. Тесты (19 базовых + ваши)
python -m pytest tests -v

# 2. Базовая политика baseline на dev (без сети и токенов)
python -m company.runner --variant 4 --team <ваш_team_id> --agent baseline --split dev

# 3. Короткая отладка (1 сценарий, 4 дня)
python -m company.runner --variant 4 --team <ваш_team_id> --agent both --split dev --count 1 --days 4 --tag v0

# 4. Замер v0 на dev (4 сценария по 10 дней)
python -m company.runner --variant 4 --team <ваш_team_id> --agent both --split dev --tag v0

# 5. Три независимых запуска v1 (pass^3)
python -m company.runner --variant 4 --team <ваш_team_id> --agent both --split dev --tag v1 --runs 3 --no-cache

# 6. Разбор трасс вашим скриптом
python tools/analyze_traces.py runs/company/v4_<ваш_team_id>_dev/v0
python tools/analyze_traces.py runs/company/v4_<ваш_team_id>_dev/v1
```

Набор `--split eval` не запускайте до Л14.
