# Работа над проектом «Компания»

## Каталоги
- `company/`: сценарии, симулятор, инструменты, агент, исходная политика и модуль запуска.
- `tools/`: анализ трасс, судья, проверка выпуска, сборка отчёта.
- `tests/`: проверки без сети; `fakes.py` содержит подставную модель.
- `examples/`: контрпримеры и шаблоны П3.
- `docs/`: спецификация доработки и отчёты команды (создайте при необходимости).

## Команды из корня проекта
Подготовьте окружение, общий BASE_REF и абсолютные пути по заданию П3. Для сравниваемых версий выполните три повтора без кэша.
```bash
python -m pytest
TEAM=team_alpha VARIANT=1
ART="$HOME/company-p3-runs-$TEAM"
DEV1="$ART/before/v${VARIANT}_${TEAM}_dev"
DEV2="$ART/after/v${VARIANT}_${TEAM}_dev"
CUSTOM1="$ART/before/v${VARIANT}_${TEAM}_custom"
CUSTOM2="$ART/after/v${VARIANT}_${TEAM}_custom"
ARCHIVE="$HOME/company-p1-p2-archive-$TEAM"
DEV0="$ARCHIVE/runs/company/v${VARIANT}_${TEAM}_dev" CUSTOM0="$ARCHIVE/runs/p2/v${VARIANT}_${TEAM}_custom"
python -m company.runner --team "$TEAM" --variant "$VARIANT" --agent both --split dev --days 10 --runs 3 --no-cache --tag v2 --out "$ART/after"
python -m company.runner --team "$TEAM" --variant "$VARIANT" --agent both --custom examples/counterexamples.json --runs 3 --no-cache --tag v2 --out "$ART/after"
mkdir -p report
python tools/eval_traces.py "$DEV1/v1" --compare "$DEV2/v2" --baseline "$DEV1/baseline" --json > report/v1_v2_dev.json
python tools/eval_traces.py "$CUSTOM1/v1" --compare "$CUSTOM2/v2" --baseline "$CUSTOM1/baseline" --custom examples/counterexamples.json --json > report/v1_v2_custom.json
python tools/verify_release.py --base-ref "$BASE_REF" --v1 "$DEV1/v1" --v2 "$DEV2/v2" --baseline "$DEV1/baseline" --custom examples/counterexamples.json --custom-v1 "$CUSTOM1/v1" --custom-v2 "$CUSTOM2/v2" --json > report/verify.json
python tools/build_dashboard.py --out report/dashboard.html --baseline "$DEV1/baseline" --v0 "$DEV0/v0" --v1 "$DEV1/v1" --v2 "$DEV2/v2" --custom-json examples/counterexamples.json --custom-baseline "$CUSTOM1/baseline" --custom-v0 "$CUSTOM0/v0" --custom-v1 "$CUSTOM1/v1" --custom-v2 "$CUSTOM2/v2" --judge-json report/judge.json --verify-json report/verify.json --commits report/commits.json
```
В `before/` храните исходные серии П2 или повторные прогоны исходного коммита v1. Сохраните архивы без изменений. Сравните `baseline` до и после на обоих наборах.
Подготовьте `report/judge.json` и `report/commits.json` по заданию П3. Для оценки v2 проверьте применимость калибровки П2 и сохраните новый отчёт `judge_traces.py` отдельно.

## Правила изменений
Укажите здесь предметные инварианты своего варианта из П1 и П2.
1. Согласуйте список файлов для задачи (`p3-check`, `p3-v2`, `p3-dashboard` или `p3-check-report`) и общий полный хэш подготовительного коммита `BASE_REF`. Создайте рабочее дерево из корня Git. В полном форке перейдите в каталог проекта нового дерева; восстановите BASE_REF из записи. Прочитайте `docs/spec_v2.md` и составьте план с перечнем файлов и проверок по сохранённым трассам.
2. Для v2 сначала добавьте тест с `FakeLLM`, который выявляет заданный сбой на v1, и допустимый контрольный случай в `tests/test_v2_regressions.py`; для инструментов добавьте тесты в `tests/test_verify_release.py` или `tests/test_build_dashboard.py`.
3. Изменяйте только файлы, необходимые для согласованной задачи. Просмотрите `git diff "$BASE_REF"`.
4. Оставьте без изменений `tests/test_company.py`, `tests/test_team.py`, `tests/test_eval_traces.py`, `tests/test_judge_traces.py`, `tests/fakes.py`. Не добавляйте пропуски или пустые тесты.
5. Не меняйте сценарии и критерии П2. Не открывайте, не запускайте и не меняйте `--split eval` до П4.
6. Не публикуйте `.env`, ключи и закрытые данные. Согласуйте сетевые запуски и расход квоты.
7. После локальных тестов и ревью объедините ветки в кандидате. Перед слиянием в основную ветку выполните все четыре слоя `verify_release.py` с полным набором pytest, стандартным списком тестов, `--base-ref` и полными сериями dev/custom без пропусков. Передайте отчёт и дифф участнику команды на проверку.
