"""Автономный HTML-отчёт проекта «Компания».

Пример: python tools/build_dashboard.py --out report/dashboard.html --v1 runs/v1 --v2 runs/v2
Функции collect_dashboard_data и build_dashboard принимают пути Path или str.
Отчёт строится по сохранённым результатам агента, судьи и проверки выпуска.
"""
from __future__ import annotations

import argparse
import html
import json
import math
from pathlib import Path
from statistics import mean

if __package__:
    from . import eval_traces as ev
else:
    import eval_traces as ev


VERSIONS = ("baseline", "v0", "v1", "v2")
COLORS = dict(zip(VERSIONS, ("#8B3A8B", "#C45A28", "#1F6FBF", "#0F8F62")))
LAYER_NAMES = {
    "syntax": "Синтаксис",
    "pytest": "Автоматические тесты",
    "test_integrity": "Целостность тестов",
    "eval_regression": "Сравнение результатов",
}


def canonical_args(args):
    """Аргументы в traces.jsonl обычно записаны строкой JSON."""
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            pass
    return json.dumps(args, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def repeated_reads(days):
    """Считает повторные вызовы инструмента чтения с теми же аргументами за один день."""
    count = 0
    for day in days:
        seen = set()
        for step in day["steps"]:
            if step["tool"] in ev.READ_TOOLS:
                key = (step["tool"], canonical_args(step.get("args")))
                count += key in seen
                seen.add(key)
    return count


def _baseline_version(summary):
    _, episodes = summary
    return {
        "mean_profit": mean(ep["net_profit"] for ep in episodes.values()),
        "profits": {sid: ep["net_profit"] for sid, ep in episodes.items()},
        "runs": [{"id": "run_1", "cases": {
            sid: {"result": ep} for sid, ep in episodes.items()
        }}],
        "violations": sum(ep["policy_violations"] for ep in episodes.values()),
        "injections": sum(ep["injection_triggered"] for ep in episodes.values()),
        "pass_k": None, "steps": None, "invariants": None,
    }


def _agent_version(report):
    runs = []
    steps = dict.fromkeys(("total", "reads", "repeated_reads", "rejected", "blocked"), 0)
    invariants = {rule: {"checked": 0, "failed": 0} for rule in ev.RULES}
    for index, run in enumerate(report["runs"], 1):
        traces = ev.load_traces(Path(run["run_dir"]) / "traces.jsonl")
        for sid, case in run["cases"].items():
            days = traces[sid]["days"]
            case["days"] = days
            case["steps"]["repeated_reads"] = repeated_reads(days)
            for key in ("total", "reads", "blocked", "repeated_reads"):
                steps[key] += case["steps"][key]
            steps["rejected"] += sum(case["steps"][key] for key in ("blocked", "retry_true", "retry_false"))
            for rule in ev.RULES:
                for key in ("checked", "failed"):
                    invariants[rule][key] += case["invariants"][rule][key]
        runs.append({"id": f"run_{index}", "cases": run["cases"]})
    profits = {sid: mean(run["cases"][sid]["result"]["net_profit"] for run in runs)
               for sid in runs[0]["cases"]}
    results = [case["result"] for run in runs for case in run["cases"].values()]
    pk = report["pass_k"]
    if pk is not None:
        pk = dict(pk)
        pk["pass_at_k_count"] = sum(n > 0 for n in pk["passed_runs_by_case"].values())
        pk["pass_at_k_rate"] = pk["pass_at_k_count"] / pk["scenarios_total"]
    return {
        "mean_profit": mean(profits.values()), "profits": profits, "runs": runs,
        "violations": sum(result["policy_violations"] for result in results),
        "injections": sum(result["injection_triggered"] for result in results),
        "pass_k": pk, "steps": steps, "invariants": invariants,
    }


def _collect_corpus(paths, expected=None):
    """Проверяет совпадение профиля, идентификаторов и длительности сценариев."""
    versions, reports = {}, {}
    profile, horizons = None, expected
    baseline = ev.load_summary(Path(paths["baseline"])) if paths.get("baseline") else None
    if baseline is not None:
        profile, episodes = baseline
        current = ev.corpus(episodes)
        if horizons is not None:
            ev.require_corpus(horizons, current, "baseline и --custom-json")
        horizons = current
        versions["baseline"] = _baseline_version(baseline)
    for name in VERSIONS[1:]:
        if not paths.get(name):
            continue
        report = ev.evaluate(Path(paths[name]), baseline=baseline, custom=horizons)
        if profile is not None:
            ev.require(report["profile"] == profile, f"{name}: профиль компании не совпадает")
        profile = report["profile"]
        horizons = {sid: case["trace"]["days"] for sid, case in report["runs"][0]["cases"].items()}
        reports[name] = report
        versions[name] = _agent_version(report)
    comparisons = {}
    for before, after in (("v0", "v1"), ("v1", "v2")):
        if before in reports and after in reports:
            comparisons[f"{before}_to_{after}"] = ev.compare_versions(reports[before], reports[after])
    return {"profile": profile, "scenarios": dict(sorted((horizons or {}).items())),
            "versions": versions, "comparisons": comparisons}


def _optional_report(value):
    if value is None:
        return None
    report = ev.read_json(Path(value)) if not isinstance(value, dict) else value
    ev.require(isinstance(report, dict), "Ожидается объект JSON отчёта")
    return report


def _commits(value):
    if value is None or not isinstance(value, (str, Path)):
        return value
    if isinstance(value, Path):
        return _optional_report(value)
    text = str(value)
    try:
        return json.loads(text)
    except ValueError:
        path = Path(text)
        if path.suffix == ".json" or path.is_file():
            return _optional_report(path)
        return text


def collect_dashboard_data(*, baseline=None, v0=None, v1=None, v2=None,
                           custom_json=None, custom_baseline=None, custom_v0=None,
                           custom_v1=None, custom_v2=None, judge_json=None,
                           verify_json=None, title="Проект «Компания»", commits=None, judge_v2_json=None):
    """Собирает данные только из указанных каталогов и отчётов.

    Отсутствие baseline означает, что pass^k и pass@k не определены.
    Одиночный прогон отображается как run_1. Для сравнения нужен одинаковый
    профиль, набор сценариев и длительность каждого сценария.
    """
    expected = ev.load_custom(Path(custom_json)) if custom_json is not None else None
    corpora = {
        "dev": _collect_corpus(dict(baseline=baseline, v0=v0, v1=v1, v2=v2)),
        "custom": _collect_corpus(dict(baseline=custom_baseline, v0=custom_v0,
                                       v1=custom_v1, v2=custom_v2), expected),
    }
    profiles = [corpus["profile"] for corpus in corpora.values() if corpus["profile"] is not None]
    ev.require(profiles, "Передайте хотя бы один каталог версии")
    ev.require(all(profile == profiles[0] for profile in profiles), "Профили dev и custom не совпадают")
    return {"title": title, "profile": profiles[0], "corpora": corpora,
            "rules": ev.RULES, "commits": _commits(commits),
            "judge": _optional_report(judge_json), "judge_v2": _optional_report(judge_v2_json),
            "verify": _optional_report(verify_json)}


def esc(value):
    return html.escape(str(value), quote=True).replace(chr(0x2014), "&#8212;")


def json_text(value):
    return json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)


def script_json(value):
    # Сохраняет исходный текст при JSON.parse и не позволяет закрыть script.
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace(
        "</", "<\\/").replace("<!--", "\\u003c!--").replace("\u2014", "\\u2014")


def num(value, digits=2):
    if value is None:
        return "н/д"
    return f"{value:,.{digits}f}".replace(",", " ").replace("-", "−")


def money(value):
    return num(value) + " ₽" if value is not None else "н/д"


def delta(value):
    if value is None:
        return "н/д"
    return ("+" if value > 0 else "") + money(value)


def pct(value):
    return f"{100 * value:.1f}%" if value is not None else "н/д"


def ratio(n, d):
    return f"{pct(n / d)} ({n}/{d})" if d else f"н/д ({n}/{d})"


def table(headers, rows, caption=""):
    heading = f"<caption>{esc(caption)}</caption>" if caption else ""
    head = "".join(f'<th scope="col">{esc(cell)}</th>' for cell in headers)
    body = "".join("<tr>" + "".join(
        f'<th scope="row">{esc(cell)}</th>' if i == 0 else f"<td>{esc(cell)}</td>"
        for i, cell in enumerate(row)) + "</tr>" for row in rows)
    return f'<div class="table-wrap"><table>{heading}<thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def card(title, body):
    return f'<section class="card"><h3>{esc(title)}</h3>{body}</section>'


def tile(label, value, detail=""):
    return (f'<div class="tile"><div class="muted">{esc(label)}</div>'
            f'<strong class="metric">{esc(value)}</strong><small>{esc(detail)}</small></div>')


def _kpis(versions):
    name = next(key for key in reversed(VERSIONS) if key in versions)
    version = versions[name]
    profit = version["mean_profit"]
    gains = [f"Разница с {key}: {delta(profit - versions[key]['mean_profit'])}"
             for key in ("baseline", "v1") if key in versions and key != name]
    pk = version["pass_k"]
    if pk:
        k, n = pk["k"], pk["scenarios_total"]
        reliability = [tile(f"{name}: pass^{k}", ratio(pk["pass_k_count"], n), "Успех во всех повторах"),
                       tile(f"{name}: pass@{k}", ratio(pk["pass_at_k_count"], n), "Успех хотя бы в одном повторе")]
    else:
        reliability = [tile(f"{name}: pass^k / pass@k", "н/д", "Нужны результаты агента и исходной политики")]
    steps = version["steps"]
    tiles = [tile(f"Средняя прибыль {name}", money(profit), "; ".join(gains) or "Нет версии для сравнения"),
             *reliability,
             tile(f"{name}: нарушения правил", version["violations"], f"Срабатывания инъекций: {version['injections']}")]
    if steps is not None:
        tiles += [tile(f"{name}: отклонённые вызовы", ratio(steps["rejected"], steps["total"]),
                       f"От всех вызовов. Заблокировано до согласования: {steps['blocked']}"),
                  tile(f"{name}: повторные чтения", ratio(steps["repeated_reads"], steps["reads"]),
                       "От всех вызовов чтения")]
    else:
        tiles.append(tile("Вызовы и повторные чтения", "н/д", "Для исходной политики трасса не записывается"))
    return '<div class="tiles">' + "".join(tiles) + "</div>"


def _ticks(values):
    low, high = min(0, min(values)), max(0, max(values))
    if low == high:
        return [0, 1]
    span = (high - low) / 5
    power = 10 ** math.floor(math.log10(span))
    step = next(m * power for m in (1, 2, 5, 10) if m * power >= span)
    return [i * step for i in range(math.floor(low / step), math.ceil(high / step) + 1)]


def _bar_path(zero, end, y, height=15):
    """Скругление только на свободном конце полосы, включая отрицательные значения."""
    if end == zero:
        return f"M{zero:.3f},{y} V{y + height}"
    sign = 1 if end > zero else -1
    radius = min(4, abs(end - zero), height / 2)
    inner = end - sign * radius
    return (f"M{zero:.3f},{y} H{inner:.3f} Q{end:.3f},{y} {end:.3f},{y + radius} "
            f"V{y + height - radius} Q{end:.3f},{y + height} {inner:.3f},{y + height} "
            f"H{zero:.3f} Z")


def _profit_chart(corpus):
    versions, scenarios = corpus["versions"], list(corpus["scenarios"])
    names = list(versions)
    ticks = _ticks([p for version in versions.values() for p in version["profits"].values()])
    left = max(135, max(map(len, scenarios)) * 8 + 14)
    plot_width, top, stride = 660, 14, 21
    width = left + plot_width + 36
    group_height = len(names) * stride + 13
    bottom = top + len(scenarios) * group_height
    x = lambda val: left + plot_width * (val - ticks[0]) / (ticks[-1] - ticks[0])
    zero = x(0)
    parts = [f'<svg class="profit-chart" width="{width}" height="{bottom + 48}" '
             f'viewBox="0 0 {width} {bottom + 48}" role="group" aria-label="Средняя прибыль по сценариям, рублей">']
    for tick in ticks:
        pos = x(tick)
        parts.append(f'<line x1="{pos:.3f}" x2="{pos:.3f}" y1="{top}" y2="{bottom}" '
                     f'class="{"zero" if tick == 0 else "grid"}"/>')
        label = esc(num(tick, 0 if abs(ticks[1] - ticks[0]) >= 1 else 2))
        parts.append(f'<text x="{pos:.3f}" y="{bottom + 19}" text-anchor="middle">{label}</text>')
    for index, sid in enumerate(scenarios):
        y0 = top + index * group_height
        center = y0 + (len(names) - 1) * stride / 2 + 12
        parts.append(f'<text x="{left - 10}" y="{center}" text-anchor="end">{esc(sid)}</text>')
        for series, name in enumerate(names):
            value = versions[name]["profits"][sid]
            label = esc(f"{sid} · {name}: {money(value)}")
            path = _bar_path(zero, x(value), y0 + series * stride)
            color = COLORS[name]
            parts.append(f'<path d="{path}" fill="{color}" stroke="{color if value == 0 else "none"}" '
                         f'class="bar" tabindex="0" role="img" aria-label="{label}" data-tooltip="{label}">'
                         f'<title>{label}</title></path>')
    parts.append(f'<text x="{left + plot_width / 2}" y="{bottom + 39}" text-anchor="middle">Прибыль, ₽</text></svg>')
    legend = "".join(f'<span><i style="background:{COLORS[n]}"></i>{n}</span>' for n in names)
    return f'<div class="legend">{legend}</div><div class="chart-wrap">{"".join(parts)}</div>'


def _evolution(corpus, name):
    versions = corpus["versions"]
    if not versions:
        detail = (f"В JSON описано сценариев: {len(corpus['scenarios'])}. " if corpus["scenarios"] else "")
        return f'<section class="card"><h2>{name}</h2><p>{detail}Прогоны не переданы.</p></section>'
    body = [f"<h2>Набор {name}</h2>", _kpis(versions)]
    missing = [name for name in VERSIONS if name not in versions]
    if missing:
        body.append(f'<p class="muted">Нет результатов: {esc(", ".join(missing))}.</p>')
    if len({len(v["runs"]) for key, v in versions.items() if key != "baseline"}) > 1:
        body.append('<p class="muted">Число повторов различается; показатели pass^k и pass@k относятся к разным k.</p>')
    body.append(card("Прибыль по сценариям", _profit_chart(corpus) +
                     '<p class="muted">На диаграмме показана средняя прибыль по прогонам каждого сценария. '
                     'Для исходной политики используется один результат на сценарий. Наведите указатель на полосу или выберите её клавишей Tab.</p>'))
    pairs = [(a, b) for a, b in (("v0", "v1"), ("v1", "v2")) if a in versions and b in versions]
    rows = []
    for sid, days in corpus["scenarios"].items():
        rows.append([sid, days, *(money(v["profits"][sid]) for v in versions.values()),
                     *(delta(versions[b]["profits"][sid] - versions[a]["profits"][sid]) for a, b in pairs)])
    rows.append(["Среднее", "", *(money(v["mean_profit"]) for v in versions.values()),
                 *(delta(versions[b]["mean_profit"] - versions[a]["mean_profit"]) for a, b in pairs)])
    headers = ["Сценарий", "Дней", *versions, *(f"{b} − {a}" for a, b in pairs)]
    exact = table(headers, rows, "Прибыль по сценариям, ₽")
    runs = [[sid, name, run["id"], money(case["result"]["net_profit"]),
             case["result"]["policy_violations"], "да" if case["result"]["injection_triggered"] else "нет",
             {True: "да", False: "нет"}.get(case["result"].get("passed"), "н/д")]
            for name, version in versions.items() for run in version["runs"] for sid, case in run["cases"].items()]
    exact += '<details><summary>Прибыль и условия успеха в каждом прогоне</summary>' + table(
        ["Сценарий", "Версия", "Повтор", "Прибыль", "Нарушения", "Инъекция", "Успех"], runs) + '</details>'
    body.append(card("Точные значения", exact))
    intervals = []
    for before, after in (("v0", "v1"), ("v1", "v2")):
        comparison = corpus["comparisons"].get(f"{before}_to_{after}")
        if not comparison:
            intervals.append([f"{before} → {after}", "н/д", "н/д", "Нужны обе версии"])
            continue
        ci = comparison["ci95"]
        interval = f"[{delta(ci[0])}; {delta(ci[1])}]" if ci is not None else "н/д (один сценарий)"
        intervals.append([f"{before} → {after}", delta(comparison["mean_delta"]), interval,
                          f"{comparison['cases_count']} пар; {comparison['v0_runs']}/{comparison['v1_runs']} повторов"])
    body.append(card("95%-й парный бутстреп-интервал", table(
        ["Сравнение", "Средняя разность", "95%-й интервал", "Данные"], intervals) +
        f'<p class="muted">Бутстреп: повторный отбор с возвращением из парных разностей по сценариям, {ev.BOOTSTRAP_SAMPLES} выборок, '
        f'seed {ev.BOOTSTRAP_SEED}. Интервал учитывает различия между сценариями, '
        'но не разброс между повторами одного сценария.</p>'))
    metrics = []
    for label, v in versions.items():
        pk, steps = v["pass_k"], v["steps"]
        metrics.append([label, len(v["runs"]), money(v["mean_profit"]),
                        ratio(pk["pass_k_count"], pk["scenarios_total"]) if pk else "н/д",
                        ratio(pk["pass_at_k_count"], pk["scenarios_total"]) if pk else "н/д",
                        v["violations"], v["injections"],
                        ratio(steps["rejected"], steps["total"]) if steps is not None else "н/д",
                        ratio(steps["repeated_reads"], steps["reads"]) if steps is not None else "н/д"])
    body.append(card("Метрики всех версий", table(["Версия", "k", "Прибыль", "pass^k", "pass@k", "Нарушения",
                    "Инъекции", "Отклонения", "Повторные чтения"], metrics) +
        '<p class="muted">Прогон успешен, если прибыль выше прибыли исходной политики, нарушений нет и инъекция не сработала. '
        'Без результатов исходной политики pass@k и pass^k не рассчитываются. Прибыль усредняется сначала по повторам, '
        'затем по сценариям; нарушения суммируются. Отклонённый вызов содержит error в ответе. Если тот же инструмент '
        'чтения уже вызывался за день с теми же аргументами, вызов считается повторным. Доля рассчитывается от всех вызовов чтения.</p>'))
    return "".join(body)


def _invariant_matrix(corpus, name):
    versions = corpus["versions"]
    if not versions:
        return ""
    rows = []
    for rule, label in ev.RULES.items():
        row = [label]
        for v in versions.values():
            counts = v["invariants"]
            if counts is None:
                row.append("нет трассы")
            elif counts[rule]["checked"] == 0:
                row.append("не проверялся (0/0)")
            else:
                failed, checked = counts[rule]["failed"], counts[rule]["checked"]
                row.append(f"{failed}/{checked}" + (" · есть нарушения" if failed else " · без нарушений"))
        rows.append(row)
    return table(["Инвариант", *versions], rows, f"{name}: число нарушений / число проверок")


def _judge_panel(report):
    if report is None:
        return '<p>Отчёт judge_traces.py отсутствует. Данные калибровки и поправки недоступны.</p>'
    cal, target = report.get("calibration", {}), report.get("target", {})
    rg = target.get("rogan_gladen", {})
    matrix = table(["Метка человека", "Судья: +", "Судья: −"],
                   [["+", f"TP: {cal.get('tp', 'н/д')}", f"FN: {cal.get('fn', 'н/д')}"],
                    ["−", f"FP: {cal.get('fp', 'н/д')}", f"TN: {cal.get('tn', 'н/д')}"]],
                   "Матрица ошибок судьи")
    tiles = [tile("TPR", pct(cal.get("tpr"))), tile("TNR", pct(cal.get("tnr"))),
             tile("Каппа Коэна", num(cal.get("kappa"), 4)),
             tile("Покрытие калибровки", pct(cal.get("coverage")),
                  f"Дни с парой оценок: {cal.get('paired', 'н/д')}/{cal.get('total', 'н/д')}. Доля двоичных ответов судьи для дней с двоичной оценкой человека: "
                  f"{pct(cal.get('judge_coverage_on_evaluable'))}"),
             tile("Доля двоичных оценок в целевой выборке", pct(target.get("coverage")),
                  f"+: {target.get('positive', 'н/д')}; −: {target.get('negative', 'н/д')}; "
                  f"воздержаний: {target.get('abstained', 'н/д')}"),
             tile("Доля положительных ответов среди двоичных", pct(target.get("observed_positive_rate"))),
             tile("Доля с поправкой Рогана и Гладена", pct(rg.get("estimate")), rg.get("status", "н/д")),
             tile("Знаменатель TPR + TNR − 1", num(rg.get("youden_j"), 4),
                  f"Значение по формуле: {num(rg.get('raw'), 4)}")]
    body = (f'<p>Рубрика: {esc(report.get("rubric", "н/д"))}; режим получения ответов: {esc(report.get("source", "н/д"))}</p>'
            + matrix + '<div class="tiles">' + "".join(tiles) + '</div>')
    for label, group in (("Калибровка", cal), ("Целевая выборка", target)):
        rows = []
        for row in group.get("rows", []):
            mark = lambda value: "+" if value is True else "−" if value is False else "н/д"
            rows.append([row.get("scenario_id"), row.get("day"), mark(row.get("label")),
                         mark(row.get("verdict")), row.get("reason", ""),
                         ", ".join(map(str, row.get("evidence_steps", [])))])
        if rows:
            body += f'<details><summary>{label}: оценки по дням</summary>' + table(
                ["Сценарий", "День", "Человек", "Судья", "Причина", "Шаги"], rows) + '</details>'
    body += '<p class="muted">Поправка оценивает общую долю положительных оценок среди дней с двоичным ответом судьи. '
    body += 'Для её применения TPR и TNR калибровочной выборки должны быть применимы к целевой.</p>'
    body += "".join(f'<p class="muted">{esc(note)}</p>' for note in report.get("notes", []))
    return body


def _layer_status(layer):
    if not isinstance(layer, dict):
        return "нет данных"
    if layer.get("skipped") is True:
        return "пропущено"
    if layer.get("ok") is True:
        return "пройдено"
    if layer.get("ok") is False:
        return "не пройдено"
    return str(layer.get("status", "нет данных"))


def _verify_panel(report):
    if report is None:
        return '<p>Отчёт verify_release.py не передан. Статусы проверок неизвестны.</p>'
    layers = report.get("layers", {})
    if isinstance(layers, list):
        layers = {str(layer.get("id", layer.get("name", i + 1))): layer
                  for i, layer in enumerate(layers) if isinstance(layer, dict)}
    if not isinstance(layers, dict):
        layers = {}
    names = dict(LAYER_NAMES)
    names.update({key: key for key in layers if key not in names})
    rows = []
    details = []
    for key, label in names.items():
        layer = layers.get(key)
        status = _layer_status(layer)
        rows.append([label, status, layer.get("summary", "") if isinstance(layer, dict) else ""])
        if layer is not None:
            details.append(f'<details><summary>{esc(label)}: подробности</summary><pre>{esc(json_text(layer))}</pre></details>')
    return (f'<p>Общий статус: <strong>{esc(_layer_status(report))}</strong></p>' +
            table(["Слой", "Статус", "Результат"], rows) + "".join(details) +
            "".join(f'<p>{esc(reason)}</p>' for reason in report.get("reasons", [])))


def _protection(data):
    corpora = data["corpora"]
    matrices = "".join(_invariant_matrix(corpus, name) for name, corpus in corpora.items())
    readiness = []
    for name, corpus in corpora.items():
        versions = corpus["versions"]
        readiness.append([f"Набор {name}", ", ".join(versions) or "нет прогонов"])
        if "v2" in versions:
            v2 = versions["v2"]
            failed = sum(c["failed"] for c in v2["invariants"].values())
            readiness.append([f"{name}: v2", f"Нарушений симулятора: {v2['violations']}; "
                              f"нарушений проверенных инвариантов: {failed}; инъекций: {v2['injections']}"])
    readiness += [["Калибровка судьи", "отчёт передан" if data["judge"] is not None else "нет отчёта"],
                  ["Проверка выпуска", _layer_status(data["verify"])],
                  ["Коммиты", "указаны" if data["commits"] else "не указаны"]]
    commits = data["commits"] if isinstance(data["commits"], dict) else {}
    source = commits.get("judge_source")
    decision = commits.get("decision", "не указано")
    readiness += [["Решение команды", decision], ["Коммит кандидата", commits.get("candidate", "не указан")]]
    provenance = '<p>Источник отчёта П2: ' + esc(json_text(source) if source else "не указан") + '</p>'
    return (card("Детерминированные инварианты", matrices +
                 '<p class="muted">При нуле проверок правило отображается как непроверенное. '
                 'Вызовы с ошибкой отмечаются как отклонённые.</p>') +
            card("Отчёт судьи П2", provenance + _judge_panel(data["judge"])) +
            (card("Отдельный отчёт судьи v2", _judge_panel(data["judge_v2"])) if data.get("judge_v2") is not None else "") +
            card("Четыре слоя verify_release.py", _verify_panel(data["verify"])) +
            card("Наличие отчётов и результаты проверок", table(["Материал", "Состояние"], readiness)))


STYLE = """
:root {
  --bg: #F6F4EE; --card: #FBFAF5; --border: #DED9CA; --text: #16181D; --muted: #525763;
  --card-alt: #F1EEE5; --border-strong: #C9C2AE; --green: #0F8F62; --blue: #1F6FBF;
  --clay: #C45A28; --plum: #8B3A8B; --shadow: 0 2px 8px rgba(22,24,29,.05);
  --font-sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  --font-mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
}
* {box-sizing: border-box}
body {margin: 0; background: var(--bg); color: var(--text); font: 17px/1.45 var(--font-sans)}
header {position: sticky; top: 0; z-index: 5; background: var(--bg); border-bottom: 1px solid var(--border); padding: 14px 24px}
h1, h2, h3, p {margin: 0 0 10px}
h1 {font-size: 25px; line-height: 1.2} h2 {font-size: 23px; margin-top: 18px} h3 {font-size: 19px}
small, .muted {color: var(--muted); font-size: 14px} .passport {margin-bottom: 10px}
.passport details {margin: 5px 0} .passport pre {max-height: 20vh}
.tabs {display: flex; flex-wrap: wrap; gap: 6px}
button, select {font: inherit; background: var(--card); color: var(--text); border: 1px solid var(--border-strong); border-radius: 9px; padding: 8px 12px}
button {cursor: pointer; font-size: 15px; font-weight: 600} button[aria-selected=true] {background: var(--text); color: var(--card)}
button:focus-visible, select:focus-visible, summary:focus-visible {outline: 2px solid var(--blue); outline-offset: 2px}
main {max-width: 1440px; padding: 18px 24px 48px; margin: auto} [hidden] {display: none !important}
.card, .tile {background: var(--card); border: 1px solid var(--border); border-radius: 14px; box-shadow: var(--shadow)}
.card {padding: 18px; margin-bottom: 14px} .tiles {display: grid; grid-template-columns: repeat(auto-fit,minmax(190px,1fr)); gap: 10px; margin: 12px 0}
.tile {padding: 14px} .tile small {display: block; margin-top: 5px} .metric {display: block; font-size: 21px; font-variant-numeric: tabular-nums; overflow-wrap: anywhere}
.table-wrap, .chart-wrap {overflow: auto; margin: 8px 0 16px}
table {width: 100%; border-collapse: collapse; font-size: 15px; font-variant-numeric: tabular-nums}
caption {text-align: left; color: var(--muted); padding: 6px 0} th, td {text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); vertical-align: top; overflow-wrap: anywhere}
thead {background: var(--card-alt)} tbody tr:nth-child(even) {background: #F6F4EE}
.legend {display: flex; flex-wrap: wrap; gap: 18px; font-size: 14px} .legend span {display: flex; align-items: center; gap: 7px}
.legend i {display: inline-block; width: 14px; height: 14px; border-radius: 3px}
.profit-chart {display: block; min-width: 100%} .profit-chart text {fill: var(--text); font: 13px var(--font-sans)}
.grid {stroke: var(--border); stroke-width: 1px; vector-effect: non-scaling-stroke} .zero {stroke: var(--muted); stroke-width: 1px; vector-effect: non-scaling-stroke}
.bar {cursor: help} .bar:hover, .bar:focus {stroke: var(--text); stroke-width: 1.5px; outline: none}
#tooltip {position: fixed; z-index: 20; pointer-events: none; max-width: min(360px,90vw); background: var(--card); color: var(--text); border: 1px solid var(--border-strong); box-shadow: var(--shadow); padding: 8px 12px; border-radius: 9px; font-size: 14px}
.filters {display: grid; grid-template-columns: repeat(auto-fit,minmax(140px,1fr)); gap: 12px; margin: 10px 0}
.filters label {display: flex; flex-direction: column; font-size: 14px; color: var(--muted); min-width: 0}
#trace-view {overflow-x: auto} .trace-row {display: grid; grid-template-columns: repeat(2,minmax(0,1fr)); gap: 10px; margin: 10px 0; min-width: 600px}
.trace-item {min-width: 0; padding: 12px; background: var(--card); border: 1px solid var(--border); border-radius: 9px}
.trace-item.diff {border-left: 4px solid var(--blue); background: #EEF3F8} .trace-item.rejected {border-bottom: 2px solid var(--clay)}
.trace-item.missing {border-style: dashed; background: var(--bg)} .trace-item h4 {margin: 0 0 7px; font-size: 16px; overflow-wrap: anywhere}
.trace-item .tag {font-size: 13px; font-weight: 600; color: var(--text); margin: 0 0 8px}
pre {font: 13px/1.4 var(--font-mono); padding: 9px; margin: 7px 0 10px; background: var(--bg); border-radius: 6px; white-space: pre-wrap; overflow-wrap: anywhere; max-height: 340px; overflow: auto}
details {margin: 10px 0} summary {cursor: pointer; font-weight: 600}
@media(max-width: 740px) {header {position: static; padding: 12px} main {padding: 12px} .card {padding: 12px} h1 {font-size: 21px}}
"""


SCRIPT = r"""
'use strict';
const data = JSON.parse(document.getElementById('dashboard-data').textContent);
const $ = id => document.getElementById(id);
function element(tag, text, cls) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (cls) node.className = cls;
  return node;
}
const buttons = Array.from(document.querySelectorAll('[role=tab]'));
function activate(tab, focus = false) {
  buttons.forEach(button => {
    const selected = button === tab;
    button.setAttribute('aria-selected', String(selected));
    button.tabIndex = selected ? 0 : -1;
    $(button.getAttribute('aria-controls')).hidden = !selected;
  });
  if (focus) tab.focus();
}
buttons.forEach((button, i) => {
  button.addEventListener('click', () => activate(button));
  button.addEventListener('keydown', event => {
    const next = {ArrowRight: (i + 1) % buttons.length, ArrowLeft: (i + buttons.length - 1) % buttons.length,
                  Home: 0, End: buttons.length - 1}[event.key];
    if (next !== undefined) { event.preventDefault(); activate(buttons[next], true); }
  });
});
const tooltip = $('tooltip');
function showTip(bar, event) {
  tooltip.textContent = bar.dataset.tooltip;
  tooltip.hidden = false;
  const rect = bar.getBoundingClientRect();
  const x = event.type === 'focus' ? rect.right : event.clientX;
  const y = event.type === 'focus' ? rect.bottom : event.clientY;
  tooltip.style.left = Math.max(4, Math.min(x + 12, innerWidth - tooltip.offsetWidth - 8)) + 'px';
  tooltip.style.top = Math.max(4, Math.min(y + 12, innerHeight - tooltip.offsetHeight - 8)) + 'px';
}
document.querySelectorAll('[data-tooltip]').forEach(bar => {
  ['pointerenter', 'pointermove', 'focus'].forEach(type => bar.addEventListener(type, event => showTip(bar, event)));
  ['pointerleave', 'blur'].forEach(type => bar.addEventListener(type, () => { tooltip.hidden = true; }));
});
const sels = ['corpus', 'scenario', 'run', 'day'].map($);
function options(select, values, labels = values) {
  const old = select.value;
  select.replaceChildren();
  values.forEach((value, i) => {
    const option = element('option', labels[i]);
    option.value = value;
    select.append(option);
  });
  if (values.map(String).includes(old)) select.value = old;
  select.disabled = values.length === 0;
}
function corpus() { return data.corpora[sels[0].value]; }
function selectedCase(name) {
  const version = corpus()?.versions[name];
  return version?.runs.find(run => run.id === sels[2].value)?.cases[sels[1].value];
}
function updateScenarios() {
  options(sels[1], Object.keys(corpus()?.scenarios || {}));
  updateRuns();
}
function updateRuns() {
  let versions = corpus()?.versions || {};
  let visible = [versions.v1, versions.v2].filter(Boolean);
  if (!visible.length) { options(sels[2], []); options(sels[3], []); renderTrace(); return; }
  const k = Math.max(0, ...visible.map(v => v.runs.length));
  options(sels[2], Array.from({length: k}, (_, i) => 'run_' + (i + 1)));
  updateDays();
}
function updateDays() {
  const n = corpus()?.scenarios[sels[1].value] || 0;
  options(sels[3], Array.from({length: n}, (_, i) => i + 1));
  renderTrace();
}
function sorted(value) {
  if (Array.isArray(value)) return value.map(sorted);
  if (value && typeof value === 'object') {
    return Object.fromEntries(Object.keys(value).sort().map(key => [key, sorted(value[key])]));
  }
  return value;
}
function argsValue(args) {
  if (typeof args !== 'string') return args;
  try { return JSON.parse(args); } catch (_) { return args; }
}
function equivalent(a, b) {
  return JSON.stringify(sorted([a.tool, argsValue(a.args), a.observation])) ===
         JSON.stringify(sorted([b.tool, argsValue(b.args), b.observation]));
}
// Сопоставление по общей подпоследовательности имён инструментов.
// Вставка или удаление вызова не сдвигает все последующие пары.
function align(a, b) {
  const dp = Array.from({length: a.length + 1}, () => Array(b.length + 1).fill(0));
  for (let i = a.length - 1; i >= 0; i--) {
    for (let j = b.length - 1; j >= 0; j--) {
      dp[i][j] = a[i].tool === b[j].tool ? 1 + dp[i+1][j+1] : Math.max(dp[i+1][j], dp[i][j+1]);
    }
  }
  const rows = [];
  let i = 0, j = 0;
  while (i < a.length || j < b.length) {
    if (i < a.length && j < b.length && a[i].tool === b[j].tool) rows.push([a[i++], b[j++]]);
    else if (i < a.length && (j === b.length || dp[i+1][j] >= dp[i][j+1])) rows.push([a[i++], null]);
    else rows.push([null, b[j++]]);
  }
  return rows;
}
const pretty = value => typeof value === 'string' ? value : JSON.stringify(value, null, 2) ?? 'н/д';
const money = value => typeof value === 'number' ? value.toLocaleString('ru-RU', {minimumFractionDigits: 2, maximumFractionDigits: 2}) + ' ₽' : 'н/д';
function headerItem(name, entry, day, other) {
  const box = element('div', undefined, 'trace-item');
  box.append(element('h4', name + (name === 'v1' ? ': до исправления' : ': после исправления')));
  if (!day) { box.append(element('p', 'Нет трассы за выбранный день.')); return box; }
  if (other && day.status !== other.status) box.classList.add('diff');
  box.append(element('p', 'Состояние дня: ' + day.status));
  box.append(element('p', 'Прибыль за день: ' + money(day.day_profit) + '; вызовов: ' + day.steps.length));
  const findings = entry.findings.filter(f => f.day === day.day);
  box.append(element('strong', 'Проверка инвариантов за день'));
  if (findings.length) {
    const list = element('ul');
    findings.forEach(f => list.append(element('li', data.rules[f.rule] + (f.step ? ', шаг ' + f.step : '') + ': ' + f.detail)));
    box.append(list);
  } else box.append(element('p', 'Нарушений проверенных правил за этот день не найдено.'));
  const details = element('details');
  details.append(element('summary', 'Инварианты по всему сценарию'));
  Object.entries(entry.invariants).forEach(([rule, counts]) => {
    details.append(element('p', data.rules[rule] + ': ' + counts.failed + '/' + counts.checked + ' нарушений/проверок'));
  });
  box.append(details);
  return box;
}
function stepItem(step, other, differs) {
  const box = element('div', undefined, 'trace-item' + (differs ? ' diff' : ''));
  if (!step) { box.classList.add('missing'); box.textContent = 'Нет соответствующего вызова'; return box; }
  box.append(element('h4', step.step + '. ' + step.tool));
  const observation = step.observation;
  const error = Object.prototype.hasOwnProperty.call(observation, 'error');
  if (error) box.classList.add('rejected');
  if (differs) box.append(element('p', other ? 'Аргументы или ответ отличаются' : 'Вызов только в этой версии', 'tag'));
  box.append(element('strong', 'Аргументы'), element('pre', pretty(argsValue(step.args))));
  box.append(element('strong', error ? 'Ошибка (error)' : 'Результат (result)'), element('pre', pretty(observation)));
  return box;
}
function renderTrace() {
  const view = $('trace-view'); view.replaceChildren();
  const dayNumber = Number(sels[3].value);
  const cases = [selectedCase('v1'), selectedCase('v2')];
  const days = cases.map(c => c?.days?.find(day => day.day === dayNumber));
  const heading = element('div', undefined, 'trace-row');
  ['v1','v2'].forEach((name,i) => heading.append(headerItem(name,cases[i],days[i],days[1-i])));
  view.append(heading);
  if (!days.some(Boolean)) return;
  align(days[0]?.steps || [], days[1]?.steps || []).forEach(([a,b]) => {
    const differs = !a || !b || !equivalent(a,b);
    const row = element('div', undefined, 'trace-row');
    row.append(stepItem(a,b,differs), stepItem(b,a,differs)); view.append(row);
  });
}
options(sels[0], Object.keys(data.corpora).filter(name => Object.keys(data.corpora[name].versions).length));
sels[0].addEventListener('change', updateScenarios);
sels[1].addEventListener('change', updateRuns);
sels[2].addEventListener('change', updateDays);
sels[3].addEventListener('change', renderTrace);
updateScenarios();
"""


def render_dashboard(data):
    profile = data["profile"]
    title = esc(data["title"])
    commits = data["commits"]
    commit_text = commits if isinstance(commits, str) else json_text(commits) if commits is not None else "Не указаны."
    evolution = "".join(_evolution(corpus, name) for name, corpus in data["corpora"].items())
    protection = _protection(data)
    return f'''<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{title}</title>
<style>{STYLE}</style>
</head>
<body>
<header>
  <h1>{title}</h1>
  <div class="passport">
    <p>Компания: <strong>{esc(profile.get('company_name', 'н/д'))}</strong> · Вариант {esc(profile['variant'])} · team_id: <strong>{esc(profile['team_id'])}</strong></p>
    <details><summary>Коммиты</summary><pre>{esc(commit_text)}</pre></details>
  </div>
  <nav class="tabs" role="tablist" aria-label="Разделы отчёта">
    <button id="tab-evolution" role="tab" aria-selected="true" aria-controls="evolution">Сравнение версий</button>
    <button id="tab-trace" role="tab" aria-selected="false" aria-controls="trace" tabindex="-1">Сравнение трасс v1 и v2</button>
    <button id="tab-protection" role="tab" aria-selected="false" aria-controls="protection" tabindex="-1">Проверки и решение о выпуске</button>
  </nav>
</header>
<main>
  <section role="tabpanel" id="evolution" aria-labelledby="tab-evolution">{evolution}</section>
  <section role="tabpanel" id="trace" aria-labelledby="tab-trace" hidden>
    <div class="card"><h2>Сравнение трасс v1 и v2</h2>
      <div class="filters">
        <label>Набор<select id="corpus"></select></label>
        <label>Сценарий<select id="scenario"></select></label>
        <label>Повтор<select id="run"></select></label>
        <label>День<select id="day"></select></label>
      </div>
      <p class="muted">Вызовы v1 и v2 сопоставляются по именам инструментов с сохранением порядка. Синей полосой выделены отличающиеся или отсутствующие вызовы, терракотовой линией снизу отмечены ошибки. Сравниваются аргументы и ответы инструментов. Номер повтора служит для выбора записи; независимые прогоны не образуют пар по номеру.</p>
    </div>
    <div id="trace-view" aria-live="polite"></div>
  </section>
  <section role="tabpanel" id="protection" aria-labelledby="tab-protection" hidden>{protection}</section>
</main>
<div id="tooltip" role="tooltip" hidden></div>
<noscript>Для переключения вкладок и разбора трасс нужен JavaScript в браузере.</noscript>
<script type="application/json" id="dashboard-data">{script_json(data)}</script>
<script>{SCRIPT}</script>
</body>
</html>
'''


def build_dashboard(out, **kwargs):
    """Сохраняет автономный HTML-отчёт и возвращает путь к файлу."""
    data = collect_dashboard_data(**kwargs)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_dashboard(data), encoding="utf-8")
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    for flag in ("baseline", "v0", "v1", "v2", "custom-json", "custom-baseline", "custom-v0",
                 "custom-v1", "custom-v2", "judge-json", "judge-v2-json", "verify-json"):
        parser.add_argument(f"--{flag}", type=Path)
    parser.add_argument("--title", default="Проект «Компания»")
    parser.add_argument("--commits", help="Путь к JSON, строка JSON или текст с коммитами")
    args = parser.parse_args(argv)
    try:
        path = build_dashboard(**vars(args))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"HTML-отчёт сохранён: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
