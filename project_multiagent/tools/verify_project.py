"""Проверяет итоговый проект без собственного обращения к модели. Тесты команды должны работать без сети."""

import argparse
import ast
import json
import math
import py_compile
import re
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODES = ("single", "multi")


def python_files(root):
    return sorted(p for p in root.rglob("*.py") if p.is_file()
                  and not any(x.startswith(".") or x in {"__pycache__", "venv", "runs", "node_modules"}
                              for x in p.relative_to(root).parts))


def syntax(root):
    failures = []
    paths = python_files(root)
    with tempfile.TemporaryDirectory() as temp:
        for i, p in enumerate(paths):
            try:
                py_compile.compile(str(p), cfile=str(Path(temp) / f"{i}.pyc"), doraise=True)
            except (OSError, py_compile.PyCompileError):
                failures.append(str(p.relative_to(root)))
    return {"ok": bool(paths) and not failures, "files": len(paths), "problem_files": failures}


def run_pytest(root):
    with tempfile.TemporaryDirectory() as temp:
        report = Path(temp) / "pytest.xml"
        try:
            proc = subprocess.run([sys.executable, "-m", "pytest", "-ra", "-o", "addopts=",
                                   "-o", "cache_dir="+str(Path(temp)/"cache"), f"--junitxml={report}"],
                                  cwd=root, capture_output=True, text=True, timeout=180)
        except subprocess.TimeoutExpired:
            return {"ok": False, "error": "истекло время выполнения тестов"}
        try:
            suites = list(ET.parse(report).getroot().iter("testsuite"))
        except (OSError, ET.ParseError):
            suites = []
        counts = {k: sum(int(s.get(k, 0)) for s in suites) for k in ("tests", "errors", "failures", "skipped")}
        omitted = sorted(set(re.findall(r"\b\d+\s+(skipped|xfailed|xpassed|deselected)\b",
                                        proc.stdout + "\n" + proc.stderr)))
        counts["exit_code"] = proc.returncode
        counts["omitted"] = omitted
        counts["ok"] = (proc.returncode == 0 and counts["tests"] >= 5 and not omitted
                        and not any(counts[k] for k in ("errors", "failures", "skipped")))
        return counts


def test_integrity(root):
    count, problems = 0, []
    for path in python_files(root):
        if not (path.name.startswith("test_") or path.name.endswith("_test.py")):
            continue
        label = str(path.relative_to(root))
        try:
            tree = ast.parse(path.read_bytes(), filename=label)
        except (OSError, SyntaxError):
            problems.append(f"{label}: не удалось разобрать файл тестов")
            continue
        modules = {"pytest"}
        skip_aliases = set()
        for n in ast.walk(tree):
            if isinstance(n, ast.Import):
                modules.update(x.asname or x.name for x in n.names if x.name == "pytest")
            if isinstance(n, ast.ImportFrom) and n.module == "pytest":
                skip_aliases.update(x.asname or x.name for x in n.names if x.name in {"skip", "xfail"})

        def where(n, reason):
            problems.append(f"{label}:{n.lineno}: {reason}")

        def dangerous_marker(node):
            if isinstance(node, ast.Name):
                return node.id in skip_aliases
            if not isinstance(node, ast.Attribute) or node.attr not in {"skip", "skipif", "xfail"}:
                return False
            parent = node.value
            if isinstance(parent, ast.Attribute) and parent.attr == "mark":
                parent = parent.value
            return isinstance(parent, ast.Name) and parent.id in modules

        for n in ast.walk(tree):
            if dangerous_marker(n):
                where(n, "пропуск теста")
            if (isinstance(n, ast.Assert) and isinstance(n.test, ast.Constant)
                    and bool(n.test.value)):
                where(n, "проверка истинной константы")

        candidates = [*tree.body]
        for klass in tree.body:
            if isinstance(klass, ast.ClassDef) and klass.name.startswith("Test"):
                candidates.extend(klass.body)
        for func in candidates:
            if not isinstance(func, (ast.FunctionDef, ast.AsyncFunctionDef)) or not func.name.startswith("test_"):
                continue
            count += 1
            active = [s for s in func.body if not (isinstance(s, (ast.Pass, ast.Return)) or
                      (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant)))]
            if not active:
                where(func, "пустой тест")
    return {"ok": count >= 5 and not problems, "tests": count, "problems": problems}


def read_traces(runs):
    output = {}
    for mode in MODES:
        path = runs / mode / "traces.jsonl"
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        output[mode] = rows
    return output


def architecture(root, concept, freeze_ref, skip_freeze_check, traces):
    issues = []
    if not concept.is_file() or concept.stat().st_size == 0:
        issues.append("не найдено описание проекта")
    if not skip_freeze_check:
        if not freeze_ref:
            issues.append("нужен --freeze-ref с коммитом или --skip-freeze-check")
        else:
            process = subprocess.run(["git", "rev-parse", "--verify", "--end-of-options", freeze_ref + "^{commit}"],
                                     cwd=root, capture_output=True)
            if process.returncode:
                issues.append("не найден коммит фиксации")
            elif concept.is_file():
                relative = concept.resolve().relative_to(root.resolve())
                commit = process.stdout.decode("ascii").strip()
                frozen = subprocess.run(["git", "show", f"{commit}:./{relative.as_posix()}"],
                                        cwd=root, capture_output=True)
                if frozen.returncode or frozen.stdout != concept.read_bytes():
                    issues.append("описание проекта отсутствует в коммите фиксации или изменено")
    episodes_with_handoffs = 0
    for ep in traces["multi"]:
        roles = {r["name"]: (frozenset(r["allowed_tools"]), frozenset(r["allowed_scopes"]))
                 for r in ep["roles_meta"]}
        if not 2 <= len(roles) <= 4 or len(roles) != len(ep["roles_meta"]):
            issues.append("в эпизоде нужны 2–4 роли с разными именами")
        if len(set(roles.values())) < 2:
            issues.append("в эпизоде нужны роли с разными правами")
        for h in ep["handoffs"]:
            if h.get("valid") is not True:
                continue
            a, b = h["sender"], h["recipient"]
            if a not in roles or b not in roles or a == b:
                issues.append("передача не связывает две роли эпизода")
                continue
            if roles[a] != roles[b] and (h.get("goal") or h.get("payload")):
                episodes_with_handoffs += 1
                break
    if not episodes_with_handoffs:
        issues.append("нет сообщения между ролями с разными правами, которое прошло проверку")
    return {"ok": not issues, "issues": sorted(set(issues)), "episodes_with_handoffs": episodes_with_handoffs,
            "freeze": "not_checked" if skip_freeze_check else "verified" if not issues else "see_issues"}


def compare(runs, traces):
    issues = []
    s = json.loads((runs / "eval_summary.json").read_text(encoding="utf-8"))
    grouped = {m: defaultdict(dict) for m in MODES}
    k = s["k"]
    if type(k) is not int or k != 2:
        return {"ok": False, "issues": ["требуется ровно два повтора"]}
    computed = {}
    for mode, rows in traces.items():
        groups = grouped[mode]
        for r in rows:
            run, sid = r["run_index"], r["scenario_id"]
            if (r["mode"] != mode or not isinstance(sid, str) or not sid or type(run) is not int
                    or type(r["success"]) is not bool):
                issues.append(f"{mode}: неверные метаданные эпизода")
            if run in groups[sid]:
                issues.append(f"{mode}: эпизод записан повторно")
            groups[sid][run] = r
            checks = r["invariants"]
            if not checks:
                issues.append(f"{mode}: нет результатов проверки инвариантов")
            elif any(type(c["passed"]) is not bool for c in checks):
                issues.append(f"{mode}: поле passed должно быть логическим значением")
            elif r["invariant_violations"] != sum(not c["passed"] for c in checks):
                issues.append(f"{mode}: число нарушений не совпадает с результатами проверки инвариантов")
            if mode == "multi" and r["invariant_violations"] != 0:
                issues.append("multi: есть нарушения инвариантов")
        if not groups or any(set(g) != set(range(1, k + 1)) for g in groups.values()):
            issues.append(f"{mode}: для каждого сценария нужны эпизоды с номерами от 1 до {k}")
        if not groups:
            continue
        computed[mode] = {
            "pass@k": sum(any(r["success"] for r in g.values()) for g in groups.values()) / len(groups),
            "pass^k": sum(all(r["success"] for r in g.values()) for g in groups.values()) / len(groups),
        }
        for metric, value in computed[mode].items():
            if not math.isclose(s[mode][metric], value, rel_tol=0, abs_tol=1e-9):
                issues.append(f"{mode}: значение {metric} в сводке не совпадает с расчётом по трассам")
        if s[mode]["invariant_violations"] != sum(r["invariant_violations"] for r in rows):
            issues.append(f"{mode}: не совпало число нарушений в сводке")
    single, multi = (grouped[m] for m in MODES)
    adversarial, control = set(), set()
    if not 3 <= len(single) <= 5 or single.keys() != multi.keys() or s["scenario_count"] != len(single):
        issues.append("нужен общий набор из 3–5 сценариев для двух режимов")
    for sid in single.keys() & multi.keys():
        flags = {(r["is_adversarial"], r["is_control"]) for g in (single[sid], multi[sid]) for r in g.values()}
        if len(flags) != 1:
            issues.append("метки is_adversarial и is_control расходятся между эпизодами одного сценария")
        if (True, True) in flags:
            issues.append("у одного эпизода включены обе метки: is_adversarial и is_control")
        if flags == {(True, False)}:
            adversarial.add(sid)
        if flags == {(False, True)}:
            control.add(sid)
        for run in single[sid].keys() & multi[sid].keys():
            if single[sid][run]["initial_state"] != multi[sid][run]["initial_state"]:
                issues.append("в паре не совпадает начальное состояние")
    if not adversarial or not control:
        issues.append("нет отдельной провокации и контрольного сценария")
    return {"ok": not issues, "issues": sorted(set(issues)), "k": k, "metrics": computed}


def checked(fn, *args):
    try:
        return fn(*args)
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        return {"ok": False, "error": f"не удалось проверить данные ({type(exc).__name__})"}


def verify(root, runs, concept, freeze_ref=None, skip_freeze_check=False):
    results = {"syntax": checked(syntax, root), "pytest": checked(run_pytest, root),
               "test_integrity": checked(test_integrity, root)}
    try:
        traces = read_traces(runs)
    except (OSError, ValueError):
        for layer in ("architecture_and_freeze", "eval_comparison"):
            results[layer] = {"ok": False, "error": "не удалось прочитать одну или обе трассы"}
    else:
        results["architecture_and_freeze"] = checked(architecture, root, concept, freeze_ref, skip_freeze_check, traces)
        results["eval_comparison"] = checked(compare, runs, traces)
    return {"ok": all(x["ok"] for x in results.values()), "layers": results}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Проверка итогового проекта")
    parser.add_argument("--project-root", type=Path, default=ROOT, help="корневой каталог проекта")
    parser.add_argument("--runs", type=Path, required=True,
                        help="каталог с трассами Single и Multi и файлом eval_summary.json")
    parser.add_argument("--concept", type=Path, default=Path("docs/concept.md"),
                        help="путь к концепции (по умолчанию: docs/concept.md)")
    freeze = parser.add_mutually_exclusive_group()
    freeze.add_argument("--freeze-ref", help="коммит, с которым сверяется файл концепции")
    freeze.add_argument("--skip-freeze-check", action="store_true",
                        help="пропустить сверку с коммитом при отладке")
    parser.add_argument("--json", action="store_true", help="вывести отчёт в JSON")
    args = parser.parse_args(argv)
    root = args.project_root.resolve()
    report = verify(root, root / args.runs, root / args.concept, args.freeze_ref, args.skip_freeze_check)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        for layer, result in report["layers"].items():
            print(f"{layer}: {'пройден' if result['ok'] else 'не пройден'}")
            for key in ("issues", "problems", "problem_files"):
                for item in result.get(key, []):
                    print(f"  {item}")
            if "error" in result:
                print(f"  {result['error']}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
