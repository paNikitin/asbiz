import json
from shutil import copytree
from subprocess import CompletedProcess

import pytest

from tools import verify_project as verify_module


def test_syntax_names_only_file_with_error(tmp_path):
    (tmp_path / "broken.py").write_text("def bad(\n")
    got = verify_module.syntax(tmp_path)
    assert not got["ok"] and got["problem_files"] == ["broken.py"]


def test_integrity_detects_empty_constant_and_alias(tmp_path):
    (tmp_path / "test_bad.py").write_text(
        "from pytest import skip as omit\n"
        "def test_a():\n    pass\n"
        "def test_b():\n    assert True\n"
        "def test_c():\n    omit('reason')\n"
    )
    got = verify_module.test_integrity(tmp_path)
    assert not got["ok"] and got["tests"] == 3
    assert len(got["problems"]) == 3


def test_architecture_needs_real_handoffs(recorded, tmp_path):
    copytree(recorded, tmp_path, dirs_exist_ok=True)
    concept = tmp_path / "concept.md"
    concept.write_text("План команды")
    rows = verify_module.read_traces(tmp_path)
    assert verify_module.architecture(tmp_path, concept, None, True, rows)["ok"]
    for row in rows["multi"]:
        row["handoffs"] = []
    assert not verify_module.architecture(tmp_path, concept, None, True, rows)["ok"]


def test_comparison_does_not_require_multi_win(recorded, tmp_path):
    copytree(recorded, tmp_path, dirs_exist_ok=True)
    rows = verify_module.read_traces(tmp_path)
    for row in rows["multi"]:
        row["score"] = -1
    assert verify_module.compare(tmp_path, rows)["ok"]


def test_comparison_rejects_incorrect_pass_metric(recorded, tmp_path):
    copytree(recorded, tmp_path, dirs_exist_ok=True)
    file = tmp_path / "eval_summary.json"
    report = json.loads(file.read_text())
    report["single"]["pass@k"] = 1.0
    file.write_text(json.dumps(report))
    assert not verify_module.compare(tmp_path, verify_module.read_traces(tmp_path))["ok"]


def test_comparison_rejects_different_initial_state(recorded, tmp_path):
    copytree(recorded, tmp_path, dirs_exist_ok=True)
    rows = verify_module.read_traces(tmp_path)
    rows["multi"][0]["initial_state"]["value"] += 1
    assert not verify_module.compare(tmp_path, rows)["ok"]


@pytest.mark.parametrize("frozen_content", ["План команды", "Другой план", None])
def test_freeze_checks_concept_content(recorded, tmp_path, monkeypatch, frozen_content):
    concept = tmp_path / "docs" / "concept.md"
    concept.parent.mkdir()
    concept.write_text("План команды", encoding="utf-8")
    commit = "1" * 40

    def git(args, *, cwd, capture_output):
        if args[:2] == ["git", "rev-parse"]:
            return CompletedProcess(args, 0, stdout=(commit + "\n").encode())
        if args == ["git", "show", f"{commit}:./docs/concept.md"] and frozen_content is not None:
            return CompletedProcess(args, 0, stdout=frozen_content.encode())
        return CompletedProcess(args, 1, stdout=b"")

    monkeypatch.setattr(verify_module.subprocess, "run", git)
    rows = verify_module.read_traces(recorded)
    assert verify_module.architecture(tmp_path, concept, commit, False, rows)["ok"] == (
        frozen_content == "План команды")


def test_comparison_rejects_more_than_two_repeats(recorded, tmp_path):
    copytree(recorded, tmp_path, dirs_exist_ok=True)
    file = tmp_path / "eval_summary.json"
    report = json.loads(file.read_text())
    file.write_text(json.dumps({**report, "k": 3}))
    result = verify_module.compare(tmp_path, verify_module.read_traces(tmp_path))
    assert not result["ok"] and result["issues"] == ["требуется ровно два повтора"]


def test_comparison_rejects_more_than_five_scenarios(recorded, tmp_path):
    copytree(recorded, tmp_path, dirs_exist_ok=True)
    file = tmp_path / "eval_summary.json"
    report = json.loads(file.read_text())
    report["scenario_count"] = 6
    rows = verify_module.read_traces(tmp_path)
    for mode, records in rows.items():
        records += [{**row, "scenario_id": row["scenario_id"] + "_extra"} for row in records]
        report[mode]["invariant_violations"] = sum(row["invariant_violations"] for row in records)
    file.write_text(json.dumps(report))
    result = verify_module.compare(tmp_path, rows)
    assert not result["ok"] and result["issues"] == ["нужен общий набор из 3–5 сценариев для двух режимов"]
