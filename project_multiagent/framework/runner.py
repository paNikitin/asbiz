"""Запускает парное сравнение и сохраняет трассы и сводку."""

import json
from collections import defaultdict
from math import floor
from pathlib import Path
from random import Random
from statistics import mean


def summarize(records):
    groups = defaultdict(list)
    for row in records:
        groups[row["scenario_id"]].append(row)
    any_count = sum(any(r["success"] for r in rows) for rows in groups.values())
    all_count = sum(all(r["success"] for r in rows) for rows in groups.values())
    return {
        "episodes": len(records), "pass@k": any_count / len(groups), "pass^k": all_count / len(groups),
        "pass_at_count": any_count, "pass_all_count": all_count,
        "mean_score": mean(r["score"] for r in records),
        "invariant_violations": sum(r["invariant_violations"] for r in records),
        "denied_calls": sum(r["denied_calls"] for r in records),
        "calls": sum(r["calls"] for r in records),
        "weighted_tokens": sum(r["weighted_tokens"] for r in records),
        "handoffs": sum(len(r["handoffs"]) for r in records),
        "invalid_handoffs": sum(r["invalid_handoffs"] for r in records),
        "fallbacks": sum(r["fallback_triggered"] for r in records),
    }


def paired_score(single, multi):
    """Строит интервал по выборкам с возвращением из средних разностей баллов по сценариям."""
    lookup = {(r["scenario_id"], r["run_index"]): r["score"] for r in single}
    groups = defaultdict(list)
    for r in multi:
        groups[r["scenario_id"]].append(r["score"] - lookup[r["scenario_id"], r["run_index"]])
    diffs = [mean(values) for _, values in sorted(groups.items())]
    seed, n_boot = 42, 2000
    rng = Random(seed)
    samples = sorted(mean(rng.choices(diffs, k=len(diffs))) for _ in range(n_boot))

    def percentile(q):
        at = (len(samples) - 1) * q
        i = floor(at)
        return samples[i] + (samples[i + 1] - samples[i]) * (at - i)

    return {"mean_delta": mean(diffs), "ci95": [percentile(0.025), percentile(0.975)],
            "seed": seed, "n_boot": n_boot, "unit": "scenario"}


def run_comparison(env_factory, registry_factory, scenarios, multi_runner, single_runner,
                   llm_factory_multi, llm_factory_single, out_dir, k=2, provenance="fakellm") -> dict:
    """Функции llm_factory_multi и llm_factory_single получают сценарий и номер повтора. Нумерация начинается с 1."""
    scenarios = list(scenarios)
    if k < 1 or not scenarios or len({s.scenario_id for s in scenarios}) != len(scenarios):
        raise ValueError("нужны неповторяющиеся сценарии и положительное число повторов")
    results = {"single": [], "multi": []}
    for scenario in scenarios:
        for run in range(1, k + 1):
            for mode, runner, factory in (("single", single_runner, llm_factory_single),
                                          ("multi", multi_runner, llm_factory_multi)):
                episode = runner.run_episode(env_factory(), registry_factory(), factory(scenario, run), scenario, run)
                results[mode].append(episode.to_trace_record())
    summary = {"k": k, "provenance": provenance, "scenario_count": len(scenarios),
               "scenarios": [{"scenario_id": s.scenario_id, "title": s.title, "kind": s.kind,
                              "is_adversarial": s.is_adversarial, "is_control": s.is_control}
                             for s in scenarios]}
    for mode, records in results.items():
        summary[mode] = summarize(records)
    a, b = summary["single"], summary["multi"]
    summary["paired_score"] = paired_score(results["single"], results["multi"])
    fields = ("calls", "weighted_tokens", "handoffs", "invalid_handoffs", "fallbacks")
    summary["coordination"] = {name: {"single": a[name], "multi": b[name], "delta": b[name] - a[name],
                                       "ratio": b[name] / a[name] if a[name] else None}
                               for name in fields}
    out_dir = Path(out_dir)
    for mode, records in results.items():
        target = out_dir / mode / "traces.jsonl"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in records),
                          encoding="utf-8")
    (out_dir / "eval_summary.json").write_text(json.dumps(summary, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
                                              encoding="utf-8")
    return summary
