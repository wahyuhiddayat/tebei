import logging
import sys

import pytest

from evaluation import jobs
from evaluation.experiment import scoring_job
from evaluation.jobs import ExperimentError, Job, run_jobs
from evaluation.metrics import score_ranks
from evaluation.plan import GROUPS, all_configurations, image_configurations
from evaluation.score_system import write_json
from evaluation.summary import (
    component_effects,
    recall_gain,
    select_configuration,
    write_summary,
)


def report(recall, p95=0.1):
    """Return the parts of a saved report that the summary reads."""
    return {"scores": {"recall@10": recall}, "seconds": {"p95": p95}}


def python_job(tmp_path, name, code):
    """Return a job that runs Python code."""
    return Job(name, [sys.executable, "-c", code], tmp_path / f"{name}.txt", tmp_path / f"{name}.log")


def test_plan_covers_every_valid_combination_once():
    names = [config.name for config in all_configurations()]
    assert len(names) == len(set(names)) == 26
    assert {"bm25", "bm25+reranker", "clip", "laion", "siglip2"} <= set(names)
    assert len(image_configurations()) == 6


def test_selection_prefers_fewer_components_within_two_points():
    quality = {
        "course": report(0.99),
        "bm25+siglip2+rocchio": report(0.70),
        "bm25+siglip2": report(0.69),
        "bm25+laion": report(0.685),
        "siglip2": report(0.68),
        "bm25+siglip2+reranker": report(0.80),
    }
    latency = {name: report(0, 5.0 if "reranker" in name else 0.1) for name in quality}
    assert select_configuration(quality, latency) == "bm25+siglip2"


def test_selection_fails_when_nothing_is_fast_enough():
    with pytest.raises(ValueError, match="p95"):
        select_configuration({"bm25": report(0.5)}, {"bm25": report(0.5, 1.0)})


def test_effects_compare_configurations_that_differ_in_one_component():
    quality = {config.name: report(0.5) for config in all_configurations()}
    quality["course"] = report(0.1)
    quality["bm25+clip"] = report(0.6)
    effects = component_effects(quality)
    assert {name: len(changes) for name, changes in effects.items()} == {
        "bm25": 12,
        "rocchio": 12,
        "reranker": 13,
        "laion instead of clip": 8,
        "siglip2 instead of clip": 8,
    }
    assert sum(effects["bm25"]) == pytest.approx(0.1)
    assert sum(effects["rocchio"]) == pytest.approx(-0.1)


def test_runs_with_different_settings_cannot_be_compared():
    run = {"task": "text", "split": "dev", "caption_coverage": 1.0, "top_k": 36, "ranks": {"a": 1}}
    with pytest.raises(ValueError, match="caption_coverage"):
        recall_gain(run, run | {"caption_coverage": 0.5})


def test_jobs_skip_finished_work_and_report_failures(tmp_path, caplog):
    caplog.set_level(logging.INFO)
    finished = python_job(tmp_path, "finished", "raise SystemExit('must not run')")
    finished.output.write_text("done")
    good = python_job(tmp_path, "good", f"open({str(tmp_path / 'good.txt')!r}, 'w').write('x')")
    bad = python_job(tmp_path, "bad", "raise ValueError('broken model')")
    with pytest.raises(ExperimentError, match="bad"):
        run_jobs("quality", [finished, bad, good], parallel=2)
    assert good.output.exists()
    assert "1 done before" in caplog.text
    assert "ValueError: broken model" in caplog.text


def test_exit_without_a_result_counts_as_a_failure(tmp_path):
    with pytest.raises(ExperimentError):
        run_jobs("quality", [python_job(tmp_path, "silent", "pass")])


def test_stopped_experiment_ends_its_jobs(tmp_path, monkeypatch):
    started = []
    original_start = jobs._start

    def record_start(job):
        started.append(original_start(job))
        return started[-1]

    def interrupt(_):
        raise SystemExit(1)

    monkeypatch.setattr(jobs, "_start", record_start)
    monkeypatch.setattr(jobs.time, "sleep", interrupt)
    with pytest.raises(SystemExit):
        run_jobs("quality", [python_job(tmp_path, "endless", "import signal; signal.pause()")])
    monkeypatch.undo()
    assert started[0].process.wait(timeout=5) != 0


def test_summary_is_written_from_saved_reports(tmp_path):
    systems = ["course", *(config.name for config in all_configurations())]
    for group in ("text", "half-captions", "image", "latency"):
        for number, system in enumerate(systems):
            ranks = {f"{i}.jpg": 1 if i <= number else None for i in range(40)}
            write_json(
                {
                    "system": system, "task": "text", "split": "dev", "caption_coverage": 1.0,
                    "top_k": 36, "scores": score_ranks(list(ranks.values())),
                    "seconds": {"p50": 0.1, "p95": 0.2}, "ranks": ranks,
                },
                tmp_path / group / f"{system}.json",
            )
    summary = write_summary(tmp_path).read_text(encoding="utf-8")
    assert "Selected by the fixed rule: **" in summary
    assert summary.count("| siglip2+rocchio+reranker |") + summary.count("| **siglip2+rocchio+reranker** |") == 2
    assert "siglip2 instead of clip" in summary


def test_timed_runs_hide_the_gpu_and_rehearsals_limit_the_queries(tmp_path):
    for group in GROUPS:
        job = scoring_job(group, "bm25+clip", tmp_path, "cuda", limit=5)
        assert job.command[job.command.index("--limit") + 1] == "5"
        assert ("CUDA_VISIBLE_DEVICES" in job.environment) == GROUPS[group].timed
