import argparse
import hashlib
import importlib.metadata
import json
import logging
import platform
import signal
import subprocess
import sys
from pathlib import Path

import torch

from app.core.pipeline_config import IMAGE_MODELS, PipelineConfig
from evaluation import course_version
from evaluation.jobs import ExperimentError, Job, run_jobs
from evaluation.plan import (
    GROUPS,
    QUALITY_THREADS,
    TIMED_THREADS,
    all_configurations,
    image_configurations,
)
from evaluation.score_system import write_json
from evaluation.summary import write_summary

RESULTS_ROOT = Path("evaluation/results")
INDEX_ROOT = Path("data/index")
COURSE_INDEX = Path("data/index-course")
CODE_PATHS = ["app", "evaluation", "scripts", "requirements.txt", "constraints.txt"]
# The files that can change a score or a search time. A fix elsewhere, such as in
# the job runner, keeps the finished results.
SCORING_PATHS = [
    "app/__init__.py",
    "app/core",
    "app/services",
    "evaluation/course_version.py",
    "evaluation/metrics.py",
    "evaluation/plan.py",
    "evaluation/queries.py",
    "evaluation/query_sets",
    "evaluation/score_system.py",
    "requirements.txt",
    "constraints.txt",
]
REHEARSAL_QUERIES = 5

# A working model finds about half of the smoke-test photos in its first ten
# results. A model with the wrong weights or index finds almost none.
MIN_SMOKE_RECALL = 0.2
# Recall@10 measured on 2026-12-24 with the code before this rewrite.
EXPECTED_RECALL = {"bm25": 0.508, "bm25+clip": 0.641}
RECALL_TOLERANCE = 0.01

logger = logging.getLogger("experiment")


def git(*arguments: str) -> str:
    """Return the output of a git command in this repository."""
    return subprocess.run(
        ["git", *arguments], capture_output=True, text=True, check=True
    ).stdout.strip()


def results_directory(allow_changes: bool) -> Path:
    """Return the results directory of the current scoring code.

    The directory is named after a fingerprint of ``SCORING_PATHS``. Results of
    different scoring code therefore never mix, and other fixes can be resumed.

    Raises:
        ExperimentError: if the code has uncommitted changes, unless they are allowed.
    """
    fingerprint = hashlib.sha256(git("ls-tree", "-r", "HEAD", *SCORING_PATHS).encode())
    name = fingerprint.hexdigest()[:8]
    changes = git("status", "--porcelain", "--", *CODE_PATHS, f":!{RESULTS_ROOT}")
    if not changes:
        return RESULTS_ROOT / name
    if not allow_changes:
        raise ExperimentError(f"Commit these changes first, or nobody can repeat the run:\n{changes}")
    return RESULTS_ROOT / f"{name}-uncommitted"


def save_environment(results: Path, device: str) -> None:
    """Record the machine, models, and library versions behind the results."""
    packages = {
        package.metadata["Name"]: package.version for package in importlib.metadata.distributions()
    }
    environment = {
        "commit": git("rev-parse", "HEAD"),
        "course_commit": course_version.COMMIT,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
        "timed_threads": TIMED_THREADS,
        "image_models": {name: vars(model) for name, model in IMAGE_MODELS.items()},
        "packages": dict(sorted(packages.items(), key=lambda package: package[0].lower())),
    }
    write_json(environment, results / "environment.json")


def index_jobs(models: list[str], device: str, workers: int, logs: Path) -> list[Job]:
    """Return the jobs that embed all photos, for each model and the course version."""
    jobs = [
        Job(
            name=f"index/{model}",
            command=[
                sys.executable, "-m", "scripts.build_index",
                "--model", model, "--workers", str(workers),
            ],
            output=INDEX_ROOT / model / "metadata.json",
            log=logs / f"index-{model}.log",
            environment={"DEVICE": device, "INDEX_DIR": str(INDEX_ROOT)},
        )
        for model in models
    ]
    course_job = Job(
        name=f"index/{course_version.NAME}",
        command=[sys.executable, "-m", "evaluation.course_version", str(COURSE_INDEX), device],
        output=COURSE_INDEX / "image_matrix.npy",
        log=logs / "index-course.log",
    )
    return [*jobs, course_job]


def scoring_job(
    group_name: str, system: str, results: Path, device: str, limit: int | None = None
) -> Job:
    """Return the job that scores one system with the settings of a run group.

    ``limit`` replaces the number of queries of the group.
    """
    group = GROUPS[group_name]
    limit = limit or group.limit
    output = results / group_name / f"{system}.json"
    index_dir = COURSE_INDEX if system == course_version.NAME else INDEX_ROOT
    command = [
        sys.executable, "-m", "evaluation.score_system",
        "--system", system,
        "--output", str(output),
        "--index-dir", str(index_dir),
        "--task", group.task,
        "--split", group.split,
        "--caption-coverage", str(group.caption_coverage),
        "--device", "cpu" if group.timed else device,
        "--commit", git("rev-parse", "HEAD"),
    ]
    if limit:
        command += ["--limit", str(limit)]
    environment = {"OMP_NUM_THREADS": TIMED_THREADS if group.timed else QUALITY_THREADS}
    if group.timed:
        # The course version uses a GPU whenever it can see one.
        environment["CUDA_VISIBLE_DEVICES"] = ""
    log = results / "logs" / f"{group_name}-{system}.log"
    return Job(f"{group_name}/{system}", command, output, log, environment)


def recall_at_10(results: Path, group: str, system: str) -> float:
    """Return the saved Recall@10 of one run."""
    report = json.loads((results / group / f"{system}.json").read_text(encoding="utf-8"))
    return report["scores"]["recall@10"]


def check_smoke_test(results: Path, systems: list[str]) -> None:
    """Stop early if a model finds almost nothing, which means it is set up wrongly.

    Raises:
        ExperimentError: naming the systems below ``MIN_SMOKE_RECALL``.
    """
    recalls = {system: recall_at_10(results, "smoke", system) for system in systems}
    broken = {system: recall for system, recall in recalls.items() if recall < MIN_SMOKE_RECALL}
    if broken:
        raise ExperimentError(f"These systems find almost nothing: {broken}")
    logger.info("CHECK  smoke test passed: %s", recalls)


def check_against_previous_results(results: Path) -> None:
    """Stop if unchanged configurations no longer reach their earlier scores.

    Raises:
        ExperimentError: if a score differs by more than ``RECALL_TOLERANCE``.
    """
    for system, expected in EXPECTED_RECALL.items():
        recall = recall_at_10(results, "text", system)
        if abs(recall - expected) > RECALL_TOLERANCE:
            raise ExperimentError(f"{system} has recall@10 {recall:.3f}, expected {expected:.3f}")
        logger.info("CHECK  %s recall@10 %.3f, expected %.3f", system, recall, expected)


def compare_all(
    results: Path, device: str, parallel: int, workers: int, rehearsal: bool = False
) -> None:
    """Score all configurations and the course version on the development queries.

    A rehearsal runs every job with a few queries, to find errors within minutes.
    """
    limit = REHEARSAL_QUERIES if rehearsal else None

    def scoring_jobs(group: str, systems: list[str]) -> list[Job]:
        """Return one scoring job per system."""
        return [scoring_job(group, system, results, device, limit) for system in systems]

    course = course_version.NAME
    systems = [course, *(config.name for config in all_configurations())]
    image_systems = [course, *(config.name for config in image_configurations())]

    run_jobs("indexes", index_jobs(list(IMAGE_MODELS), device, workers, results / "logs"))
    smoke_systems = [course, *IMAGE_MODELS]
    run_jobs("smoke", scoring_jobs("smoke", smoke_systems), parallel)
    if not rehearsal:
        check_smoke_test(results, smoke_systems)
        run_jobs("consistency", scoring_jobs("text", list(EXPECTED_RECALL)), parallel)
        check_against_previous_results(results)
    quality_jobs = [
        *scoring_jobs("text", systems),
        *scoring_jobs("half-captions", systems),
        *scoring_jobs("image", image_systems),
    ]
    run_jobs("quality", quality_jobs, parallel)
    run_jobs("latency", scoring_jobs("latency", systems), parallel if rehearsal else 1)


def score_final(system: str, results: Path, device: str, parallel: int, workers: int) -> None:
    """Score the chosen system and the course version on the test queries."""
    model = PipelineConfig.from_name(system).image_model
    systems = [course_version.NAME, system]
    run_jobs("indexes", index_jobs([model] if model else [], device, workers, results / "logs"))
    run_jobs("test", [scoring_job("test", name, results, device) for name in systems], parallel)
    run_jobs("test-latency", [scoring_job("test-latency", name, results, device) for name in systems])


def main() -> None:
    """Run the search experiment. Run the same command again to continue after a stop."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("stage", choices=["rehearse", "compare", "final"])
    parser.add_argument("--system", help="the chosen configuration, for the final stage")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--parallel", type=int, default=4, help="quality runs at the same time")
    parser.add_argument("--workers", type=int, default=0, help="processes that read photos")
    parser.add_argument("--allow-changes", action="store_true", help="for trying out new code")
    args = parser.parse_args()
    if args.stage == "final" and not args.system:
        parser.error("the final stage needs --system")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-5s %(message)s")
    # Without this, stopping the experiment would leave its subprocesses running.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))
    try:
        results = results_directory(args.allow_changes)
        if args.stage == "rehearse":
            results = results.with_name(f"{results.name}-rehearsal")
        results.mkdir(parents=True, exist_ok=True)
        log_file = logging.FileHandler(results / "experiment.log", encoding="utf-8")
        log_file.setFormatter(logging.getLogger().handlers[0].formatter)
        logging.getLogger().addHandler(log_file)
        logger.info("STAGE %s, results in %s, device %s", args.stage, results, args.device)
        save_environment(results, args.device)
        course_version.ensure_checkout()
        if args.stage == "final":
            score_final(args.system, results, args.device, args.parallel, args.workers)
        else:
            rehearsal = args.stage == "rehearse"
            compare_all(results, args.device, args.parallel, args.workers, rehearsal)
        logger.info("FINISHED, summary in %s", write_summary(results))
    except ExperimentError as error:
        logger.error("STOPPED %s", error)
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
