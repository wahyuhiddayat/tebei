import json
import logging
import os
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

HEARTBEAT_SECONDS = 30
MAX_FAILURES = 3

logger = logging.getLogger(__name__)


class ExperimentError(RuntimeError):
    """Raised when the experiment must stop because its results cannot be trusted."""


@dataclass(frozen=True)
class Job:
    """One subprocess of the experiment.

    Attributes:
        name: readable name, used in the logs.
        command: the program and its arguments.
        output: file that the command writes last. A job whose output exists is finished.
        log: file that receives everything the command prints.
        environment: variables added to the current environment.
    """

    name: str
    command: list[str]
    output: Path
    log: Path
    environment: dict[str, str] = field(default_factory=dict)


@dataclass
class _RunningJob:
    """A started job with its process and start time."""

    job: Job
    process: subprocess.Popen
    started: float


def _duration(seconds: float) -> str:
    """Format seconds as minutes and seconds."""
    return f"{int(seconds) // 60}m{int(seconds) % 60:02d}s"


def _last_lines(path: Path, count: int) -> list[str]:
    """Return the last non-empty lines of a log file."""
    lines = path.read_text(encoding="utf-8", errors="replace").replace("\r", "\n").splitlines()
    return [line for line in lines if line.strip()][-count:]


def _describe_output(job: Job) -> str:
    """Return the headline numbers of a finished job, if it saved scores."""
    if job.output.suffix != ".json":
        return ""
    report = json.loads(job.output.read_text(encoding="utf-8"))
    if "scores" not in report:
        return ""
    scores = " ".join(f"{name}={value:.3f}" for name, value in report["scores"].items())
    return f"{scores} p95={report['seconds']['p95'] * 1000:.0f}ms"


def _start(job: Job) -> _RunningJob:
    """Start the process of a job and send its output to the log file."""
    job.log.parent.mkdir(parents=True, exist_ok=True)
    with open(job.log, "w", encoding="utf-8") as log_file:
        process = subprocess.Popen(
            job.command,
            stdin=subprocess.DEVNULL,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            env=os.environ | job.environment,
        )
    return _RunningJob(job, process, time.monotonic())


def run_jobs(phase: str, jobs: list[Job], parallel: int = 1) -> None:
    """Run the unfinished jobs of one phase and log every start, end, and failure.

    A failed job does not stop the others, but no new job starts after
    ``MAX_FAILURES`` failures.

    Raises:
        ExperimentError: if any job failed. Finished jobs are skipped next time.
    """
    waiting = [job for job in jobs if not job.output.exists()]
    logger.info("PHASE %s: %d jobs, %d done before", phase, len(jobs), len(jobs) - len(waiting))
    total, finished, failed = len(waiting), 0, []
    running: list[_RunningJob] = []
    phase_started = last_heartbeat = time.monotonic()
    try:
        while running or (waiting and len(failed) < MAX_FAILURES):
            while waiting and len(running) < parallel and len(failed) < MAX_FAILURES:
                running.append(_start(waiting.pop(0)))
                logger.info("START  %s", running[-1].job.name)
            time.sleep(0.5)
            for active in [active for active in running if active.process.poll() is not None]:
                running.remove(active)
                job, elapsed = active.job, _duration(time.monotonic() - active.started)
                if active.process.returncode == 0 and job.output.exists():
                    finished += 1
                    progress = f"{finished}/{total}"
                    logger.info("DONE   %s %s %s %s", progress, job.name, elapsed, _describe_output(job))
                else:
                    failed.append(job.name)
                    logger.error(
                        "FAILED %s after %s, exit code %s, see %s",
                        job.name, elapsed, active.process.returncode, job.log,
                    )
                    for line in _last_lines(job.log, 5):
                        logger.error("       | %s", line)
            now = time.monotonic()
            if running and now - last_heartbeat >= HEARTBEAT_SECONDS:
                last_heartbeat = now
                left = "unknown"
                if finished:
                    left = _duration((now - phase_started) / finished * (total - finished))
                logger.info("ALIVE  %s %d/%d done, %d failed, about %s left", phase, finished, total, len(failed), left)
                for active in running:
                    latest = (_last_lines(active.job.log, 1) or ["no output yet"])[0]
                    logger.info("       | %s: %s", active.job.name, latest[-140:])
    finally:
        for active in running:
            active.process.terminate()
    if failed:
        raise ExperimentError(f"{len(failed)} jobs failed in phase {phase}: {', '.join(failed)}")
