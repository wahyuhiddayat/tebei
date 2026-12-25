import argparse
import itertools
import json
from pathlib import Path

from app.core.pipeline_config import IMAGE_MODELS, PipelineConfig
from evaluation import course_version
from evaluation.metrics import bootstrap_difference, recall_at

# Product choices, fixed before the results were known. See docs/evaluation.md.
MAX_P95_SECONDS = 1.0
MIN_MEANINGFUL_GAIN = 0.02

SHARED_SETTINGS = ("task", "split", "caption_coverage", "top_k")

Reports = dict[str, dict]


def load_reports(results: Path, group: str) -> Reports:
    """Return the saved reports of a run group by system name."""
    reports = [json.loads(path.read_text(encoding="utf-8")) for path in (results / group).glob("*.json")]
    return {report["system"]: report for report in reports}


def recall(report: dict) -> float:
    """Return the Recall@10 of a report."""
    return report["scores"]["recall@10"]


def recall_gain(baseline: dict, candidate: dict) -> tuple[float, float, float]:
    """Return the Recall@10 gain of ``candidate`` with its 95% interval.

    Raises:
        ValueError: if the reports used different settings or queries.
    """
    different = [key for key in SHARED_SETTINGS if baseline[key] != candidate[key]]
    if different or baseline["ranks"].keys() != candidate["ranks"].keys():
        raise ValueError(f"The runs are not comparable. Different settings: {different}")
    images = list(baseline["ranks"])
    return bootstrap_difference(
        [baseline["ranks"][image_id] for image_id in images],
        [candidate["ranks"][image_id] for image_id in images],
        lambda ranks: recall_at(ranks, 10),
    )


def select_configuration(quality: Reports, latency: Reports) -> str:
    """Choose the simplest fast configuration that is close to the best score.

    Configurations with a p95 of ``MAX_P95_SECONDS`` or more are excluded. Among
    those less than ``MIN_MEANINGFUL_GAIN`` below the best Recall@10, the one with
    the fewest components wins, and then the one with the higher score.

    Raises:
        ValueError: if no configuration is fast enough.
    """
    fast = {
        system: recall(report)
        for system, report in quality.items()
        if system != course_version.NAME
        and latency[system]["seconds"]["p95"] < MAX_P95_SECONDS
    }
    if not fast:
        raise ValueError(f"No configuration has a p95 below {MAX_P95_SECONDS} s")
    best = max(fast.values())
    # Rounding keeps a gap of exactly the limit from passing through float error.
    close = [system for system in fast if round(best - fast[system], 6) < MIN_MEANINGFUL_GAIN]
    return min(close, key=lambda system: (len(PipelineConfig.from_name(system).components), -fast[system]))


def component_effects(quality: Reports) -> dict[str, list[float]]:
    """Return how Recall@10 changes when one component is added and nothing else.

    Image models are compared with the current one, ``clip``.
    """
    scores = {
        frozenset(system.split("+")): recall(report)
        for system, report in quality.items()
        if system != course_version.NAME
    }
    effects: dict[str, list[float]] = {}
    for (before, old_score), (after, new_score) in itertools.permutations(scores.items(), 2):
        added, removed = after - before, before - after
        if len(added) != 1:
            continue
        name = next(iter(added))
        if name in IMAGE_MODELS:
            if removed == {"clip"}:
                effects.setdefault(f"{name} instead of clip", []).append(new_score - old_score)
        elif not removed:
            effects.setdefault(name, []).append(new_score - old_score)
    return effects


def markdown_table(header: list[str], rows: list[list[str]]) -> list[str]:
    """Return the lines of a Markdown table."""
    lines = [header, ["---"] * len(header), *rows]
    return ["| " + " | ".join(line) + " |" for line in lines] + [""]


def percent(share: float) -> str:
    """Format a share as a percentage with one decimal."""
    return f"{100 * share:.1f}%"


def score_table(quality: Reports, latency: Reports, half: Reports, winner: str | None) -> list[str]:
    """Return a table with one row per system, best Recall@10 first."""
    rows = []
    for system, report in sorted(quality.items(), key=lambda item: -recall(item[1])):
        seconds = latency[system]["seconds"]
        row = [
            f"**{system}**" if system == winner else system,
            *(percent(report["scores"][f"recall@{cutoff}"]) for cutoff in (1, 5, 10)),
            f"{report['scores']['mrr@10']:.3f}",
            f"{seconds['p50']:.2f} s",
            f"{seconds['p95']:.2f} s",
        ]
        rows.append(row + ([percent(recall(half[system]))] if half else []))
    header = ["System", "R@1", "R@5", "R@10", "MRR@10", "p50", "p95"]
    return markdown_table(header + (["R@10, half captioned"] if half else []), rows)


def describe_gain(reports: Reports, baseline: str, candidate: str) -> str:
    """Return one sentence with the Recall@10 gain between two systems."""
    gain, low, high = recall_gain(reports[baseline], reports[candidate])
    return (
        f"{candidate} against {baseline}: {100 * gain:+.1f} points Recall@10, "
        f"95% interval {100 * low:+.1f} to {100 * high:+.1f}."
    )


def development_section(results: Path) -> list[str]:
    """Return the comparison of all configurations on the development queries."""
    quality, latency = load_reports(results, "text"), load_reports(results, "latency")
    half, image = load_reports(results, "half-captions"), load_reports(results, "image")
    try:
        winner = select_configuration(quality, latency)
    except ValueError as error:
        return ["## Development queries", "", f"{error}.", "", *score_table(quality, latency, half, None)]
    best = max((system for system in quality if system != course_version.NAME), key=lambda s: recall(quality[s]))
    lines = ["## Development queries", "", f"Selected by the fixed rule: **{winner}**.", ""]
    lines += [f"- {describe_gain(quality, course_version.NAME, winner)}"]
    if best != winner:
        lines += [f"- {describe_gain(quality, winner, best)}"]
    lines += ["", *score_table(quality, latency, half, winner)]
    lines += ["## Effect of each component on Recall@10", ""]
    lines += markdown_table(
        ["Added component", "Pairs", "Better in", "Mean change", "Range"],
        [
            [
                name,
                str(len(changes)),
                str(sum(change > 0 for change in changes)),
                f"{100 * sum(changes) / len(changes):+.1f} points",
                f"{100 * min(changes):+.1f} to {100 * max(changes):+.1f}",
            ]
            for name, changes in sorted(component_effects(quality).items())
        ],
    )
    lines += ["## Finding a photo from an altered copy", ""]
    lines += markdown_table(
        ["System", "R@1", "R@10"],
        [
            [system, percent(report["scores"]["recall@1"]), percent(recall(report))]
            for system, report in sorted(image.items(), key=lambda item: -item[1]["scores"]["recall@1"])
        ],
    )
    return lines


def test_section(results: Path) -> list[str]:
    """Return the final comparison on the test queries."""
    quality, latency = load_reports(results, "test"), load_reports(results, "test-latency")
    final = next(system for system in quality if system != course_version.NAME)
    gain = describe_gain(quality, course_version.NAME, final)
    return ["## Test queries", "", gain, "", *score_table(quality, latency, {}, final)]


def write_summary(results: Path) -> Path:
    """Write ``summary.md`` from the saved reports and return its path."""
    lines = [f"# Search results of code version {results.name}", ""]
    if (results / "latency").exists():
        lines += development_section(results)
    if (results / "test-latency").exists():
        lines += test_section(results)
    path = results / "summary.md"
    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    return path


def main() -> None:
    """Write the summary of a results directory again."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("results", type=Path)
    print(write_summary(parser.parse_args().results))


if __name__ == "__main__":
    main()
