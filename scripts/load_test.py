import argparse
import asyncio
import csv
import itertools
import time

import httpx
import numpy as np

QUERIES_FILE = "evaluation/indonesian_queries.csv"


async def search_until(
    client: httpx.AsyncClient, queries: itertools.cycle, deadline: float, seconds: list, errors: list
) -> None:
    """Search again and again like one user, and record how long each search took."""
    while time.perf_counter() < deadline:
        started = time.perf_counter()
        try:
            response = await client.post("/api/search/text", json={"query": next(queries), "top_k": 36})
            response.raise_for_status()
            assert response.json()["total"] > 0
            seconds.append(time.perf_counter() - started)
        except (httpx.HTTPError, AssertionError) as error:
            errors.append(repr(error))


async def measure(url: str, users: int, duration: float) -> tuple[str, int]:
    """Search with ``users`` simultaneous users and return a table row and the error count."""
    with open(QUERIES_FILE, newline="", encoding="utf-8") as queries_file:
        texts = [row["english"] for row in csv.DictReader(queries_file)]
    # The number makes every query new, so that the app cannot answer from its cache.
    run = time.time_ns()
    queries = (f"{text} {run + number}" for number, text in enumerate(itertools.cycle(texts)))
    seconds: list[float] = []
    errors: list[str] = []
    limits = httpx.Limits(max_connections=users)
    async with httpx.AsyncClient(base_url=url, timeout=60, limits=limits) as client:
        started = time.perf_counter()
        await asyncio.gather(
            *(search_until(client, queries, started + duration, seconds, errors) for _ in range(users))
        )
        elapsed = time.perf_counter() - started
    for error in errors[:3]:
        print(error)
    p50, p95 = np.percentile(seconds, [50, 95]) if seconds else (np.nan, np.nan)
    row = f"{users} | {len(seconds) / elapsed:.1f} | {p50:.2f} s | {p95:.2f} s | {len(errors)}"
    return row, len(errors)


def main() -> None:
    """Measure searches per second with more and more simultaneous users.

    The server must run with RATE_LIMIT_ENABLED=false.
    """
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--url", default="http://localhost:8001")
    parser.add_argument("--users", type=int, nargs="+", default=[1, 10, 50])
    parser.add_argument("--duration", type=float, default=15, help="seconds for each user count")
    parser.add_argument("--label", default="tebei", help="first column of the table")
    args = parser.parse_args()
    print("| Setup | Users | Searches/s | p50 | p95 | Errors |\n|---|---|---|---|---|---|")
    failed = 0
    for users in args.users:
        row, errors = asyncio.run(measure(args.url, users, args.duration))
        print(f"| {args.label} | {row} |", flush=True)
        failed += errors
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
