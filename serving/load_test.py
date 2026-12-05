"""Profile a single local HTTP worker with independent concurrent client loops."""

import argparse
import asyncio
import json
import time

import httpx
import numpy as np

from serving.benchmark import _payloads, export_test_partition
from src.config import REPORT_DIR


async def measure(url, count, records):
    async with httpx.AsyncClient(
        base_url=url,
        trust_env=False,
        timeout=90,
        limits=httpx.Limits(max_connections=count, max_keepalive_connections=count),
    ) as client:

        async def request(row):
            start = time.perf_counter()
            try:
                response = await client.post("/predict", json=row)
                valid = (
                    response.status_code == 200 and response.json()["scorer"] == "model"
                )
            except httpx.HTTPError:
                valid = False
            return (time.perf_counter() - start) * 1000, valid

        await asyncio.gather(*(request(row) for row in records[:count]))

        async def worker(rows):
            return [await request(row) for row in rows]

        start = time.perf_counter()
        groups = await asyncio.gather(
            *(worker(records[i::count]) for i in range(count))
        )
        elapsed = time.perf_counter() - start
        times, ok = zip(*(item for group in groups for item in group))
        return dict(
            clients=count,
            requests=len(times),
            errors=len(ok) - sum(ok),
            successful_rps=sum(ok) / elapsed,
            **dict(zip(("p50", "p95", "p99"), np.percentile(times, [50, 95, 99]))),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    args = parser.parse_args()
    records = _payloads(export_test_partition(), 500)
    results = [asyncio.run(measure(args.url, n, records)) for n in (10, 25, 50)]
    (REPORT_DIR / "concurrent.json").write_text(json.dumps(results, indent=2))
