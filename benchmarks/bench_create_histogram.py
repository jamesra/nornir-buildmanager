"""Micro-benchmark for PruneObj.CreateHistogram (category 17).

Times the call with Histogram.Save patched out so the disk write does not hide the cost
of the score-dict handling at the start of CreateHistogram. Sizes: 5k, 50k and 500k
scores (a section's tiles run to a few thousand; 500k bounds the large case).
"""

from __future__ import annotations

import random
from unittest import mock

import pyperf
from nornir_shared.histogram import Histogram

from nornir_buildmanager.operations.pruneobj import PruneObj


def _bench_case(runner: pyperf.Runner, count: int) -> None:
    rng = random.Random(count)
    scores = {f"{i:07d}.png": rng.uniform(0.0, 100.0) for i in range(count)}

    def worker() -> None:
        with mock.patch.object(Histogram, "Save"):
            PruneObj.CreateHistogram(scores, "unused.xml")

    runner.bench_func(f"create_histogram_n{count}", worker)


def main() -> None:
    runner = pyperf.Runner()
    for count in (5000, 50000, 500000):
        _bench_case(runner, count)


if __name__ == "__main__":
    main()
