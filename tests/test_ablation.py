"""Tests for text ablations."""

from datetime import datetime, timedelta

import numpy as np

from tsfmx.ablation import TextAblatedDataset
from tsfmx.types import PreprocessedSample


def test_time_matched_shuffle_swaps_text_within_month_and_hour() -> None:
    """Every sample receives another sample's text from its own month and hour of day."""
    times = [datetime(2024, 1, 1) + timedelta(hours=8 * i) for i in range(180)]
    samples = [
        PreprocessedSample(
            context=np.zeros(1, dtype=np.float32),
            horizon=np.zeros(1, dtype=np.float32),
            text_embeddings=np.array([[i]], dtype=np.float32),
            metadata={"prediction_time": str(time)},
        )
        for i, time in enumerate(times)
    ]

    ablated = TextAblatedDataset(samples, "time_matched_shuffle")  # ty: ignore[invalid-argument-type]
    donors = [int(ablated[i]["text_embeddings"].item()) for i in range(len(samples))]

    assert sorted(donors) == list(range(len(samples)))
    assert all(donor != i for i, donor in enumerate(donors))
    assert all((times[d].month, times[d].hour) == (t.month, t.hour) for d, t in zip(donors, times))
