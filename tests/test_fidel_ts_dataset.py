"""Tests for the Fidel-TS dataset loader."""

import json
from pathlib import Path

import pandas as pd
import pytest

from examples.fidel_ts.data.fidel_ts_dataset import FidelTsDataset, TextSource


def test_patches_take_latest_report_on_local_clock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Each patch takes the last report issued by its end, across a daylight saving change."""
    times = ["2024-03-31 01:00:00+01:00", "2024-03-31 03:00:00+02:00", "2024-03-31 04:00:00+02:00"]
    frame = pd.DataFrame({"time": times, "power": [0.0, 1.0, 2.0]})
    # Parquet support is an optional extra.
    monkeypatch.setattr(pd, "read_parquet", lambda _: frame)
    (tmp_path / "time_series").mkdir()
    (tmp_path / "time_series" / "wind.parquet").touch()
    reports = {"202403310000": {"": "a"}, "202403310300": {"": "b"}, "202403310400": {"": "c"}}
    (tmp_path / "forecast.json").write_text(json.dumps(reports))

    dataset = FidelTsDataset(
        data_dir=tmp_path,
        entity="wind",
        target_column="power",
        text_sources=[TextSource(name="Forecast", path="forecast.json")],
        patch_len=1,
        context_len=2,
        horizon_len=1,
        timestamp_column="time",
    )

    assert [sample["patched_texts"] for sample in dataset] == [[["Forecast: a"], ["Forecast: b"]]]
