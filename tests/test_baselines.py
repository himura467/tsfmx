"""Tests for the text-fusion baselines."""

from pathlib import Path

import pytest
import torch

from examples.baselines.builders import BASELINES, BaselineCheckpoint, BaselineName, build_baseline, load_forecaster
from examples.baselines.models import Fiats
from examples.time_mmd.configs.forecast import ForecastConfig
from examples.time_mmd.configs.model import ModelConfig

_TEXT_DIMS = ModelConfig().fusion.text_embedding_dims
_FORECAST_CONFIG = ForecastConfig()


@pytest.fixture
def inputs() -> tuple[torch.Tensor, torch.Tensor]:
    """A batch of contexts with one text embedding for each of two patches."""
    torch.manual_seed(0)
    return torch.randn(2, _FORECAST_CONFIG.context_len), torch.randn(2, 2, _TEXT_DIMS)


@pytest.mark.parametrize("name", BASELINES)
def test_optimizer_covers_the_parameters_the_forecast_uses(
    name: BaselineName, inputs: tuple[torch.Tensor, torch.Tensor]
) -> None:
    """The forecast covers the horizon, and it reaches every trainable parameter and the latest text."""
    model = build_baseline(name, _TEXT_DIMS, _FORECAST_CONFIG, pretrained=False)
    context, text = inputs
    forecast = model(context, text.requires_grad_())
    assert forecast.shape == (2, _FORECAST_CONFIG.horizon_len)

    forecast.square().sum().backward()
    grouped = [p for group in model.parameter_groups(learning_rate=1.0) for p in group["params"]]
    assert {id(p) for p in grouped} == {id(p) for p in model.parameters() if p.requires_grad}
    assert all(p.grad is not None for p in grouped)
    assert text.grad is not None and text.grad[:, -1].any()


def test_fiats_reads_only_the_report_at_the_forecast_origin(inputs: tuple[torch.Tensor, torch.Tensor]) -> None:
    """Changing the last patch's text moves the forecast; changing an earlier one does not."""
    model = build_baseline("fiats", _TEXT_DIMS, _FORECAST_CONFIG).eval()
    context, text = inputs
    other = text.flip(0)
    forecast = model(context, text)
    torch.testing.assert_close(model(context, torch.stack([other[:, 0], text[:, 1]], dim=1)), forecast)
    assert not torch.allclose(model(context, torch.stack([text[:, 0], other[:, 1]], dim=1)), forecast)


def test_fiats_averages_overlapping_patches() -> None:
    """Positions covered by two patches take their mean, the rest the value of their only patch."""
    model = Fiats(text_dims=4, context_len=4, horizon_len=6, patch_len=4, stride=2)
    patches = torch.tensor([[1.0, 3.0]]).expand(1, 4, 2)
    assert model._average_overlaps(patches).tolist() == [[1, 1, 2, 2, 3, 3]]


def test_gpt4mts_trains_only_norms_and_positions_of_gpt2() -> None:
    """The attention and feedforward weights of GPT-2 stay frozen."""
    model = build_baseline("gpt4mts", _TEXT_DIMS, _FORECAST_CONFIG, pretrained=False)
    trained = {name for name, p in model.named_parameters() if name.startswith("gpt2.") and p.requires_grad}
    assert {name.split(".")[-2] for name in trained} == {"wpe", "ln_1", "ln_2", "ln_f"}


@pytest.mark.parametrize("name", BASELINES)
def test_checkpoint_restores_the_forecast(
    name: BaselineName, inputs: tuple[torch.Tensor, torch.Tensor], tmp_path: Path
) -> None:
    """A saved baseline is recognized and forecasts as it did before saving."""
    model = build_baseline(name, _TEXT_DIMS, _FORECAST_CONFIG, pretrained=False).eval()
    path = tmp_path / "checkpoint.pt"
    torch.save(BaselineCheckpoint(baseline=name, epoch=0, best_val_loss=0.0, state_dict=model.state_dict()), path)

    loaded, mode, text_tokens = load_forecaster(path, ModelConfig(), _FORECAST_CONFIG, torch.device("cpu"))
    assert (mode, text_tokens) == ("fusion", False)
    torch.testing.assert_close(loaded(*inputs), model(*inputs))
