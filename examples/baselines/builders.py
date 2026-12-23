"""Construction of baselines, and of whichever forecaster a checkpoint holds."""

from pathlib import Path
from typing import Any, Literal, TypedDict, get_args

import torch
from transformers import GPT2Config, GPT2Model

from examples.baselines.models import BaselineForecaster, Fiats, Gpt4Mts, Tats
from examples.time_mmd.builders import build_decoder
from examples.time_mmd.configs.forecast import ForecastConfig
from examples.time_mmd.configs.model import ModelConfig
from tsfmx.decoder import MultimodalDecoder
from tsfmx.types import TrainingMode

BaselineName = Literal["fiats", "tats", "gpt4mts"]

BASELINES: tuple[BaselineName, ...] = get_args(BaselineName)

#: GPT-2 layers GPT4MTS keeps, out of 12.
_GPT2_LAYERS = 6


class BaselineCheckpoint(TypedDict):
    """Checkpoint of a trained baseline."""

    baseline: BaselineName
    epoch: int
    best_val_loss: float
    state_dict: dict[str, Any]


def build_baseline(
    name: BaselineName, text_dims: int, forecast_config: ForecastConfig, pretrained: bool = True
) -> BaselineForecaster:
    """Build a baseline at its published size.

    Args:
        name: Baseline to build.
        text_dims: Dimension of the text embeddings.
        forecast_config: Context and horizon lengths.
        pretrained: Whether GPT4MTS starts from the published GPT-2. False when a checkpoint is
            about to supply the weights.

    Returns:
        The baseline, on CPU.
    """
    lengths = (text_dims, forecast_config.context_len, forecast_config.horizon_len)
    match name:
        case "fiats":
            return Fiats(*lengths)
        case "tats":
            return Tats(*lengths)
        case "gpt4mts":
            if pretrained:
                gpt2 = GPT2Model.from_pretrained("openai-community/gpt2", n_layer=_GPT2_LAYERS)
            else:
                config = GPT2Config()
                config.n_layer = _GPT2_LAYERS
                gpt2 = GPT2Model(config)
            return Gpt4Mts(gpt2, *lengths)


def load_forecaster(
    path: Path, model_config: ModelConfig, forecast_config: ForecastConfig, device: torch.device
) -> tuple[MultimodalDecoder | BaselineForecaster, TrainingMode, bool]:
    """Load the forecaster a checkpoint holds, tsfmx's own or a baseline.

    Args:
        path: Path to a .pt checkpoint file.
        model_config: Configuration of the tsfmx decoder, which also gives the text dimension.
        forecast_config: Context and horizon lengths.
        device: Device to load the forecaster onto.

    Returns:
        Tuple of (forecaster in evaluation mode, training mode, whether it reads token embeddings).
        A baseline reports 'fusion', the mode whose batches carry text embeddings.
    """
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if "baseline" in checkpoint:
        baseline = build_baseline(
            checkpoint["baseline"], model_config.fusion.text_embedding_dims, forecast_config, pretrained=False
        )
        baseline.load_state_dict(checkpoint["state_dict"])
        return baseline.to(device).eval(), "fusion", False

    decoder = build_decoder(model_config, device)
    mode = decoder.load_checkpoint(path)
    return decoder.eval(), mode, decoder.config.fusion_type == "cross_attention"
