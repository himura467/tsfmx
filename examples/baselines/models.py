"""FIATS, TaTS and GPT4MTS, reimplemented to forecast from tsfmx's cached samples.

Each follows its official implementation, at the sizes published there, with the same departures so
that the methods differ in how they use text and not in what they are given:

- Text is the cached embedding of the report in force at each context patch, for every method.
- The official instance normalization is dropped, because cached windows are already z-scored on
  their context.

Official implementations:
    FIATS: https://github.com/VEWOXIC/TGTSF
    TaTS: https://github.com/iDEA-iSAIL-Lab-UIUC/TaTS
    GPT4MTS: https://github.com/Flora-jia-jfr/GPT4MTS-Prompt-based-Large-Language-Model-for-Multimodal-Time-series-Forecasting
"""

import math
from abc import ABC, abstractmethod
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from transformers import GPT2Model
from typing_extensions import override

from tsfmx.types import Batch


class BaselineForecaster(nn.Module, ABC):
    """Forecaster reading a context window and one text embedding per context patch."""

    @override
    @abstractmethod
    def forward(self, context: torch.Tensor, text: torch.Tensor) -> torch.Tensor:
        """Forecast the horizon.

        Args:
            context: Context values (batch_size, context_len).
            text: Text embeddings (batch_size, num_patches, text_dims).

        Returns:
            Point forecast (batch_size, horizon_len).
        """

    def parameter_groups(self, learning_rate: float) -> list[dict[str, Any]]:
        """Return the trainable parameters as optimizer groups.

        Args:
            learning_rate: Learning rate of the forecasting backbone.

        Returns:
            Parameter groups for a torch optimizer.
        """
        return [{"params": [p for p in self.parameters() if p.requires_grad], "lr": learning_rate}]

    def forecast(self, batch: Batch, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run inference on a single batch, as `MultimodalDecoder.forecast` does.

        Args:
            batch: A collated batch with text embeddings.
            device: Device to move tensors onto.

        Returns:
            Tuple of (forecast, context, horizon), all on device.
        """
        context = batch["context"].to(device)
        return self(context, batch["text_embeddings"].to(device)), context, batch["horizon"].to(device)


def _transformer_decoder(dims: int, num_heads: int, num_layers: int, dropout: float) -> nn.TransformerDecoder:
    """Build the pre-norm decoder stack that FIATS uses for each of its attention blocks."""
    layer = nn.TransformerDecoderLayer(
        dims, num_heads, dims * 4, dropout, activation="gelu", batch_first=True, norm_first=True
    )
    return nn.TransformerDecoder(layer, num_layers, norm=nn.LayerNorm(dims))


class Fiats(BaselineForecaster):
    """FIATS: text placed on the horizon queries the encoded context.

    The official code gives each horizon position the latest report before that position, which can
    postdate the forecast origin. Here every position reads the report in force at the origin, the
    last one the other methods see. The official channel description, which queries the reports, is
    a learned vector: an embedded description would tell this method alone which series it forecasts.

    Args:
        text_dims: Dimension of the text embeddings, which the model works in throughout.
        context_len: Length of context.
        horizon_len: Length of horizon.
        patch_len: Length of the context and forecast patches.
        stride: Distance between patch starts. Overlapping forecasts are averaged.
        num_heads: Attention heads.
        num_layers: Layers of each attention block.
        dropout: Dropout probability of the context and report encoders.
    """

    def __init__(
        self,
        text_dims: int,
        context_len: int,
        horizon_len: int,
        patch_len: int = 6,
        stride: int = 3,
        num_heads: int = 4,
        num_layers: int = 3,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.horizon_len = horizon_len
        self.patch_len = patch_len
        self.stride = stride
        num_context_patches = (context_len - patch_len) // stride + 1
        num_forecast_patches = math.ceil(horizon_len / stride)

        self.patch_embedding = nn.Linear(patch_len, text_dims)
        self.context_position = nn.Parameter(torch.empty(num_context_patches, text_dims))
        context_layer = nn.TransformerEncoderLayer(
            text_dims, num_heads, text_dims * 4, dropout, activation="gelu", batch_first=True, norm_first=True
        )
        self.context_encoder = nn.TransformerEncoder(
            context_layer, num_layers, norm=nn.LayerNorm(text_dims), enable_nested_tensor=False
        )

        self.channel_query = nn.Parameter(torch.empty(1, text_dims))
        self.report_encoder = _transformer_decoder(text_dims, num_heads, num_layers, dropout)
        self.forecast_position = nn.Parameter(torch.empty(num_forecast_patches, text_dims))
        self.dropout = nn.Dropout(dropout)

        self.cross_mixer = _transformer_decoder(text_dims, num_heads, num_layers, dropout=0.0)
        self.self_mixer = _transformer_decoder(text_dims, num_heads, num_layers, dropout=0.0)
        self.head = nn.Linear(text_dims, patch_len)

        for block in (self.context_encoder, self.report_encoder, self.cross_mixer, self.self_mixer):
            for parameter in block.parameters():
                if parameter.dim() > 1:
                    nn.init.xavier_uniform_(parameter)
        for vector in (self.context_position, self.channel_query, self.forecast_position):
            nn.init.uniform_(vector, -0.02, 0.02)

    @override
    def forward(self, context: torch.Tensor, text: torch.Tensor) -> torch.Tensor:
        patches = self.patch_embedding(context.unfold(-1, self.patch_len, self.stride))
        encoded_context = self.context_encoder(self.dropout(patches + self.context_position))

        report = self.report_encoder(self.channel_query.expand(len(text), -1, -1), text[:, -1:])
        queries = self.dropout(report + self.forecast_position)

        mixed = self.cross_mixer(queries, encoded_context)
        forecast_patches = self.head(self.self_mixer(mixed, mixed)).transpose(1, 2)
        return self._average_overlaps(forecast_patches)[:, : self.horizon_len]

    def _average_overlaps(self, patches: torch.Tensor) -> torch.Tensor:
        """Merge strided patches into one sequence, averaging where they overlap.

        Args:
            patches: Patches (batch_size, patch_len, num_patches).

        Returns:
            Sequence (batch_size, (num_patches - 1) * stride + patch_len).
        """
        length = (patches.shape[-1] - 1) * self.stride + self.patch_len

        def overlap_add(x: torch.Tensor) -> torch.Tensor:
            return F.fold(x, (1, length), (1, self.patch_len), stride=(1, self.stride)).flatten(1)

        return overlap_add(patches) / overlap_add(torch.ones_like(patches))


class Tats(BaselineForecaster):
    """TaTS: reduced text embeddings join the series as extra variates of an iTransformer.

    The official iTransformer also z-scores the text variates over the window, which would zero
    them whenever one report covers the whole window; they are passed as they are. The official
    blend with a historical average is left out, as no other method is given one.

    Args:
        text_dims: Dimension of the text embeddings.
        context_len: Length of context.
        horizon_len: Length of horizon.
        num_text_variates: Variates each text embedding is reduced to.
        model_dims: Dimension of the variate tokens.
        feedforward_dims: Hidden dimension of the feedforward layers.
        num_heads: Attention heads.
        num_layers: Encoder layers.
        dropout: Dropout probability of the backbone.
        text_dropout: Dropout probability of the text variates.
    """

    #: Ratio of the official text MLP learning rate (1e-2) to the backbone's (1e-4).
    _TEXT_LEARNING_RATE_RATIO = 100

    def __init__(
        self,
        text_dims: int,
        context_len: int,
        horizon_len: int,
        num_text_variates: int = 12,
        model_dims: int = 512,
        feedforward_dims: int = 2048,
        num_heads: int = 8,
        num_layers: int = 2,
        dropout: float = 0.1,
        text_dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.text_mlp = nn.Sequential(
            nn.Linear(text_dims, text_dims // 8),
            nn.ReLU(),
            nn.Linear(text_dims // 8, num_text_variates),
            nn.ReLU(),
            nn.Dropout(text_dropout),
        )
        layer = nn.TransformerEncoderLayer(
            model_dims, num_heads, feedforward_dims, dropout, activation="gelu", batch_first=True
        )
        self.backbone = nn.Sequential(
            nn.Linear(context_len, model_dims),
            nn.Dropout(dropout),
            nn.TransformerEncoder(layer, num_layers, norm=nn.LayerNorm(model_dims)),
        )
        self.head = nn.Linear(model_dims, horizon_len)

    @override
    def parameter_groups(self, learning_rate: float) -> list[dict[str, Any]]:
        return [
            {"params": [*self.backbone.parameters(), *self.head.parameters()], "lr": learning_rate},
            {"params": list(self.text_mlp.parameters()), "lr": learning_rate * self._TEXT_LEARNING_RATE_RATIO},
        ]

    @override
    def forward(self, context: torch.Tensor, text: torch.Tensor) -> torch.Tensor:
        steps_per_text = context.shape[1] // text.shape[1]
        text_variates = self.text_mlp(text).transpose(1, 2).repeat_interleave(steps_per_text, dim=-1)
        variates = torch.cat([context.unsqueeze(1), text_variates], dim=1)
        return self.head(self.backbone(variates)[:, 0])


class Gpt4Mts(BaselineForecaster):
    """GPT4MTS: text embeddings are soft prompts before the series patches in a mostly frozen GPT-2.

    Only GPT-2's layer norms and position embeddings are trained, along with the projections.

    Args:
        gpt2: GPT-2 to forecast with.
        text_dims: Dimension of the text embeddings.
        context_len: Length of context.
        horizon_len: Length of horizon.
        patch_len: Length of the series patches.
        stride: Distance between patch starts, and length of the padding that repeats the last value.
    """

    def __init__(
        self,
        gpt2: GPT2Model,
        text_dims: int,
        context_len: int,
        horizon_len: int,
        patch_len: int = 6,
        stride: int = 3,
    ) -> None:
        super().__init__()
        self.patch_len = patch_len
        self.stride = stride
        self.num_patches = (context_len + stride - patch_len) // stride + 1

        self.gpt2 = gpt2
        for name, parameter in gpt2.named_parameters():
            parameter.requires_grad = "ln" in name or "wpe" in name
        dims = gpt2.config.n_embd
        self.patch_embedding = nn.Linear(patch_len, dims)
        self.prompt = nn.Sequential(nn.Linear(text_dims, dims), nn.ReLU())
        self.head = nn.Linear(dims * self.num_patches, horizon_len)

    @override
    def forward(self, context: torch.Tensor, text: torch.Tensor) -> torch.Tensor:
        padded = F.pad(context, (0, self.stride), mode="replicate")
        patches = self.patch_embedding(padded.unfold(-1, self.patch_len, self.stride))
        hidden = self.gpt2(inputs_embeds=torch.cat([self.prompt(text), patches], dim=1)).last_hidden_state
        return self.head(hidden[:, -self.num_patches :].flatten(1))
