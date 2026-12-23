"""Evaluator for multimodal forecasters."""

from typing import Any, Protocol

import torch
from torch.utils.data import DataLoader

from tsfmx.types import Batch, EvaluationMetrics


class Forecaster(Protocol):
    """What the evaluator needs of a model, which `MultimodalDecoder` provides."""

    def eval(self) -> Any:
        """Switch to evaluation mode."""

    def forecast(self, batch: Batch, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (forecast, context, horizon) for a batch, all on device."""
        ...


class MultimodalEvaluator:
    """Computes evaluation metrics for a multimodal forecaster.

    Passes `text_embeddings` to the model when present in a batch; otherwise evaluates without text.
    """

    def __init__(self, model: Forecaster, device: torch.device) -> None:
        """Initialize MultimodalEvaluator.

        Args:
            model: Forecaster to evaluate.
            device: Device to run inference on.
        """
        self.model = model
        self.device = device

    def evaluate(self, dataloader: DataLoader[Batch]) -> EvaluationMetrics:
        """Evaluate the model on the given dataloader and return aggregated metrics.

        Args:
            dataloader: DataLoader providing batches of preprocessed samples.

        Returns:
            EvaluationMetrics with mse and mae computed over all samples.

        Raises:
            RuntimeError: If the evaluation dataset is empty.
        """
        self.model.eval()

        total_mse = 0.0
        total_mae = 0.0
        num_samples = 0

        with torch.no_grad():
            for batch in dataloader:
                forecast, context, horizon = self.model.forecast(batch, self.device)
                mse = torch.mean((forecast - horizon) ** 2)
                mae = torch.mean(torch.abs(forecast - horizon))
                total_mse += mse.item() * context.size(0)
                total_mae += mae.item() * context.size(0)
                num_samples += context.size(0)

        if num_samples == 0:
            raise RuntimeError("Evaluation dataset is empty.")

        return EvaluationMetrics(
            mse=total_mse / num_samples,
            mae=total_mae / num_samples,
        )
