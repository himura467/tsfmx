#!/usr/bin/env python3
"""Hyperparameter tuning for a published text-fusion baseline with W&B Sweeps."""

import argparse
import math
from pathlib import Path
from typing import Any

import torch
import wandb
from torch import nn
from torch.optim import AdamW
from torch.utils.data import ConcatDataset

from examples.baselines.builders import BASELINES, BaselineCheckpoint, BaselineName, build_baseline
from examples.baselines.models import BaselineForecaster
from examples.time_mmd.configs.forecast import ForecastConfig
from examples.time_mmd.configs.model import ModelConfig
from tsfmx.data.collate import multimodal_collate_fn
from tsfmx.data.loader import build_dataloader
from tsfmx.data.splits import DomainSpec, load_split_dataset
from tsfmx.evaluator import MultimodalEvaluator
from tsfmx.optimization import get_cosine_schedule_with_warmup, get_linear_schedule_with_warmup
from tsfmx.types import PreprocessedSample
from tsfmx.utils.device import resolve_device
from tsfmx.utils.logging import setup_logger
from tsfmx.utils.seed import set_seed
from tsfmx.utils.yaml import load_yaml

_logger = setup_logger()

_SCHEDULES = {"linear": get_linear_schedule_with_warmup, "cosine": get_cosine_schedule_with_warmup}

_EVAL_BATCH_SIZE = 128

#: Gradient clipping threshold, the `TrainingArguments` default the tsfmx sweeps train with.
_MAX_GRAD_NORM = 1.0


def _parse_args() -> argparse.Namespace:
    """Parse command line arguments.

    Returns:
        Parsed namespace.
    """
    parser = argparse.ArgumentParser(description="Run a W&B Sweeps hyperparameter search for a baseline.")

    parser.add_argument("--baseline", type=str, choices=BASELINES, required=True)
    parser.add_argument("--sweep-id", type=str, help="Existing W&B sweep ID to join.")
    parser.add_argument("--sweep-config", type=str, help="Path to a W&B sweep YAML config file.")
    parser.add_argument("--count", type=int, help="Number of sweep runs for the agent to execute.")
    parser.add_argument("--model-config", type=str, help="Path to the model config the cache was built with.")
    parser.add_argument("--forecast-config", type=str, help="Path to a forecast config YAML file.")
    parser.add_argument(
        "--augment",
        nargs="*",
        choices=["train", "val"],
        default=["train"],
        help="Splits to load from augmented cache.",
    )
    parser.add_argument(
        "--cache-dir", type=str, default="data/cache", help="Directory with pre-computed cached datasets."
    )
    parser.add_argument("--best-checkpoint-dir", type=str, required=True)
    parser.add_argument(
        "--keep-best-val-loss",
        action="store_true",
        help="Retain the cross-trial checkpoint with the lowest val_loss as best_val_loss.pt.",
    )
    parser.add_argument("--seed", type=int, help="Random seed for reproducibility.")
    parser.add_argument("--dataset", type=str, default="fidel_ts", help="Name the cache was built under.")
    parser.add_argument("--entities", type=str, nargs="+", required=True, help="Entities to train on.")

    return parser.parse_args()


def train_baseline(
    model: BaselineForecaster,
    config: Any,
    train_dataset: ConcatDataset[PreprocessedSample],
    val_dataset: ConcatDataset[PreprocessedSample],
    device: torch.device,
    run: wandb.Run,
) -> tuple[float, int, dict[str, torch.Tensor]]:
    """Train a baseline as `MultimodalTrainer` trains tsfmx: AdamW on MSE, keeping the best epoch.

    Args:
        model: Baseline to train, on device.
        config: Trial hyperparameters, as attributes named in the sweep config.
        train_dataset: Training split.
        val_dataset: Validation split.
        device: Device to train on.
        run: W&B run to log to.

    Returns:
        Tuple of (lowest validation MSE, its epoch, the weights at that epoch).
    """
    train_loader = build_dataloader(train_dataset, config.batch_size, multimodal_collate_fn, device, shuffle=True)
    val_loader = build_dataloader(val_dataset, _EVAL_BATCH_SIZE, multimodal_collate_fn, device)
    evaluator = MultimodalEvaluator(model, device)
    optimizer = AdamW(model.parameter_groups(config.learning_rate), weight_decay=config.weight_decay)
    num_steps = config.num_epochs * len(train_loader)
    scheduler = _SCHEDULES[config.lr_scheduler_type](optimizer, math.ceil(num_steps * config.warmup_steps), num_steps)

    best_val_loss, best_epoch, best_state = math.inf, -1, {}
    for epoch in range(config.num_epochs):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            forecast, _, horizon = model.forecast(batch, device)
            loss = nn.functional.mse_loss(forecast, horizon)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), _MAX_GRAD_NORM)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()

        val_loss = evaluator.evaluate(val_loader)["mse"]
        run.log({"train/loss": total_loss / len(train_loader), "val/loss": val_loss}, step=epoch)
        _logger.info("Epoch %d: val_loss=%.6f", epoch, val_loss)
        if val_loss < best_val_loss:
            best_val_loss, best_epoch = val_loss, epoch
            best_state = {name: tensor.cpu().clone() for name, tensor in model.state_dict().items()}

    return best_val_loss, best_epoch, best_state


def main() -> int:
    """Entry point: load the training and validation splits and start the W&B agent.

    The test split is left to scripts/eval_tsfmx_checkpoint.py, so that no trial sees it.

    Returns:
        Exit code. 0 on success, 1 if neither --sweep-id nor --sweep-config is provided.
    """
    args = _parse_args()
    if not args.sweep_id and not args.sweep_config:
        _logger.error("Either --sweep-id or --sweep-config must be provided.")
        return 1
    baseline: BaselineName = args.baseline
    model_config = ModelConfig.from_yaml(Path(args.model_config)) if args.model_config else ModelConfig()
    forecast_config = ForecastConfig.from_yaml(Path(args.forecast_config)) if args.forecast_config else ForecastConfig()

    if args.seed is not None:
        set_seed(args.seed)

    device = resolve_device()
    _logger.info("Using device: %s", device)

    def load_split(split: str) -> ConcatDataset[PreprocessedSample]:
        return load_split_dataset(
            dataset_name=args.dataset,
            domain_specs=[DomainSpec(name=f"{e}_{split}", augment=split in args.augment) for e in args.entities],
            text_encoder_type=model_config.fusion.text_encoder_type,
            patch_len=model_config.adapter.patch_len,
            context_len=forecast_config.context_len,
            horizon_len=forecast_config.horizon_len,
            cache_dir=Path(args.cache_dir),
            mode="fusion",
        )

    train_dataset, val_dataset = load_split("train"), load_split("val")

    project = f"baseline-{baseline}"
    best_checkpoint_dir = Path(args.best_checkpoint_dir)
    best_checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_val_loss = math.inf

    def run_trial() -> None:
        """Train one sweep trial and keep its checkpoint if it is the best so far."""
        nonlocal best_val_loss
        with wandb.init(project=project) as run:
            model = build_baseline(baseline, model_config.fusion.text_embedding_dims, forecast_config).to(device)
            val_loss, epoch, state = train_baseline(model, run.config, train_dataset, val_dataset, device, run)
            run.log({"val/best_loss": val_loss})
            if args.keep_best_val_loss and val_loss < best_val_loss:
                best_val_loss = val_loss
                checkpoint = BaselineCheckpoint(
                    baseline=baseline, epoch=epoch, best_val_loss=val_loss, state_dict=state
                )
                torch.save(checkpoint, best_checkpoint_dir / "best_val_loss.pt")
                _logger.info("New best checkpoint (val_loss=%.6f, epoch %d)", val_loss, epoch)

    sweep_id = args.sweep_id or wandb.sweep(sweep=load_yaml(Path(args.sweep_config)), project=project)
    wandb.agent(sweep_id, function=run_trial, project=project, count=args.count)
    return 0


if __name__ == "__main__":
    exit(main())
