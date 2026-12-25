"""Tests for the text fusion heads."""

import pytest
import torch
from torch import nn

from tsfmx.fusion import MultimodalFusion


@pytest.mark.parametrize(("setter", "expected"), [("set_text_mean", 2.0), ("set_constant_text", 1.0)])
def test_withheld_text_adds_nothing(setter: str, expected: float) -> None:
    """Centering and constant text transform the text that is present and leave withheld text at zero."""
    fusion = MultimodalFusion(ts_embedding_dims=1, text_embedding_dims=1)
    for weight in fusion.parameters():
        nn.init.ones_(weight)
    getattr(fusion, setter)(torch.tensor([1.0]))

    withheld, present = fusion(torch.zeros(2, 1, 1), torch.tensor([[[0.0]], [[3.0]]])).flatten().tolist()

    assert withheld == 0.0
    assert present == expected
