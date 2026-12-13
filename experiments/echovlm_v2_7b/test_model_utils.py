import torch
from torch import nn
from model_utils import find_language_linear_targets


class ToyVisionLanguageModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.language_model = nn.Module()
        self.language_model.q_proj = nn.Linear(8, 8)
        self.language_model.mlp = nn.Sequential(nn.Linear(8, 16), nn.Linear(16, 8))
        self.visual = nn.Module()
        self.visual.proj = nn.Linear(8, 8)
        self.lm_head = nn.Linear(8, 4)


def test_only_language_linear_layers_are_selected():
    targets = find_language_linear_targets(ToyVisionLanguageModel())
    assert "language_model.q_proj" in targets
    assert "language_model.mlp.0" in targets
    assert "language_model.mlp.1" in targets
    assert not any("visual" in name for name in targets)
    assert not any(name.endswith("lm_head") for name in targets)
