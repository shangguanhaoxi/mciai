import torch
from torch import nn

from model_utils import find_language_linear_targets, freeze_base_and_enable_inputs


class ToyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.language_model = nn.Module()
        self.model.language_model.layers = nn.ModuleList([
            nn.ModuleDict({
                "self_attn": nn.ModuleDict({
                    "q_proj": nn.Linear(8, 8),
                    "k_proj": nn.Linear(8, 8),
                }),
                "mlp": nn.ModuleDict({
                    "up_proj": nn.Linear(8, 16),
                    "down_proj": nn.Linear(16, 8),
                }),
            })
        ])
        self.model.vision_tower = nn.Module()
        self.model.vision_tower.proj = nn.Linear(8, 8)
        self.model.multi_modal_projector = nn.Linear(8, 8)
        self.lm_head = nn.Linear(8, 10)
        self.config = type("Config", (), {"use_cache": True})()

    def enable_input_require_grads(self):
        self.input_grads_enabled = True


def test_lora_targets_are_language_linear_modules_only():
    model = ToyModel()
    targets = find_language_linear_targets(model)
    assert any(name.endswith("q_proj") for name in targets)
    assert any(name.endswith("k_proj") for name in targets)
    assert any(name.endswith("up_proj") for name in targets)
    assert any(name.endswith("down_proj") for name in targets)
    assert not any("vision_tower" in name for name in targets)
    assert not any("multi_modal_projector" in name for name in targets)
    assert not any(name.endswith("lm_head") for name in targets)


def test_freeze_base_and_enable_inputs():
    model = ToyModel()
    freeze_base_and_enable_inputs(model)
    assert all(not parameter.requires_grad for parameter in model.parameters())
    assert model.config.use_cache is False
    assert model.input_grads_enabled is True
