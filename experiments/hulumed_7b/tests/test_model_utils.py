import torch
from torch import nn

from model_utils import assert_lora_scope, find_decoder_linear_targets, freeze_base_model


class ToyCore(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([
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
        self.vision_encoder = nn.Module()
        self.vision_encoder.proj = nn.Linear(8, 8)
        self.mm_projector = nn.Linear(8, 8)

    def get_vision_encoder(self):
        return self.vision_encoder

    def get_mm_projector(self):
        return self.mm_projector


class ToyHuluModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = ToyCore()
        self.lm_head = nn.Linear(8, 16)
        self.config = type("Config", (), {"use_cache": True})()

    def get_model(self):
        return self.model

    def enable_input_require_grads(self):
        self.input_grads_enabled = True


def test_targets_include_all_decoder_linears_only():
    model = ToyHuluModel()
    targets = find_decoder_linear_targets(model)
    assert "model.layers.0.self_attn.q_proj" in targets
    assert "model.layers.0.self_attn.k_proj" in targets
    assert "model.layers.0.mlp.up_proj" in targets
    assert "model.layers.0.mlp.down_proj" in targets
    assert not any("vision_encoder" in name for name in targets)
    assert not any("mm_projector" in name for name in targets)
    assert not any(name.endswith("lm_head") for name in targets)


def test_freeze_base_model_freezes_all_parameters():
    model = ToyHuluModel()
    freeze_base_model(model)
    assert all(not parameter.requires_grad for parameter in model.parameters())
    assert model.config.use_cache is False
    assert model.input_grads_enabled is True


def test_lora_scope_assertion_rejects_trainable_visual_parameters():
    model = ToyHuluModel()
    model.requires_grad_(False)
    model.model.vision_encoder.proj.weight.requires_grad_(True)
    try:
        assert_lora_scope(model)
    except RuntimeError as exc:
        assert "Unexpected trainable" in str(exc) or "Vision/projector" in str(exc)
    else:
        raise AssertionError("Expected the visual trainable parameter check to fail.")
