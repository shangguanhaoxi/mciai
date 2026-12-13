import json
from pathlib import Path


def test_hulumed_config_matches_echo_comparison_protocol():
    config_path = Path(__file__).resolve().parents[1] / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))

    assert config["model_id"] == "ZJU-AI4H/Hulu-Med-7B"
    assert config["precision"] == "bfloat16"
    assert config["quantization"] is None
    assert config["lora"]["r"] == 64
    assert config["lora"]["alpha"] == 128
    assert config["lora"]["dropout"] == 0.1
    assert config["training"]["epochs"] == 3
    assert config["training"]["batch_size"] == 1
    assert config["training"]["gradient_accumulation_steps"] == 8
    assert config["training"]["learning_rate"] == 1e-4
    assert config["training"]["max_length"] == 2048
    assert config["training"]["warmup_steps"] == 0.05
    assert config["training"]["best_checkpoint_metric"] == "eval_loss"
    assert config["data"]["cross_validation_folds"] == 5
