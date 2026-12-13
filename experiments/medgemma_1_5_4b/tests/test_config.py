import json
from pathlib import Path


def test_echo_vlm_training_protocol_is_preserved():
    path = Path(__file__).resolve().parents[1] / "config.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    training = config["training"]
    lora = config["lora"]

    assert config["model_id"] == "google/medgemma-1.5-4b-it"
    assert config["precision"] == "bfloat16"
    assert config["quantization"] is None
    assert training["epochs"] == 3
    assert training["batch_size"] == 1
    assert training["gradient_accumulation_steps"] == 8
    assert training["learning_rate"] == 1e-4
    assert training["weight_decay"] == 0.01
    assert training["warmup_steps"] == 0.05
    assert training["optimizer"] == "adamw_torch"
    assert training["scheduler"] == "cosine"
    assert training["save_steps"] == 25
    assert training["eval_steps"] == 25
    assert training["max_length"] == 2048
    assert training["best_checkpoint_metric"] == "eval_loss"
    assert training["seed"] == 42
    assert training["class_balanced_sampling"] is True
    assert (lora["r"], lora["alpha"], lora["dropout"], lora["bias"]) == (
        64, 128, 0.1, "none"
    )


def test_medgemma_keeps_its_native_processor_settings():
    path = Path(__file__).resolve().parents[1] / "config.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    processor = config["processor"]
    assert processor["image_resolution"] == [896, 896]
    assert processor["image_tokens_per_image"] == 256
    assert "min_pixels" not in processor
    assert "max_pixels" not in processor
