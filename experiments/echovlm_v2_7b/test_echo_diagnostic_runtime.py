"""CPU-only tests; random local Qwen2.5-VL weights, no model download."""
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import echo_diagnostic_runtime as runtime


class Tokenizer:
    all_special_ids = [0, 1, 2]
    suffixes = {"ACC": [11], "BCA": [12, 13], "MEC": [12, 14], "PA": [15], "Warthin": [16, 17, 18]}

    def encode(self, text, add_special_tokens=False):
        assert not add_special_tokens and text.startswith("prompt")
        return [3, 4, 5] + self.suffixes.get(text[6:], [])


class Processor:
    tokenizer = Tokenizer()

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, **kwargs):
        assert add_generation_prompt
        if not tokenize:
            return "prompt"
        return {"input_ids": torch.tensor([[3, 4, 5]]), "attention_mask": torch.ones(1, 3, dtype=torch.long)}


def test_candidate_suffixes_reject_boundary_merges():
    assert runtime.candidate_tokens(Tokenizer(), "prompt")[1] == (12, 13)

    class Broken(Tokenizer):
        def encode(self, text, add_special_tokens=False):
            ids = super().encode(text, add_special_tokens)
            return [3, 4, 7] + ids[3:] if text.endswith("ACC") else ids

    with pytest.raises(ValueError, match="Unstable"):
        runtime.candidate_tokens(Broken(), "prompt")


def test_native_exact_teacher_forced_and_fp32_last_layer(monkeypatch):
    torch.manual_seed(19)
    config = transformers.Qwen2_5_VLConfig(
        text_config={
            "vocab_size": 48, "hidden_size": 48, "intermediate_size": 64,
            "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
            "rope_scaling": {"rope_type": "default", "mrope_section": [2, 2, 2]},
        },
        vision_config={
            "depth": 1, "hidden_size": 48, "intermediate_size": 64, "num_heads": 4,
            "out_hidden_size": 48, "fullatt_block_indexes": [0],
        },
        image_token_id=44, video_token_id=45, vision_start_token_id=46,
    )
    model = transformers.Qwen2_5_VLForConditionalGeneration(config).eval()
    monkeypatch.setattr(runtime, "build_messages", lambda *_: [])
    diagnostic = runtime.EchoDiagnosticRuntime(model, Processor(), vocab_chunk=7)
    got = diagnostic.score({}, "clinical_only")
    brute = []
    with torch.inference_mode():
        for suffix in Tokenizer.suffixes.values():
            tokens = torch.tensor([[3, 4, 5] + suffix[:-1]])
            logits = model(input_ids=tokens, attention_mask=torch.ones_like(tokens), use_cache=False).logits
            brute.append(logits[0, 2:].float().log_softmax(-1).gather(1, torch.tensor(suffix)[:, None]).sum())
    expected = torch.stack(brute)
    torch.testing.assert_close(torch.as_tensor(got["native"]), expected, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(torch.as_tensor(got["fp32"]), expected, atol=1e-5, rtol=1e-5)
    assert got["states"].shape == (2, 48)
    assert got["lens"].shape == (2, 5)
    assert not got["parity_top_changed"]
