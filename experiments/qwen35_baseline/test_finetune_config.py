import unittest

from finetune_config import (
    FINETUNE_MODES,
    build_cv_dir_name,
    build_run_id,
    mode_metadata,
    validate_finetune_mode,
)


class FinetuneModeTests(unittest.TestCase):
    def test_supported_modes(self):
        self.assertEqual(FINETUNE_MODES, ("bf16_lora", "4bit_qlora"))

    def test_run_ids_are_isolated_by_mode(self):
        bf16 = build_run_id("bf16_lora", "v2", 42, 0)
        qlora = build_run_id("4bit_qlora", "v2", 42, 0)
        self.assertNotEqual(bf16, qlora)
        self.assertEqual(bf16, "qwen35_bf16_lora_v2_seed42_fold0")
        self.assertEqual(qlora, "qwen35_4bit_qlora_v2_seed42_fold0")

    def test_cv_directories_are_isolated_by_mode(self):
        self.assertNotEqual(
            build_cv_dir_name("bf16_lora", "v2", 42),
            build_cv_dir_name("4bit_qlora", "v2", 42),
        )

    def test_qlora_metadata_records_nf4_and_double_quant(self):
        metadata = mode_metadata("4bit_qlora")
        self.assertEqual(metadata["quantization"]["bits"], 4)
        self.assertEqual(metadata["quantization"]["quant_type"], "nf4")
        self.assertTrue(metadata["quantization"]["double_quant"])

    def test_bf16_mode_is_not_quantized(self):
        self.assertIsNone(mode_metadata("bf16_lora")["quantization"])

    def test_invalid_mode_is_rejected(self):
        with self.assertRaises(ValueError):
            validate_finetune_mode("fp16_lora")


if __name__ == "__main__":
    unittest.main()
