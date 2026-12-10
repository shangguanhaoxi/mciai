import unittest

import numpy as np
import torch

from mask_auxiliary import (
    MaskDecoder,
    binary_mask_loss,
    nrrd_array_to_image_mask,
    patch_tokens_to_feature_maps,
)


class MaskArrayTests(unittest.TestCase):
    def test_nrrd_x_y_axes_are_transposed_to_image_y_x(self):
        array = np.zeros((224, 224, 1), dtype=np.uint8)
        array[3, 7, 0] = 1
        mask = nrrd_array_to_image_mask(array, expected_size=(224, 224))
        self.assertEqual(mask.shape, (224, 224))
        self.assertEqual(mask[7, 3], 1)
        self.assertEqual(int(mask.sum()), 1)

    def test_patch_tokens_reconstruct_spatial_grid(self):
        tokens = torch.arange(16 * 16 * 4, dtype=torch.float32).reshape(256, 4)
        grid = torch.tensor([[1, 16, 16]], dtype=torch.long)
        maps = patch_tokens_to_feature_maps(tokens, grid)
        self.assertEqual(tuple(maps.shape), (1, 4, 16, 16))
        self.assertTrue(torch.equal(maps[0, :, 0, 0], tokens[0]))

    def test_decoder_and_mask_loss_have_gradients(self):
        decoder = MaskDecoder(in_channels=32)
        features = torch.randn(1, 32, 16, 16, requires_grad=True)
        target = torch.zeros(1, 1, 224, 224)
        target[:, :, 40:180, 50:170] = 1
        logits = decoder(features, output_size=(224, 224))
        self.assertEqual(tuple(logits.shape), (1, 1, 224, 224))
        loss = binary_mask_loss(logits, target)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNotNone(features.grad)
        self.assertTrue(any(p.grad is not None for p in decoder.parameters()))


if __name__ == "__main__":
    unittest.main()
