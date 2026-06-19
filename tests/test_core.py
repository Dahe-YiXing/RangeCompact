import unittest

import torch

from dataloader import ParamNormalizer
from models import CompactParamEncoder, PatchTokenizer
from physics import SphericalPhysicsDecoder
from utils.metrics import wrapped_angle_diff


class CoreTests(unittest.TestCase):
    def test_patch_tokenizer_shape(self):
        tokenizer = PatchTokenizer(patch_size=(4, 16))
        x = torch.zeros(2, 2, 64, 256)
        tokens = tokenizer(x)
        self.assertEqual(tuple(tokens.shape), (2, 256, 128))

    def test_model_output_shape(self):
        model = CompactParamEncoder(d_model=16, nhead=4, encoder_layers=1, dim_feedforward=32)
        x = torch.zeros(2, 2, 64, 256)
        out = model(x)
        self.assertEqual(tuple(out.shape), (2, 3, 5))

    def test_normalizer_roundtrip(self):
        params = torch.tensor(
            [
                [[0.1, 10.0, 1e-8, 0.2, -3.0], [0.2, 20.0, 2e-8, 0.3, 3.0], [0.3, 30.0, 3e-8, 0.4, 0.0]]
            ]
        )
        normalizer = ParamNormalizer.from_params(params.numpy())
        restored = normalizer.denormalize(normalizer.normalize(params))
        self.assertTrue(torch.allclose(restored, params, atol=1e-6))

    def test_wrapped_angle_diff(self):
        pred = torch.tensor([3.13])
        target = torch.tensor([-3.13])
        self.assertLess(torch.abs(wrapped_angle_diff(pred, target)).item(), 0.05)

    def test_physics_decoder_shape(self):
        config = {
            "n_sub": 64,
            "n_ant": 256,
            "bandwidth": 1e9,
            "wavelength": 0.00299792458,
            "antenna_spacing": 0.00149896229,
        }
        decoder = SphericalPhysicsDecoder(config, r_min=3.0, r_max=200.0)
        params = torch.zeros(2, 3, 5)
        params[:, :, 1] = 10.0
        params[:, :, 3] = 0.1
        h, stats = decoder(params)
        self.assertEqual(tuple(h.shape), (2, 2, 64, 256))
        self.assertEqual(stats["r_clamp_ratio"], 0.0)


if __name__ == "__main__":
    unittest.main()
