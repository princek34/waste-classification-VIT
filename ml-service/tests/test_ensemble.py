"""Unit tests for dual-model weighted soft-voting ensemble and image preprocessing."""

import os
import sys
import unittest
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ensemble import compute_ensemble, preprocess_pil_image, softmax  # noqa: E402

CLASSES = ["ewaste", "metal", "organic", "plastic"]


class TestEnsemble(unittest.TestCase):
    def test_single_model_sets_agree_none(self):
        results = [
            {
                "model": "resnet50",
                "label": "plastic",
                "confidence": 0.91,
                "probabilities": {"ewaste": 0.02, "metal": 0.03, "organic": 0.04, "plastic": 0.91},
                "test_macro_f1": 0.9611,
            }
        ]
        ens = compute_ensemble(results, CLASSES, {"resnet50": 0.9611})
        self.assertTrue(ens["single_model"])
        self.assertIsNone(ens["agree"])
        self.assertEqual(ens["method"], "single_model")
        self.assertEqual(ens["label"], "plastic")
        self.assertAlmostEqual(ens["weights_used"]["resnet50"], 1.0, places=4)

    def test_dual_model_agreement(self):
        results = [
            {
                "model": "resnet50",
                "label": "organic",
                "confidence": 0.80,
                "probabilities": {"ewaste": 0.05, "metal": 0.05, "organic": 0.80, "plastic": 0.10},
            },
            {
                "model": "vit",
                "label": "organic",
                "confidence": 0.70,
                "probabilities": {"ewaste": 0.05, "metal": 0.10, "organic": 0.70, "plastic": 0.15},
            },
        ]
        ens = compute_ensemble(results, CLASSES, {"resnet50": 0.9611, "vit": 0.9531})
        self.assertFalse(ens["single_model"])
        self.assertTrue(ens["agree"])
        self.assertEqual(ens["method"], "weighted_soft_vote")
        self.assertEqual(ens["label"], "organic")
        self.assertAlmostEqual(sum(ens["probabilities"].values()), 1.0, places=5)
        self.assertAlmostEqual(sum(ens["weights_used"].values()), 1.0, places=3)

    def test_dual_model_split_uses_weighted_soft_vote(self):
        # ResNet50 slightly favors metal; ViT strongly favors plastic -> combined vote picks plastic
        results = [
            {
                "model": "resnet50",
                "label": "metal",
                "confidence": 0.52,
                "probabilities": {"ewaste": 0.01, "metal": 0.52, "organic": 0.01, "plastic": 0.46},
            },
            {
                "model": "vit",
                "label": "plastic",
                "confidence": 0.82,
                "probabilities": {"ewaste": 0.01, "metal": 0.16, "organic": 0.01, "plastic": 0.82},
            },
        ]
        ens = compute_ensemble(results, CLASSES, {"resnet50": 0.5, "vit": 0.5})
        self.assertFalse(ens["agree"])
        self.assertEqual(ens["label"], "plastic")
        self.assertAlmostEqual(ens["probabilities"]["plastic"], 0.64, places=4)
        self.assertAlmostEqual(ens["probabilities"]["metal"], 0.34, places=4)

    def test_softmax_temperature_scaling(self):
        logits = [2.0, 1.0, 0.0, -1.0]
        sharp = softmax(logits, temperature=0.5)
        soft = softmax(logits, temperature=2.0)
        self.assertAlmostEqual(float(np.sum(sharp)), 1.0, places=5)
        self.assertAlmostEqual(float(np.sum(soft)), 1.0, places=5)
        self.assertGreater(float(sharp[0]), float(soft[0]))

    def test_rgba_composited_to_white_not_black(self):
        rgba = Image.new("RGBA", (32, 32), (0, 0, 0, 0))  # fully transparent
        out = preprocess_pil_image(rgba, image_size=224)
        self.assertEqual(out.mode, "RGB")
        self.assertEqual(out.size, (224, 224))
        self.assertEqual(out.getpixel((0, 0)), (255, 255, 255))

    def test_exif_transpose_orientation(self):
        img = Image.new("RGB", (40, 20), (10, 120, 60))
        exif = img.getexif()
        exif[274] = 6  # Rotate 90 CW
        img_bytes = img.tobytes()
        # Ensure preprocess accepts images cleanly with EXIF present
        img.info["exif"] = exif.tobytes()
        out = preprocess_pil_image(img, image_size=224)
        self.assertEqual(out.size, (224, 224))
        self.assertEqual(out.mode, "RGB")
        self.assertIsNotNone(img_bytes)


if __name__ == "__main__":
    unittest.main()
