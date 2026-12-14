"""Run numerical and no-vision-cache tests using the bundled backbone and real PNGs."""

import os
import unittest
from unittest.mock import patch
from pathlib import Path

import torch
from PIL import Image
from VLA_train import load_fusion_checkpoint
from course_data import read_manifest
from project_assets import CHECKPOINTS, MANIFEST


class Phase3Equivalence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.device = torch.device(os.environ.get("PHASE3_TEST_DEVICE", "mps" if torch.backends.mps.is_available() else "cpu"))
        trained = CHECKPOINTS["blip_vla"]
        saved = Path(os.environ.get("BLIP_TEST_CACHE", "runs/blip_cache.pt"))
        if not saved.is_file():
            raise FileNotFoundError("Run cache_blip.py or point BLIP_TEST_CACHE to a compatible feature cache.")
        cls.model, cls.processor, _ = load_fusion_checkpoint(trained, cls.device)
        cls.cache = torch.load(saved, weights_only=True, map_location="cpu")
        root = MANIFEST.parent
        rows = read_manifest(MANIFEST)
        cls.rows = [rows[i] for i in (0, 200, 802, 1200, 2404, 3600)]
        cls.images = []
        for row in cls.rows:
            with Image.open(root / row["image"]) as image:
                cls.images.append(image.convert("RGB"))

    @torch.inference_mode()
    def test_disk_cached_and_end_to_end_actions(self):
        batch = self.processor(images=self.images, text=[row["instruction"] for row in self.rows],
                               return_tensors="pt", padding=True, truncation=True, max_length=32).to(self.device)
        state = torch.tensor([row["state"] for row in self.rows], device=self.device)
        arguments = (batch["pixel_values"], batch["input_ids"], batch["attention_mask"])
        direct = self.model(*arguments, state)
        indices = [0, 200, 802, 1200, 2404, 3600]
        features = tuple(self.cache[key][indices].to(self.device) for key in ("image", "text"))
        cached = self.model.forward_from_features(*features, state)
        error = (direct - cached).abs().max().item()
        print(f"max cached-vs-raw action error: {error:.9g}", flush=True)
        self.assertLess(error, 1e-5)

    def test_only_text_is_cached(self):
        args = (self.processor, self.images[0], self.rows[0]["instruction"], self.rows[0]["state"], self.device)
        calls = dict(text=0, vision=0)

        def count(kind):
            def hook(*unused):
                calls[kind] += 1
            return hook

        text_hook = self.model.blip.text_decoder.bert.register_forward_hook(count("text"))
        vision_hook = self.model.blip.vision_model.register_forward_hook(count("vision"))
        self.model._text_cache.clear()
        try:
            raw = self.model.predict(*args)
            once = self.model.predict(*args, cache_text=True)
            twice = self.model.predict(*args, cache_text=True)
            error = max((raw - once).abs().max().item(), (raw - twice).abs().max().item())
            print(f"max text-cache action error: {error:.9g}; calls: {calls}", flush=True)
            self.assertLess(error, 1e-6)
            self.assertEqual(calls, dict(text=2, vision=3))
            self.model.predict(self.processor, None, *args[2:], cache_text=True, zero_image=True)
            self.assertEqual(calls, dict(text=2, vision=3))
        finally:
            text_hook.remove()
            vision_hook.remove()

    def test_image_mask_is_applied_before_modal_projection(self):
        state = torch.zeros((1, 4), device=self.device)
        image = torch.ones((1, self.model.vision_dim), device=self.device)
        text = torch.zeros((1, self.model.text_dim), device=self.device)
        with torch.inference_mode():
            zeroed = self.model.forward_from_features(image, text, state, zero_image=True)
            baked = self.model.forward_from_features(torch.zeros_like(image), text, state)
            with patch.object(self.model, "ablate_image", True):
                ablated = self.model.forward_from_features(image, text, state)
        torch.testing.assert_close(zeroed, baked, atol=0, rtol=0)
        torch.testing.assert_close(ablated, baked, atol=0, rtol=0)

    def test_state_does_not_bypass_transformer(self):
        states = torch.tensor([row["state"] for row in self.rows[:2]], device=self.device)
        image = torch.zeros((2, self.model.vision_dim), device=self.device)
        text = torch.zeros((2, self.model.text_dim), device=self.device)
        with torch.inference_mode():
            normal = self.model.forward_from_features(image, text, states)
            self.assertGreater((normal[0] - normal[1]).abs().max().item(), 1e-5)
            with patch.object(self.model.fusion, "forward", side_effect=lambda x: torch.zeros_like(x)):
                blocked = self.model.forward_from_features(image, text, states)
        torch.testing.assert_close(blocked[0], blocked[1], atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()
