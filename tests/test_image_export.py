import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image, features
from torchvision.utils import save_image

from utils.tools import save_picture


class ImageExportTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.tensor = torch.linspace(-0.1, 1.1, 3 * 48 * 64).reshape(1, 3, 48, 64)

    def test_default_matches_original_png(self):
        original = self.tensor.clone()
        save_image(original.squeeze(0), self.root / "reference.png")
        save_picture(self.tensor, "visible/sample.jpg", self.root)
        self.assertEqual((self.root / "visible/sample.png").read_bytes(),
                         (self.root / "reference.png").read_bytes())
        self.assertTrue(torch.equal(original, self.tensor))

    @unittest.skipUnless(features.check("webp"), "Pillow has no WebP support")
    def test_lossless_webp_preserves_png_pixels(self):
        save_picture(self.tensor, "visible/sample.jpg", self.root)
        save_picture(self.tensor, "visible/sample.jpg", self.root, image_format="webp-lossless")
        with Image.open(self.root / "visible/sample.png") as png, \
             Image.open(self.root / "visible/sample.webp") as webp:
            self.assertEqual(webp.format, "WEBP")
            self.assertEqual(webp.size, png.size)
            self.assertEqual(webp.tobytes(), png.tobytes())

    def test_lossy_exports_keep_resolution_and_input(self):
        original = self.tensor.clone()
        for fmt, suffix in (("jpeg", "jpg"), ("webp", "webp")):
            if not features.check(suffix):
                continue
            with self.subTest(fmt=fmt):
                save_picture(self.tensor, "sample.png", self.root, folder_name="infrared",
                             image_format=fmt, quality=80)
                with Image.open(self.root / f"infrared/sample.{suffix}") as image:
                    self.assertEqual(image.format, fmt.upper())
                    self.assertEqual(image.size, (64, 48))
                self.assertTrue(torch.equal(original, self.tensor))
