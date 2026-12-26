import unittest
import helpers  # noqa: F401
import contrast
from PIL import Image, ImageDraw, ImageFont


def screen(text_colour):
    im = Image.new("RGB", (600, 200), (255, 255, 255))
    draw = ImageDraw.Draw(im)
    draw.text((40, 60), "Save changes now", fill=text_colour, font=ImageFont.load_default(size=32))
    draw.line((0, 150, 600, 150), fill=(0, 0, 0))
    return im


class Contrast(unittest.TestCase):
    def test_dark_text_passes(self):
        found, measured, _ = contrast.measure(screen((20, 20, 20)))
        self.assertEqual(found, [])
        self.assertGreaterEqual(measured, 1)

    def test_pale_text_fails(self):
        found, _, _ = contrast.measure(screen((190, 190, 190)))
        self.assertEqual([f["category"] for f in found], ["low_contrast"])

    def test_blank(self):
        self.assertEqual(contrast.measure(Image.new("RGB", (100, 100), "white")), ([], 0, 0))


if __name__ == "__main__":
    unittest.main()
