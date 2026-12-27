import unittest
from unittest import mock
import helpers  # noqa: F401
import contrast
import numpy as np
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

    def test_chunks_change_nothing(self):
        im = screen((190, 190, 190))
        im = im.crop((0, 0, 600, 900))  # black below the text screen
        draw = ImageDraw.Draw(im)
        draw.rectangle((0, 200, 600, 900), fill=(255, 255, 255))
        draw.line((20, 0, 20, 899), fill=(0, 0, 0))  # a long vertical rule, across every chunk edge
        draw.line((0, 400, 599, 400), fill=(0, 0, 0))
        for y in range(300, 800, 90):
            draw.text((24, y), "Save changes now", fill=(190, 190, 190), font=ImageFont.load_default(size=32))
        rgb = np.asarray(im)
        with mock.patch.object(contrast, "CHUNK", rgb.size):
            whole = contrast.text_boxes(rgb), contrast.measure(im)
        self.assertGreaterEqual(len(whole[0]), 4)
        for chunk in (600, 600 * 7, 600 * 100):  # one row, seven rows, a hundred rows at a time
            with mock.patch.object(contrast, "CHUNK", chunk):
                self.assertEqual((contrast.text_boxes(rgb), contrast.measure(im)), whole, chunk)

    def test_blank(self):
        self.assertEqual(contrast.measure(Image.new("RGB", (100, 100), "white")), ([], 0, 0))


if __name__ == "__main__":
    unittest.main()
