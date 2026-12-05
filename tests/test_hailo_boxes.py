"""Hardware-free tests of the NMS coordinate and category contract."""
import importlib.util
from pathlib import Path
import unittest

import numpy as np
from PIL import Image

spec = importlib.util.spec_from_file_location('run_hailo_yolo', Path(__file__).parents[1]/'scripts/run_hailo_yolo.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class HailoBoxTests(unittest.TestCase):
    def test_letterbox_inversion_and_sparse_category_ids(self):
        # 800x400 -> 640x320, vertical padding 160. Original box 100,50,400,200.
        array, geometry = module.letterbox(Image.new('RGB', (800, 400)), 640, 640)
        self.assertEqual(array.shape, (1, 640, 640, 3))
        self.assertEqual(array.dtype, np.uint8)
        self.assertTrue(array.flags.writeable)
        self.assertTrue((array[0, 0, 0] == 114).all())
        classes = [[], [[0.3125, 0.125, 0.5625, 0.625, 0.9]]]
        boxes = module.decode(classes, [1, 13], 42, (800, 400), (640, 640), geometry, .001)
        self.assertEqual(boxes[0]['category_id'], 13)
        np.testing.assert_allclose(boxes[0]['bbox'], [100, 50, 400, 200])

    def test_padding_only_box_is_removed(self):
        _, geometry = module.letterbox(Image.new('RGB', (800, 400)), 640, 640)
        self.assertEqual(module.decode([[[0, 0, .1, .2, .8]]], [1], 42,
                                      (800, 400), (640, 640), geometry, .001), [])

    def test_class_count_mismatch_fails(self):
        with self.assertRaises(ValueError):
            module.decode([], [1], 42, (100, 100), (640, 640), (6.4, 6.4, 0, 0), .001)
