"""Portable RF-DETR decoder contract for sparse COCO IDs and box clipping."""
import importlib.util
from pathlib import Path
import unittest
import numpy as np

spec=importlib.util.spec_from_file_location('hybrid',Path(__file__).parents[1]/'scripts/run_rfdetr_hybrid.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


class RfdetrDecodeTests(unittest.TestCase):
    def test_sparse_labels_and_pixel_coordinates(self):
        boxes=np.zeros((1,300,4),dtype=np.float32)
        logits=np.full((1,300,91),-20,dtype=np.float32)
        boxes[0,0]=[.5,.5,.5,.5];logits[0,0,13]=3
        logits[0,0,12]=4  # unused COCO slot must not be remapped as a foreground ID
        found=module.decode(boxes,logits,800,400,42,{'13':13})
        self.assertEqual(len(found),1)
        self.assertEqual(found[0]['category_id'],13)
        np.testing.assert_allclose(found[0]['bbox'],[200,100,400,200])

    def test_box_clipped_to_source_image(self):
        boxes=np.zeros((1,300,4),dtype=np.float32);boxes[0,0]=[.5,.5,2,2]
        logits=np.full((1,300,91),-20,dtype=np.float32);logits[0,0,1]=3
        found=module.decode(boxes,logits,800,400,42,{'1':1})
        np.testing.assert_allclose(found[0]['bbox'],[0,0,800,400])

    def test_nonfinite_output_fails(self):
        with self.assertRaises(ValueError):
            module.decode(np.full((1,300,4),np.nan),np.zeros((1,300,91)),800,400,42,{'1':1})
