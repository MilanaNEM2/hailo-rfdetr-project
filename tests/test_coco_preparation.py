import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location('prepare_coco', Path(__file__).parents[1]/'scripts/prepare_coco.py')
prepare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare)


class CocoPreparationTests(unittest.TestCase):
    def setUp(self):
        self.images = [{'id': i, 'file_name': f'{i:012d}.jpg', 'width': 32, 'height': 24} for i in range(10)]
        self.coco = {'info': {'description': 'fixture'}, 'categories': [{'id': 1, 'name': 'person'}],
                     'images': self.images, 'annotations': [{'id': i, 'image_id': i, 'category_id': 1,
                                                          'bbox': [0, 0, 10, 10]} for i in range(10)]}

    def test_selection_is_independent_of_annotation_order(self):
        first = prepare.select_images(self.coco, 4, 42)
        shuffled = dict(self.coco, images=list(reversed(self.images)))
        self.assertEqual(first, prepare.select_images(shuffled, 4, 42))
        self.assertEqual(len({item['id'] for item in first}), 4)

    def test_subset_keeps_only_matching_ground_truth(self):
        result = prepare.subset_annotations(self.coco, [self.images[1], self.images[7]])
        self.assertEqual({a['image_id'] for a in result['annotations']}, {1, 7})
        self.assertEqual(result['categories'], self.coco['categories'])
        self.assertEqual(len(self.coco['images']), 10)

    def test_invalid_count_fails(self):
        for count in (0, -1, 11):
            with self.assertRaises(ValueError):
                prepare.select_images(self.coco, count, 42)
