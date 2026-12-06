import hashlib
import json
from pathlib import Path
import unittest

ROOT=Path(__file__).resolve().parents[1]


class HoldoutProvenanceTests(unittest.TestCase):
    def test_holdout_is_disjoint_from_development_and_calibration(self):
        path=ROOT/'datasets/coco2017/holdout200.json'
        holdout=json.loads(path.read_text())
        ids={x['image_id'] for x in holdout['images']}
        self.assertEqual(len(ids),200)
        for name in ['evaluation100.json','calibration128.json']:
            old=json.loads((path.parent/name).read_text())
            self.assertFalse(ids.intersection(x['image_id'] for x in old['images']))

    def test_ground_truth_hash_and_coverage(self):
        m=json.loads((ROOT/'datasets/coco2017/holdout200.json').read_text())
        data=(ROOT/m['subset_annotations']).read_bytes()
        self.assertEqual(hashlib.sha256(data).hexdigest(),m['subset_annotations_sha256'])
        gt=json.loads(data)
        ids={x['image_id'] for x in m['images']}
        self.assertEqual({x['id'] for x in gt['images']},ids)
        self.assertTrue(all(a['image_id'] in ids for a in gt['annotations']))


if __name__=='__main__':unittest.main()
