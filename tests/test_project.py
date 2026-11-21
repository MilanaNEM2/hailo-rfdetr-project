import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import onnx
from onnx import helper, TensorProto

from hailo_project.dataset import coco_manifest
from hailo_project.demo import make_demo, run_demo
from hailo_project.graph import audit_model, split_model
from hailo_project.runtime import validate_partition


class GraphIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_full_split_cpu_outputs_match(self):
        result = run_demo(self.root)
        self.assertEqual(result['status'], 'PASS')
        self.assertEqual(result['execution'], 'CPU_ONLY_FLOAT_REFERENCE')
        self.assertEqual(result['seam'][0]['name'], 'features')
        self.assertEqual(result['seam'][0]['shape'], [1, 8])
        self.assertEqual(result['seam'][0]['bytes'], 32)
        self.assertLessEqual(result['outputs'][0]['max_abs_error'], 1e-5)

    def test_residual_connection_requires_complete_frontier(self):
        value = lambda name: helper.make_tensor_value_info(name, TensorProto.FLOAT, [1, 2])
        nodes = [helper.make_node('Relu', ['x'], ['hidden']),
                 helper.make_node('Add', ['hidden', 'x'], ['y'])]
        model = helper.make_model(helper.make_graph(nodes, 'skip', [value('x')], [value('y')]),
                                  opset_imports=[helper.make_opsetid('', 17)], ir_version=9)
        path = self.root / 'residual.onnx'
        onnx.save(model, str(path))
        with self.assertRaisesRegex(ValueError, 'Incomplete frontier'):
            split_model(path, ['hidden'], self.root / 'split')

    def test_complete_branched_frontier_runs(self):
        value = lambda name: helper.make_tensor_value_info(name, TensorProto.FLOAT, [1, 2])
        nodes = [helper.make_node('Relu', ['x'], ['a']), helper.make_node('Identity', ['x'], ['b']),
                 helper.make_node('Add', ['a', 'b'], ['y'])]
        path = self.root / 'branched.onnx'
        onnx.save(helper.make_model(helper.make_graph(nodes, 'branch', [value('x')], [value('y')]),
                                    opset_imports=[helper.make_opsetid('', 17)], ir_version=9), str(path))
        split_model(path, ['a', 'b'], self.root / 'split')
        np.savez(self.root / 'inputs.npz', x=np.array([[-1, 2]], dtype=np.float32))
        result = validate_partition(path, self.root/'split/front.onnx', self.root/'split/back.onnx',
                                    self.root/'inputs.npz', self.root/'result.json', repeats=2)
        self.assertEqual(result['status'], 'PASS')
        self.assertEqual({x['name'] for x in result['seam']}, {'a', 'b'})

    def test_wrong_back_weights_fail_numerical_validation(self):
        model = make_demo(self.root)
        split_model(model, ['features'], self.root/'split')
        back = onnx.load(str(self.root/'split/back.onnx'))
        for initializer in back.graph.initializer:
            if initializer.name == 'b2':
                replacement = onnx.numpy_helper.from_array(np.full((2,), 999, dtype=np.float32), 'b2')
                initializer.CopyFrom(replacement)
        onnx.save(back, str(self.root/'split/back.onnx'))
        result = validate_partition(model, self.root/'split/front.onnx', self.root/'split/back.onnx',
                                    self.root/'inputs.npz', self.root/'bad.json', repeats=1)
        self.assertEqual(result['status'], 'FAIL')

    def test_inventory_never_claims_hailo_support(self):
        model = make_demo(self.root)
        result = audit_model(model, self.root/'audit')
        self.assertEqual(result['node_count_including_nested_graphs'], 5)
        self.assertIn('NOT_REVIEWED', result['support_status'])
        self.assertNotIn('both_operands_not_direct_constants', (self.root/'audit/operators.csv').read_text())


class DatasetTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.annotations = self.root/'instances.json'
        images = [{'id': i, 'file_name': f'{i}.jpg', 'width': 10, 'height': 10} for i in range(6)]
        for item in images:
            (self.root/item['file_name']).write_bytes(b'fixture-not-a-real-image')
        self.annotations.write_text(json.dumps({'images': images}), encoding='utf-8')

    def manifest(self, purpose='evaluation', split='val2017'):
        return coco_manifest(self.annotations, self.root, 3, 42, split, purpose, self.root/'manifest.json')

    def test_selection_is_deterministic_and_fingerprinted(self):
        first, second = self.manifest(), self.manifest()
        self.assertEqual(first, second)
        self.assertEqual(len(first['images']), 3)
        self.assertEqual(len(first['annotations_sha256']), 64)

    def test_reject_calibration_from_validation_split(self):
        with self.assertRaisesRegex(ValueError, 'train2017'):
            self.manifest('calibration', 'val2017')

    def test_missing_selected_images_fail(self):
        chosen = self.manifest()['images'][0]
        (self.root/chosen['file_name']).unlink()
        with self.assertRaises(FileNotFoundError):
            self.manifest()


if __name__ == '__main__':
    unittest.main()
